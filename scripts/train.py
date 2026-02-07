#!/usr/bin/env python3
"""
Train a Transformer Engine layer with communication-GEMM overlap.

This script demonstrates how to overlap NCCL collective communication
(all-gather, reduce-scatter) with GEMM operations during tensor-parallel
training using NVIDIA Transformer Engine's Userbuffers system.

Usage (single node, all GPUs):
    torchrun --nnodes=1 --nproc-per-node=$(nvidia-smi -L | wc -l) \\
        scripts/train.py --config config/default.yaml

Usage (single node, mixed TP/DP):
    torchrun --nnodes=1 --nproc-per-node=$(nvidia-smi -L | wc -l) \\
        scripts/train.py --config config/default.yaml --num-replicas 2

Usage (with FP8 precision):
    torchrun --nnodes=1 --nproc-per-node=$(nvidia-smi -L | wc -l) \\
        scripts/train.py --config config/default.yaml --fp8
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import warnings

import torch
import torch.distributed as dist

import transformer_engine.pytorch as te
import transformer_engine.pytorch.cpp_extensions as tex
from transformer_engine.common.recipe import Format, DelayedScaling

# Ensure project root is on the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.distributed import init_process_groups, dist_print
from src.model import build_model, get_layer_args
from src.model.builder import resolve_layer_type
from src.overlap import init_userbuffers, destroy_userbuffers
from src.utils import load_config, merge_cli_overrides

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Required for correct CUDA stream scheduling with overlapped comms
os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] = "1"
if not tex.device_supports_multicast():
    os.environ["UB_SKIPMC"] = "1"


def parse_args(argv=None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to a YAML configuration file (default: built-in defaults).",
    )
    parser.add_argument(
        "-i", "--num-iters", type=int, default=None, help="Number of training iterations."
    )
    parser.add_argument("-b", "--batch-size", type=int, default=None, help="Input batch size.")
    parser.add_argument(
        "-s", "--seq-length", type=int, default=None, help="Input sequence length."
    )
    parser.add_argument(
        "-n", "--num-heads", type=int, default=None, help="Number of attention heads."
    )
    parser.add_argument(
        "-d", "--head-dim", type=int, default=None, help="Dimension of each attention head."
    )
    parser.add_argument(
        "--layer-type",
        type=str,
        default=None,
        help="TE layer type: Linear, LayerNormLinear, LayerNormMLP, "
        "MultiheadAttention, TransformerLayer.",
    )
    parser.add_argument("--seed", type=int, default=None, help="RNG seed.")
    parser.add_argument(
        "--fp8", action="store_true", default=False, help="Enable FP8 via te.autocast."
    )
    parser.add_argument(
        "--no-comm-overlap",
        action="store_true",
        default=False,
        help="Disable communication-GEMM overlap.",
    )
    parser.add_argument(
        "--num-replicas",
        type=int,
        default=None,
        help="Number of data-parallel replicas (1 = pure TP).",
    )
    parser.add_argument(
        "--use-global-replica-count",
        action="store_true",
        default=False,
        help="Treat --num-replicas as the total count.",
    )
    parser.add_argument(
        "--tcp-init",
        action="store_true",
        default=False,
        help="Use TCP-based init for torch.distributed.",
    )
    parser.add_argument(
        "--bind-to-device",
        action="store_true",
        default=False,
        help="Bind each rank to a single CUDA device.",
    )
    parser.add_argument(
        "--bootstrap-backend",
        type=str.lower,
        default=None,
        choices=["gloo", "mpi", "nccl"],
        help="Userbuffers bootstrap backend.",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", default=False, help="Verbose output."
    )
    parser.add_argument(
        "--debug", action="store_true", default=False, help="Debug output."
    )
    return parser.parse_args(argv)


def train(cfg) -> int:
    """Run the training loop.

    Args:
        cfg: A resolved :class:`TrainingConfig`.

    Returns:
        Exit code (0 for success).
    """
    # ── Step 1: Initialise tensor-parallel groups ──────────────────────
    pg = init_process_groups(
        num_replicas=cfg.num_replicas,
        use_global_replica_count=cfg.use_global_replica_count,
        tcp_init=cfg.tcp_init,
        bind_to_device=cfg.bind_to_device,
        bootstrap_backend=cfg.bootstrap_backend,
    )

    def _print(msg, group=pg.nccl_world, debug=False):
        dist_print(
            msg,
            world_rank=pg.world_rank,
            group=group,
            debug=debug,
            is_debug_mode=cfg.debug,
        )

    _print(f"Initialised NCCL process group with {pg.world_size} GPUs")
    _print(
        f"Created tensor-parallel group: {dist.get_process_group_ranks(pg.tp_group)}",
        group=pg.tp_group,
    )
    if pg.dp_group is not None:
        _print(
            f"Created data-parallel group: {dist.get_process_group_ranks(pg.dp_group)}",
            group=pg.dp_group,
        )

    # ── Step 2 & 3: Configure overlap and build model ─────────────────
    layer_cls = resolve_layer_type(cfg.layer_type)
    hidden_size = cfg.hidden_size

    if cfg.comm_overlap:
        init_userbuffers(
            seq_length=cfg.seq_length,
            batch_size=cfg.batch_size,
            hidden_size=hidden_size,
            tp_size=pg.tp_size,
            use_fp8=cfg.fp8,
            dtype=torch.bfloat16,
            bootstrap_backend=cfg.bootstrap_backend,
        )

    torch.manual_seed(cfg.seed + pg.dp_rank)
    torch.cuda.manual_seed(cfg.seed + pg.tp_rank)

    layer_args, layer_kwargs, input_shape = get_layer_args(
        layer_type=layer_cls,
        num_heads=cfg.num_heads,
        head_dim=cfg.head_dim,
        ffn_multiplier=cfg.ffn_multiplier,
        seq_length=cfg.seq_length,
        batch_size=cfg.batch_size,
        tp_group=pg.tp_group,
        tp_size=pg.tp_size,
        comm_overlap=cfg.comm_overlap,
    )

    # ── Step 4: Build model (with optional DDP) ───────────────────────
    model = build_model(
        layer_type=layer_cls,
        layer_args=layer_args,
        layer_kwargs=layer_kwargs,
        dp_group=pg.dp_group,
    )

    # ── Step 5: Overlapped training loop ──────────────────────────────
    optim = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)

    fp8_recipe = DelayedScaling(
        fp8_format=Format.HYBRID,
        amax_history_len=cfg.amax_history_len,
        amax_compute_algo=cfg.amax_compute_algo,
    )

    _print("Starting training iterations...")
    for i in range(cfg.num_iters):
        _print(f"    Iter {i + 1}", group=pg.tp_group, debug=True)

        x = torch.randn(input_shape, dtype=torch.float32, device="cuda", requires_grad=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            with te.autocast(
                enabled=cfg.fp8,
                recipe=fp8_recipe,
                amax_reduction_group=pg.nccl_world,
            ):
                y = model(x)
                out = y[0] if isinstance(y, tuple) else y
                loss = out.sum()

        loss.backward()
        optim.step()

    torch.cuda.synchronize()
    _print("Finished training!")

    # Cleanup
    destroy_userbuffers()
    dist.destroy_process_group()

    return 0


def main():
    args = parse_args()
    cfg = load_config(args.config)
    cfg = merge_cli_overrides(cfg, args)

    logger.info("Resolved config: %s", cfg)
    sys.exit(train(cfg))


if __name__ == "__main__":
    main()
