#!/usr/bin/env python3
"""
Benchmark communication-GEMM overlap versus standard tensor-parallel training.

Runs the same model configuration with and without overlap and reports the
per-iteration wall-clock time difference.

Usage:
    torchrun --nnodes=1 --nproc-per-node=$(nvidia-smi -L | wc -l) \\
        scripts/benchmark.py --num-iters 20 --num-heads 64 --head-dim 128
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
import warnings

import torch
import torch.distributed as dist

import transformer_engine.pytorch as te
import transformer_engine.pytorch.cpp_extensions as tex
from transformer_engine.common.recipe import Format, DelayedScaling

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.distributed import init_process_groups, dist_print
from src.model import get_layer_args
from src.model.builder import resolve_layer_type, build_model
from src.overlap import init_userbuffers, destroy_userbuffers

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] = "1"
if not tex.device_supports_multicast():
    os.environ["UB_SKIPMC"] = "1"


def _run_iterations(
    model: torch.nn.Module,
    input_shape: list,
    num_iters: int,
    fp8: bool,
    fp8_recipe,
    nccl_world,
    warmup: int = 3,
) -> float:
    """Run *num_iters* training steps and return mean wall-clock time per step (ms)."""
    optim = torch.optim.Adam(model.parameters(), lr=0.0001)

    # Warmup
    for _ in range(warmup):
        x = torch.randn(input_shape, dtype=torch.float32, device="cuda", requires_grad=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            with te.autocast(enabled=fp8, recipe=fp8_recipe, amax_reduction_group=nccl_world):
                y = model(x)
                out = y[0] if isinstance(y, tuple) else y
                loss = out.sum()
        loss.backward()
        optim.step()
    torch.cuda.synchronize()

    # Timed iterations
    start = time.perf_counter()
    for _ in range(num_iters):
        x = torch.randn(input_shape, dtype=torch.float32, device="cuda", requires_grad=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            with te.autocast(enabled=fp8, recipe=fp8_recipe, amax_reduction_group=nccl_world):
                y = model(x)
                out = y[0] if isinstance(y, tuple) else y
                loss = out.sum()
        loss.backward()
        optim.step()
    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return elapsed_ms / num_iters


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("-i", "--num-iters", type=int, default=20, help="Timed iterations.")
    parser.add_argument("-b", "--batch-size", type=int, default=2)
    parser.add_argument("-s", "--seq-length", type=int, default=2048)
    parser.add_argument("-n", "--num-heads", type=int, default=64)
    parser.add_argument("-d", "--head-dim", type=int, default=128)
    parser.add_argument("--layer-type", type=str, default="TransformerLayer")
    parser.add_argument("--fp8", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    pg = init_process_groups()
    layer_cls = resolve_layer_type(args.layer_type)
    hidden_size = args.num_heads * args.head_dim
    fp8_recipe = DelayedScaling(fp8_format=Format.HYBRID, amax_history_len=32, amax_compute_algo="max")

    def _print(msg):
        dist_print(msg, world_rank=pg.world_rank, group=pg.nccl_world)

    # ── Run WITH overlap ──────────────────────────────────────────────
    init_userbuffers(
        seq_length=args.seq_length,
        batch_size=args.batch_size,
        hidden_size=hidden_size,
        tp_size=pg.tp_size,
        use_fp8=args.fp8,
        bootstrap_backend="nccl",
    )
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    layer_args, layer_kwargs, input_shape = get_layer_args(
        layer_type=layer_cls,
        num_heads=args.num_heads,
        head_dim=args.head_dim,
        ffn_multiplier=4,
        seq_length=args.seq_length,
        batch_size=args.batch_size,
        tp_group=pg.tp_group,
        tp_size=pg.tp_size,
        comm_overlap=True,
    )
    model_overlap = build_model(
        layer_type=layer_cls,
        layer_args=layer_args,
        layer_kwargs=layer_kwargs,
        dp_group=None,
    )
    time_overlap = _run_iterations(
        model_overlap, input_shape, args.num_iters, args.fp8, fp8_recipe, pg.nccl_world
    )
    del model_overlap
    destroy_userbuffers()
    torch.cuda.empty_cache()

    # ── Run WITHOUT overlap ───────────────────────────────────────────
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    layer_args_no, layer_kwargs_no, input_shape_no = get_layer_args(
        layer_type=layer_cls,
        num_heads=args.num_heads,
        head_dim=args.head_dim,
        ffn_multiplier=4,
        seq_length=args.seq_length,
        batch_size=args.batch_size,
        tp_group=pg.tp_group,
        tp_size=pg.tp_size,
        comm_overlap=False,
    )
    model_baseline = build_model(
        layer_type=layer_cls,
        layer_args=layer_args_no,
        layer_kwargs=layer_kwargs_no,
        dp_group=None,
    )
    time_baseline = _run_iterations(
        model_baseline, input_shape_no, args.num_iters, args.fp8, fp8_recipe, pg.nccl_world
    )
    del model_baseline
    torch.cuda.empty_cache()

    # ── Report ────────────────────────────────────────────────────────
    speedup = time_baseline / time_overlap if time_overlap > 0 else float("inf")
    _print(f"\n{'='*60}")
    _print(f"  Benchmark: {args.layer_type} | {args.num_heads} heads x {args.head_dim}d")
    _print(f"  Sequence length: {args.seq_length}  |  Batch size: {args.batch_size}")
    _print(f"  TP size: {pg.tp_size}  |  FP8: {args.fp8}")
    _print(f"{'='*60}")
    _print(f"  Without overlap: {time_baseline:.2f} ms/iter")
    _print(f"  With overlap:    {time_overlap:.2f} ms/iter")
    _print(f"  Speedup:         {speedup:.2f}x")
    _print(f"{'='*60}\n")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
