"""
Build a Transformer Engine layer with tensor-parallel and overlap settings.

Supports all TE layer types:
  - te.Linear
  - te.LayerNormLinear
  - te.LayerNormMLP
  - te.MultiheadAttention
  - te.TransformerLayer

The overlap flags (ub_overlap_ag, ub_overlap_rs, ub_bulk_dgrad, ub_bulk_wgrad,
ub_tp_comm_overlap) control which GEMM operations have their associated
collective communication overlapped via the Userbuffers system.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Type

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

import transformer_engine.pytorch as te


# Mapping from human-friendly name to TE class
LAYER_MAP = {
    "linear": te.Linear,
    "layernormlinear": te.LayerNormLinear,
    "layernormmlp": te.LayerNormMLP,
    "multiheadattention": te.MultiheadAttention,
    "transformerlayer": te.TransformerLayer,
}


def resolve_layer_type(name: str) -> Type:
    """Resolve a layer type name (case-insensitive) to a TE class.

    Args:
        name: Layer type name, e.g. ``"TransformerLayer"``.

    Returns:
        The corresponding ``transformer_engine.pytorch`` class.

    Raises:
        ValueError: If the name is not recognised.
    """
    key = name.lower()
    if key not in LAYER_MAP:
        raise ValueError(
            f"Unknown TE layer type '{name}'. Choose from: {list(LAYER_MAP.keys())}"
        )
    return LAYER_MAP[key]


def get_layer_args(
    *,
    layer_type: Type,
    num_heads: int,
    head_dim: int,
    ffn_multiplier: int,
    seq_length: int,
    batch_size: int,
    tp_group: dist.ProcessGroup,
    tp_size: int,
    comm_overlap: bool,
) -> Tuple[List[Any], Dict[str, Any], List[int]]:
    """Compute positional args, keyword args, and input shape for a TE layer.

    Args:
        layer_type: TE module class.
        num_heads: Number of attention heads.
        head_dim: Dimension per attention head.
        ffn_multiplier: Multiplier for the feed-forward hidden size.
        seq_length: Input sequence length.
        batch_size: Input batch size.
        tp_group: Tensor-parallel process group.
        tp_size: Tensor-parallel group size.
        comm_overlap: Whether to enable communication-GEMM overlap.

    Returns:
        A tuple of ``(positional_args, keyword_args, input_shape)``.
    """
    hidden_size = num_heads * head_dim
    input_shape = [seq_length, batch_size, hidden_size]

    args: List[Any] = [hidden_size]
    kwargs: Dict[str, Any] = {
        "params_dtype": torch.float32,
        "device": "cuda",
        "tp_group": tp_group,
        "tp_size": tp_size,
        "sequence_parallel": True,
    }
    kwargs["ub_overlap_ag"] = comm_overlap

    if layer_type is te.Linear:
        input_shape[2] = hidden_size // tp_size
        args.append(hidden_size)
        kwargs["parallel_mode"] = "row"
        kwargs["ub_overlap_rs"] = comm_overlap
        kwargs["ub_name"] = "proj"
    else:
        input_shape[0] = seq_length // tp_size
        kwargs["ub_bulk_wgrad"] = comm_overlap
        kwargs["ub_bulk_dgrad"] = comm_overlap

        if layer_type is te.LayerNormLinear:
            args.append(3 * hidden_size)
            kwargs["parallel_mode"] = "column"
            kwargs["ub_name"] = "qkv"
        else:
            kwargs["set_parallel_mode"] = True
            kwargs["ub_overlap_rs"] = comm_overlap

            if layer_type in (te.LayerNormMLP, te.TransformerLayer):
                args.append(ffn_multiplier * hidden_size)
                kwargs["seq_length"] = seq_length

            if layer_type in (te.MultiheadAttention, te.TransformerLayer):
                args.append(num_heads)
                kwargs["attention_dropout"] = 0.0
                kwargs["fuse_qkv_params"] = True
                if layer_type is te.MultiheadAttention:
                    kwargs["input_layernorm"] = True
                else:
                    kwargs["ub_tp_comm_overlap"] = comm_overlap
                    kwargs["hidden_dropout"] = 0.0

    return args, kwargs, input_shape


def build_model(
    *,
    layer_type: Type,
    layer_args: List[Any],
    layer_kwargs: Dict[str, Any],
    dp_group: Optional[dist.ProcessGroup],
) -> torch.nn.Module:
    """Instantiate the TE layer and optionally wrap it in DDP.

    Args:
        layer_type: TE module class (e.g. ``te.TransformerLayer``).
        layer_args: Positional arguments for the layer constructor.
        layer_kwargs: Keyword arguments for the layer constructor.
        dp_group: Data-parallel process group.  ``None`` means no DDP wrapping.

    Returns:
        A ready-to-train ``torch.nn.Module``.
    """
    model = layer_type(*layer_args, **layer_kwargs)
    if dp_group is not None:
        model = DistributedDataParallel(model, dim=1, process_group=dp_group)
    return model
