"""
Userbuffers setup for communication-GEMM overlap.

Userbuffers allocate IPC-shared memory regions that allow NCCL collective
communication (all-gather, reduce-scatter) to proceed concurrently with GEMM
kernels on separate CUDA streams.  This module wraps the TE ``initialize_ub``
and ``destroy_ub`` calls.
"""

from __future__ import annotations

import logging
from typing import List

import torch
import transformer_engine.pytorch as te

logger = logging.getLogger(__name__)


def init_userbuffers(
    *,
    seq_length: int,
    batch_size: int,
    hidden_size: int,
    tp_size: int,
    use_fp8: bool = False,
    dtype: torch.dtype = torch.bfloat16,
    bootstrap_backend: str = "nccl",
) -> None:
    """Initialise the Userbuffers shared-memory communicator.

    This must be called **before** constructing any TE layers that have overlap
    flags enabled.

    Args:
        seq_length: Sequence length (tokens).
        batch_size: Micro-batch size.
        hidden_size: Model hidden dimension (num_heads * head_dim).
        tp_size: Tensor-parallel group size.
        use_fp8: Whether FP8 quantised communication is required.
        dtype: Data type for the shared buffers.
        bootstrap_backend: Communications backend for host-tensor collectives
            during Userbuffers bootstrapping (``"nccl"``, ``"gloo"``, or ``"mpi"``).
    """
    batched_size = seq_length * batch_size
    quant_mode = (
        te.module.base.UserBufferQuantizationMode.FP8
        if use_fp8
        else te.module.base.UserBufferQuantizationMode.NONE
    )
    logger.info(
        "Initialising Userbuffers: shape=[%d, %d], tp_size=%d, fp8=%s, backend=%s",
        batched_size,
        hidden_size,
        tp_size,
        use_fp8,
        bootstrap_backend,
    )
    te.module.base.initialize_ub(
        [batched_size, hidden_size],
        tp_size,
        quantization_modes=[quant_mode],
        dtype=dtype,
        bootstrap_backend=bootstrap_backend,
    )


def destroy_userbuffers() -> None:
    """Tear down the Userbuffers communicator and free shared memory."""
    logger.info("Destroying Userbuffers communicator")
    te.module.base.destroy_ub()
