"""
Tensor-parallel and data-parallel process group initialization.

This module handles:
  1. Initialising the global NCCL process group.
  2. Splitting ranks into tensor-parallel (TP) and (optionally) data-parallel (DP) sub-groups.

The logic follows NVIDIA Transformer Engine's comm_gemm_overlap example:
  examples/pytorch/comm_gemm_overlap/te_layer_with_overlap.py
"""

from __future__ import annotations

import os
import socket
import sys
from dataclasses import dataclass
from typing import Optional

import torch
import torch.distributed as dist


@dataclass
class ProcessGroupInfo:
    """Container for all process-group handles produced during initialization."""

    nccl_world: dist.ProcessGroup
    tp_group: dist.ProcessGroup
    dp_group: Optional[dist.ProcessGroup]
    tp_size: int
    tp_rank: int
    dp_rank: int
    world_rank: int
    world_size: int
    local_rank: int


def dist_print(
    msg: str,
    *,
    world_rank: int,
    group: dist.ProcessGroup,
    src: int = 0,
    debug: bool = False,
    is_debug_mode: bool = False,
    error: bool = False,
) -> None:
    """Print utility that restricts output to the source rank of a group.

    Args:
        msg: Message to print.
        world_rank: Global rank of the calling process.
        group: Process group used for the barrier.
        src: Rank within *group* that should actually print.
        debug: If ``True``, the message is only printed when *is_debug_mode* is also ``True``.
        is_debug_mode: Global debug flag from the configuration.
        error: If ``True``, write to stderr instead of stdout.
    """
    if debug and not is_debug_mode:
        return
    group_rank = dist.get_rank(group)
    stream = sys.stderr if error else sys.stdout
    if group_rank == src:
        stream.write(f"[rank{world_rank}] {msg}\n")
    dist.barrier(group)


def init_process_groups(
    *,
    num_replicas: int = 1,
    use_global_replica_count: bool = False,
    tcp_init: bool = False,
    bind_to_device: bool = False,
    bootstrap_backend: str = "nccl",
) -> ProcessGroupInfo:
    """Initialise the global NCCL process group and create TP / DP sub-groups.

    Args:
        num_replicas: Number of data-parallel replicas. ``1`` means pure tensor-parallelism.
        use_global_replica_count: Treat *num_replicas* as total count rather than per-node.
        tcp_init: Use TCP-based init_method for ``init_process_group``.
        bind_to_device: Pass ``device_id`` to ``init_process_group``.
        bootstrap_backend: Backend for the Userbuffers bootstrap (``"nccl"`` forces bind_to_device).

    Returns:
        A :class:`ProcessGroupInfo` with all handles populated.
    """
    # Detect MPI or torchrun environment variables
    if "OMPI_COMM_WORLD_SIZE" in os.environ:
        world_rank = int(os.getenv("OMPI_COMM_WORLD_RANK", "0"))
        world_size = int(os.getenv("OMPI_COMM_WORLD_SIZE", "1"))
        local_rank = int(os.getenv("OMPI_COMM_WORLD_LOCAL_RANK", "0"))
        local_size = int(os.getenv("OMPI_COMM_WORLD_LOCAL_SIZE", "1"))
        tcp_init = True
        bind_to_device = True
        bootstrap_backend = "mpi"
    else:
        world_rank = int(os.getenv("RANK", "0"))
        world_size = int(os.getenv("WORLD_SIZE", "1"))
        local_rank = int(os.getenv("LOCAL_RANK", "0"))
        local_size = int(os.getenv("LOCAL_WORLD_SIZE", str(torch.cuda.device_count())))

    num_nodes = world_size // local_size
    torch.cuda.set_device(local_rank)

    # Build init kwargs
    dist_init_kwargs: dict = {
        "backend": "nccl",
        "rank": world_rank,
        "world_size": world_size,
    }
    if tcp_init or num_nodes > 1:
        if num_nodes > 1:
            assert "MASTER_ADDR" in os.environ, (
                "Multi-node run requires MASTER_ADDR to be set in the environment."
            )
        master_addr = os.getenv("MASTER_ADDR", socket.gethostbyname(socket.gethostname()))
        master_port = os.getenv("MASTER_PORT", "1234")
        dist_init_kwargs["init_method"] = f"tcp://{master_addr}:{master_port}"
    if bind_to_device or bootstrap_backend == "nccl":
        dist_init_kwargs["device_id"] = torch.device(f"cuda:{local_rank}")

    assert dist.is_nccl_available(), "NCCL backend is not available"
    dist.init_process_group(**dist_init_kwargs)
    nccl_world = dist.new_group(backend="nccl")

    # Determine TP / DP sizes
    total_replicas = num_replicas if use_global_replica_count else num_replicas * num_nodes
    tp_size = world_size // total_replicas

    if total_replicas > 1:
        ranks_per_replica = [
            [i * tp_size + t for t in range(tp_size)] for i in range(total_replicas)
        ]
        tp_group, _ = dist.new_subgroups_by_enumeration(ranks_per_replica, backend="nccl")

        ranks_tensor = torch.tensor(ranks_per_replica, dtype=torch.int32)
        dp_group, _ = dist.new_subgroups_by_enumeration(
            ranks_tensor.transpose(0, 1).tolist(), backend="nccl"
        )
    else:
        dp_group = None
        tp_group = nccl_world

    tp_rank = dist.get_rank(tp_group)
    tp_size = dist.get_world_size(tp_group)
    dp_rank = dist.get_rank(dp_group) if dp_group is not None else 0

    return ProcessGroupInfo(
        nccl_world=nccl_world,
        tp_group=tp_group,
        dp_group=dp_group,
        tp_size=tp_size,
        tp_rank=tp_rank,
        dp_rank=dp_rank,
        world_rank=world_rank,
        world_size=world_size,
        local_rank=local_rank,
    )
