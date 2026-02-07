"""
Configuration loading and merging.

Supports a YAML config file with CLI overrides.  The final resolved
configuration is stored in a plain :class:`TrainingConfig` dataclass.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml


@dataclass
class TrainingConfig:
    """Resolved training configuration."""

    # Model
    num_heads: int = 64
    head_dim: int = 128
    ffn_multiplier: int = 4
    layer_type: str = "TransformerLayer"

    # Training
    num_iters: int = 5
    batch_size: int = 2
    seq_length: int = 2048
    learning_rate: float = 0.0001
    seed: int = 1234

    # Precision
    fp8: bool = False
    fp8_format: str = "HYBRID"
    amax_history_len: int = 32
    amax_compute_algo: str = "max"

    # Parallelism
    num_replicas: int = 1
    use_global_replica_count: bool = False

    # Overlap
    comm_overlap: bool = True
    bootstrap_backend: str = "nccl"

    # Runtime
    tcp_init: bool = False
    bind_to_device: bool = False
    verbose: bool = False
    debug: bool = False

    @property
    def hidden_size(self) -> int:
        return self.num_heads * self.head_dim


def load_config(path: Optional[str] = None) -> TrainingConfig:
    """Load a YAML config file and return a :class:`TrainingConfig`.

    Args:
        path: Path to a YAML config file.  If ``None``, return defaults.

    Returns:
        A populated :class:`TrainingConfig`.
    """
    cfg = TrainingConfig()
    if path is None:
        return cfg

    raw = yaml.safe_load(Path(path).read_text())
    if raw is None:
        return cfg

    # Flatten nested YAML sections
    flat: dict = {}
    for section in raw.values():
        if isinstance(section, dict):
            flat.update(section)

    field_names = {f.name for f in cfg.__dataclass_fields__.values()}
    # Map YAML key aliases
    alias_map = {"enabled": "comm_overlap", "learning_rate": "learning_rate"}
    for key, value in flat.items():
        mapped = alias_map.get(key, key)
        if mapped in field_names:
            setattr(cfg, mapped, value)

    return cfg


def merge_cli_overrides(cfg: TrainingConfig, args: argparse.Namespace) -> TrainingConfig:
    """Merge CLI arguments on top of a loaded config (CLI wins).

    Args:
        cfg: Base config loaded from a YAML file.
        args: Parsed argparse namespace.

    Returns:
        The mutated *cfg* with CLI overrides applied.
    """
    cli_map = {
        "num_iters": "num_iters",
        "batch_size": "batch_size",
        "seq_length": "seq_length",
        "num_heads": "num_heads",
        "head_dim": "head_dim",
        "layer_type": "layer_type",
        "seed": "seed",
        "fp8": "fp8",
        "no_comm_overlap": None,  # handled specially
        "num_replicas": "num_replicas",
        "use_global_replica_count": "use_global_replica_count",
        "tcp_init": "tcp_init",
        "bind_to_device": "bind_to_device",
        "bootstrap_backend": "bootstrap_backend",
        "verbose": "verbose",
        "debug": "debug",
    }
    for cli_name, cfg_name in cli_map.items():
        if not hasattr(args, cli_name):
            continue
        val = getattr(args, cli_name)
        if cfg_name is None:
            # Special handling
            if cli_name == "no_comm_overlap" and val:
                cfg.comm_overlap = False
        elif val is not None:
            setattr(cfg, cfg_name, val)

    # bootstrap_backend == "nccl" forces bind_to_device
    if cfg.bootstrap_backend == "nccl":
        cfg.bind_to_device = True

    return cfg
