"""Unit tests for configuration loading."""

from __future__ import annotations

import argparse
import os
import sys
import tempfile

import pytest
import yaml

# Ensure the project root is on sys.path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.utils.config import load_config, merge_cli_overrides, TrainingConfig


class TestTrainingConfig:
    """Tests for the TrainingConfig dataclass."""

    def test_defaults(self):
        cfg = TrainingConfig()
        assert cfg.num_heads == 64
        assert cfg.head_dim == 128
        assert cfg.hidden_size == 64 * 128
        assert cfg.comm_overlap is True
        assert cfg.fp8 is False

    def test_hidden_size_property(self):
        cfg = TrainingConfig(num_heads=32, head_dim=64)
        assert cfg.hidden_size == 32 * 64


class TestLoadConfig:
    """Tests for YAML config loading."""

    def test_load_none_returns_defaults(self):
        cfg = load_config(None)
        assert cfg.num_heads == 64

    def test_load_yaml(self, tmp_path):
        config_data = {
            "model": {"num_heads": 32, "head_dim": 64},
            "training": {"num_iters": 10, "batch_size": 4},
            "overlap": {"enabled": True},
        }
        config_file = tmp_path / "test.yaml"
        config_file.write_text(yaml.dump(config_data))

        cfg = load_config(str(config_file))
        assert cfg.num_heads == 32
        assert cfg.head_dim == 64
        assert cfg.num_iters == 10
        assert cfg.batch_size == 4

    def test_load_empty_yaml(self, tmp_path):
        config_file = tmp_path / "empty.yaml"
        config_file.write_text("")
        cfg = load_config(str(config_file))
        assert cfg.num_heads == 64  # defaults


class TestMergeCLI:
    """Tests for CLI override merging."""

    def test_cli_overrides_config(self):
        cfg = TrainingConfig(num_iters=5)
        args = argparse.Namespace(
            num_iters=20,
            batch_size=None,
            seq_length=None,
            num_heads=None,
            head_dim=None,
            layer_type=None,
            seed=None,
            fp8=False,
            no_comm_overlap=False,
            num_replicas=None,
            use_global_replica_count=False,
            tcp_init=False,
            bind_to_device=False,
            bootstrap_backend=None,
            verbose=False,
            debug=False,
        )
        cfg = merge_cli_overrides(cfg, args)
        assert cfg.num_iters == 20

    def test_no_comm_overlap_flag(self):
        cfg = TrainingConfig(comm_overlap=True)
        args = argparse.Namespace(
            num_iters=None,
            batch_size=None,
            seq_length=None,
            num_heads=None,
            head_dim=None,
            layer_type=None,
            seed=None,
            fp8=False,
            no_comm_overlap=True,
            num_replicas=None,
            use_global_replica_count=False,
            tcp_init=False,
            bind_to_device=False,
            bootstrap_backend=None,
            verbose=False,
            debug=False,
        )
        cfg = merge_cli_overrides(cfg, args)
        assert cfg.comm_overlap is False
