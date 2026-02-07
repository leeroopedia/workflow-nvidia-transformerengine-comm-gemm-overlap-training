# Comm+GEMM Overlap Training with NVIDIA Transformer Engine

> Overlap NCCL collective communication with GEMM operations during tensor-parallel training to maximize GPU utilization and training throughput.

## Overview

### What is this?

When training large models across multiple GPUs using tensor parallelism, each forward and backward pass requires collective communication (all-gather, reduce-scatter) to synchronise sharded weights and gradients. Normally these communication steps block compute, leaving GPUs idle. This workflow shows how to use NVIDIA Transformer Engine's **Userbuffers** system to run communication and matrix multiplication (GEMM) at the same time, hiding the communication latency behind useful compute.

### Why use this?

In standard tensor-parallel training, communication overhead grows as the number of GPUs increases, creating a bottleneck that limits scaling efficiency. By overlapping communication with GEMM:

- **GPU utilization increases** because the GPU is computing while the network transfers data.
- **Training step latency decreases** because communication no longer sits on the critical path.
- **Scaling efficiency improves** so you get closer to linear speedup when adding GPUs.

Without this technique, you would accept the communication overhead as an unavoidable cost of distributed training.

### When to use this?

Use this workflow when:

- You are training a Transformer model with **tensor parallelism** across GPUs connected via NVLink/NVSwitch (typically within a single DGX node).
- Communication overhead is a **significant fraction** of your training step time.
- You want to squeeze maximum throughput from expensive GPU hardware.

**Example use cases:**
- Training large language models (7B+ parameters) across 4-8 H100/A100 GPUs
- Benchmarking communication-overlap speedup for different model sizes
- Combining tensor parallelism with data parallelism for multi-node training

---

## Quick Start

### Prerequisites

- Python 3.10+
- PyTorch 2.1+
- NVIDIA Transformer Engine 1.7+
- Multiple NVIDIA GPUs with NVLink/NVSwitch (e.g. DGX H100, DGX A100)
- CUDA Toolkit 12.0+ and driver 535+ (for CUDA Multicast support on Hopper)
- NCCL

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-nvidia-transformerengine-comm-gemm-overlap-training.git
cd workflow-nvidia-transformerengine-comm-gemm-overlap-training
pip install -r requirements.txt
```

### Basic Usage

```bash
# Train with default config on all GPUs in the node
torchrun --nnodes=1 --nproc-per-node=$(nvidia-smi -L | wc -l) \
    scripts/train.py --config config/default.yaml
```

---

## Project Structure

```
workflow-nvidia-transformerengine-comm-gemm-overlap-training/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml            # Default hyperparameters and overlap settings
├── src/
│   ├── __init__.py
│   ├── distributed/
│   │   ├── __init__.py
│   │   └── process_groups.py   # TP/DP process group initialization
│   ├── model/
│   │   ├── __init__.py
│   │   └── builder.py          # TE layer construction with overlap flags
│   ├── overlap/
│   │   ├── __init__.py
│   │   └── userbuffers.py      # Userbuffers shared-memory setup
│   └── utils/
│       ├── __init__.py
│       └── config.py           # YAML config loading and CLI merging
├── scripts/
│   ├── train.py                # Main training entry point
│   └── benchmark.py            # Overlap vs. no-overlap comparison
└── tests/
    ├── __init__.py
    └── test_config.py          # Unit tests for configuration
```

**Why this structure?** This is an ML distributed training workflow, so the code is organised by responsibility: `distributed/` for process group management, `model/` for TE layer construction, `overlap/` for the Userbuffers communication system, and `utils/` for configuration. The `scripts/` directory provides clear entry points. This separation makes it straightforward to modify one concern (e.g. switching overlap strategies) without touching unrelated code.

---

## Configuration

Configuration is loaded from a YAML file and can be overridden by CLI flags (CLI wins).

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model.num_heads` | Number of attention heads | `64` |
| `model.head_dim` | Dimension per attention head | `128` |
| `model.ffn_multiplier` | FFN hidden size = multiplier * hidden_size | `4` |
| `model.layer_type` | TE layer to train (`TransformerLayer`, `LayerNormMLP`, etc.) | `TransformerLayer` |
| `training.num_iters` | Training iterations | `5` |
| `training.batch_size` | Micro-batch size | `2` |
| `training.seq_length` | Sequence length | `2048` |
| `precision.fp8` | Enable FP8 via `te.autocast` | `false` |
| `parallelism.num_replicas` | Data-parallel replicas (1 = pure TP) | `1` |
| `overlap.enabled` | Master toggle for comm+GEMM overlap | `true` |
| `overlap.bootstrap_backend` | Userbuffers bootstrap backend | `nccl` |

---

## Detailed Usage

### Step-by-Step Guide

The workflow executes five steps:

1. **Initialize Tensor-Parallel Groups** — Sets up the global NCCL process group, then splits ranks into tensor-parallel and (optionally) data-parallel sub-groups.

2. **Build the TE Model** — Constructs a Transformer Engine layer with `tp_group` and `tp_size` set for automatic weight sharding, plus overlap flags (`ub_overlap_ag`, `ub_overlap_rs`, `ub_bulk_dgrad`, `ub_bulk_wgrad`).

3. **Configure Communication Overlap** — Calls `initialize_ub()` to allocate Userbuffers shared-memory regions. These IPC buffers enable zero-copy all-gather and reduce-scatter that run concurrently with GEMM on separate CUDA streams.

4. **Optional DDP Wrapping** — If `num_replicas > 1`, wraps the model in `DistributedDataParallel` using the data-parallel group for gradient synchronisation across replicas.

5. **Overlapped Training Loop** — Runs forward/backward passes inside `te.autocast` (for optional FP8). Communication overlap is transparent: the TE layers automatically issue all-gather and reduce-scatter on separate streams during GEMM execution.

### Advanced Options

```bash
# Mixed tensor + data parallelism (2 DP replicas on 8 GPUs = TP size 4)
torchrun --nnodes=1 --nproc-per-node=8 \
    scripts/train.py --config config/default.yaml --num-replicas 2

# Enable FP8 precision
torchrun --nnodes=1 --nproc-per-node=8 \
    scripts/train.py --config config/default.yaml --fp8

# Disable overlap (baseline comparison)
torchrun --nnodes=1 --nproc-per-node=8 \
    scripts/train.py --config config/default.yaml --no-comm-overlap

# Benchmark overlap vs. no-overlap
torchrun --nnodes=1 --nproc-per-node=8 \
    scripts/benchmark.py --num-iters 20 --fp8

# Train a specific TE layer type
torchrun --nnodes=1 --nproc-per-node=8 \
    scripts/train.py --layer-type LayerNormMLP
```

### Environment Variables

| Variable | Description |
|----------|-------------|
| `CUDA_DEVICE_MAX_CONNECTIONS=1` | Required for correct CUDA stream scheduling with overlapped communication. Set automatically by the scripts. |
| `UB_SKIPMC=1` | Set automatically on devices without CUDA Multicast support (pre-Hopper). Falls back to IPC-based communication. |

---

## Development

### Running Tests

```bash
pytest tests/
```

### Code Style

The codebase uses type hints throughout and follows standard Python conventions. Docstrings use the Google style with `Args`, `Returns`, and `Raises` sections.

---

## References

- [NVIDIA Transformer Engine Repository](https://github.com/NVIDIA/TransformerEngine)
- [Transformer Engine User Guide](https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/index.html)
- [Comm+GEMM Overlap Example](https://github.com/NVIDIA/TransformerEngine/tree/main/examples/pytorch/comm_gemm_overlap)
- [Userbuffers Documentation](https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/examples/te_gemm_comm_overlap.html)

---

## License

This project is provided for educational purposes. The underlying Transformer Engine library is subject to [NVIDIA's license terms](https://github.com/NVIDIA/TransformerEngine/blob/main/LICENSE).
