"""
Comm+GEMM Overlap Training — source package.

Modules:
    distributed  – Process-group initialization and helpers.
    model        – TE layer construction with tensor-parallel and overlap flags.
    overlap      – Userbuffers initialization for communication-GEMM overlap.
    utils        – Configuration loading, logging, and CLI parsing.
"""
