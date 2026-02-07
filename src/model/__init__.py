"""TE layer construction with tensor-parallel and communication overlap flags."""

from src.model.builder import build_model, get_layer_args

__all__ = ["build_model", "get_layer_args"]
