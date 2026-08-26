"""Configuration, data contracts, embeddings, priors and evaluation tools."""

from .config import PROJECT_ROOT, resolve_sim_device, resolve_train_device
from .model_registry import get_model, load_registry

__all__ = [
    "PROJECT_ROOT",
    "get_model",
    "load_registry",
    "resolve_sim_device",
    "resolve_train_device",
]
