"""Load and validate the model registry used by every public entry point."""

from __future__ import annotations

import json
from pathlib import Path

from .config import MODEL_OUTPUT_DIR, PROJECT_ROOT


REGISTRY_PATH = PROJECT_ROOT / "configs" / "models.json"


def load_registry(path: Path | str = REGISTRY_PATH) -> dict:
    """Return the validated registry keyed by stable model identifier."""
    path = Path(path)
    payload = json.loads(path.read_text())
    models = payload.get("models")
    if not isinstance(models, list) or not models:
        raise ValueError(f"{path}: 'models' must be a non-empty list")

    keyed: dict[str, dict] = {}
    for model in models:
        model_id = model.get("id")
        if not isinstance(model_id, str) or not model_id:
            raise ValueError(f"{path}: every model needs a non-empty string id")
        if model_id in keyed:
            raise ValueError(f"{path}: duplicate model id {model_id!r}")
        if model.get("scope") not in {"reference", "univariate", "multivariate"}:
            raise ValueError(f"{path}: invalid scope for {model_id!r}")
        if not isinstance(model.get("artifact_aliases", []), list):
            raise ValueError(f"{path}: artifact_aliases must be a list for {model_id!r}")
        keyed[model_id] = model

    payload["by_id"] = keyed
    payload["path"] = str(path.resolve())
    return payload


def get_model(model_id: str, path: Path | str = REGISTRY_PATH) -> dict:
    registry = load_registry(path)
    try:
        return registry["by_id"][model_id]
    except KeyError as exc:
        known = ", ".join(sorted(registry["by_id"]))
        raise KeyError(f"unknown model {model_id!r}; choose one of: {known}") from exc


def model_output_dir(model_id: str) -> Path:
    """Canonical model-centric output directory."""
    return MODEL_OUTPUT_DIR / model_id
