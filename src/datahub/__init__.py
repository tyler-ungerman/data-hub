"""Public API for the local data catalog and hardware-aware model estimates."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .catalog import catalog_path
from .config import resolve_config
from .hardware import HardwareProfile, detect_hardware
from .scoring import ModelSpec, QuantTier, parse_parameters, score_model

try:
    __version__ = version("datahub-cli")
except PackageNotFoundError:
    __version__ = "0+unknown"

__all__ = ["__version__", "detect_hardware", "evaluate_model", "get_dataset_dir", "get_model_path"]


def get_dataset_dir(dataset_id: str, *, data_root: str | Path | None = None) -> Path:
    """Return the indexed dataset path, using its exact ID or unique name."""
    return catalog_path("datasets", dataset_id, resolve_config(data_root=data_root))


def get_model_path(model_id: str, *, data_root: str | Path | None = None) -> Path:
    """Return the indexed model file or bundle path by exact ID or unique name."""
    return catalog_path("models", model_id, resolve_config(data_root=data_root))


def evaluate_model(
    model: str | ModelSpec,
    hardware: HardwareProfile | None = None,
    *,
    params: int | None = None,
    active_params: int | None = None,
    task: str = "",
    max_context: int = 8192,
) -> QuantTier:
    """Estimate fit for a model ID or an explicit model specification."""
    if isinstance(model, str):
        total, active = parse_parameters(model)
        # An explicit total for a dense model also controls active parameters by default.
        inferred_active = active if active != total or params is None else params
        model = ModelSpec(model, params or total, active_params or inferred_active, task)
    return score_model(model, hardware or detect_hardware(), max_context)
