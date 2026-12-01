"""Módulo de hidrologia calibrada (Feature F03/F03.1: HydroFiLM-ENSO + Accelerator + OOF).

Usa importação preguiçosa (PEP 562 `__getattr__`) para preservar o contrato C-07:
importar `previsao_leitos.hydrology.device` (ex.: `previsao-leitos doctor`) não
carrega `torch` nem `lightning` na inicialização da CLI.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from previsao_leitos.hydrology.calibration import TemperatureScaler
    from previsao_leitos.hydrology.dataset import IndexedHydroSequenceDataset
    from previsao_leitos.hydrology.device import (
        AcceleratorSpec,
        release_gpu_memory,
        resolve_accelerator,
    )
    from previsao_leitos.hydrology.model import HydroFiLMMonotonicNet, HydroLightningModule
    from previsao_leitos.hydrology.oof import (
        NeuralHydroOofReport,
        audit_autograd_monotonicity,
        audit_dataset_autograd_monotonicity,
        derive_causal_hydro_fold_targets,
        generate_causal_hydro_oof_predictions,
        generate_neural_hydro_oof_predictions,
    )

_EXPORTS: dict[str, tuple[str, str]] = {
    "TemperatureScaler": ("previsao_leitos.hydrology.calibration", "TemperatureScaler"),
    "IndexedHydroSequenceDataset": (
        "previsao_leitos.hydrology.dataset",
        "IndexedHydroSequenceDataset",
    ),
    "AcceleratorSpec": ("previsao_leitos.hydrology.device", "AcceleratorSpec"),
    "release_gpu_memory": ("previsao_leitos.hydrology.device", "release_gpu_memory"),
    "resolve_accelerator": ("previsao_leitos.hydrology.device", "resolve_accelerator"),
    "HydroFiLMMonotonicNet": ("previsao_leitos.hydrology.model", "HydroFiLMMonotonicNet"),
    "HydroLightningModule": ("previsao_leitos.hydrology.model", "HydroLightningModule"),
    "NeuralHydroOofReport": ("previsao_leitos.hydrology.oof", "NeuralHydroOofReport"),
    "audit_autograd_monotonicity": (
        "previsao_leitos.hydrology.oof",
        "audit_autograd_monotonicity",
    ),
    "audit_dataset_autograd_monotonicity": (
        "previsao_leitos.hydrology.oof",
        "audit_dataset_autograd_monotonicity",
    ),
    "derive_causal_hydro_fold_targets": (
        "previsao_leitos.hydrology.oof",
        "derive_causal_hydro_fold_targets",
    ),
    "generate_causal_hydro_oof_predictions": (
        "previsao_leitos.hydrology.oof",
        "generate_causal_hydro_oof_predictions",
    ),
    "generate_neural_hydro_oof_predictions": (
        "previsao_leitos.hydrology.oof",
        "generate_neural_hydro_oof_predictions",
    ),
}

__all__ = [
    "AcceleratorSpec",
    "HydroFiLMMonotonicNet",
    "HydroLightningModule",
    "IndexedHydroSequenceDataset",
    "NeuralHydroOofReport",
    "TemperatureScaler",
    "audit_autograd_monotonicity",
    "audit_dataset_autograd_monotonicity",
    "derive_causal_hydro_fold_targets",
    "generate_causal_hydro_oof_predictions",
    "generate_neural_hydro_oof_predictions",
    "release_gpu_memory",
    "resolve_accelerator",
]


def __getattr__(name: str) -> Any:
    spec = _EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = spec
    return getattr(import_module(mod_name), attr_name)
