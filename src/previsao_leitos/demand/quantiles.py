"""Contratos leves de quantis, interface DemandForecaster e prefixos monotônicos (ADR-0001).

Módulo sem dependências pesadas (`statsmodels`/`sklearn`/`scipy`) para evitar
acoplamento circular entre modelos de demanda e calibradores conformais.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np
import polars as pl

QUANTILE_LEVELS: tuple[float, ...] = (0.10, 0.50, 0.90, 0.95)
QUANTILE_COL_NAMES: tuple[str, ...] = ("pred_p10", "pred_p50", "pred_p90", "pred_p95")

#: Coluna canônica de probabilidade de choque hidrológico *out-of-fold* causal (F03).
SHOCK_COL: str = "prob_enchente_f03_oof"

#: Prefixos hidrológicos/climáticos monotônicos não-decrescentes (ADR-0001).
MONOTONE_POSITIVE_PREFIXES: tuple[str, ...] = (
    "chuva_montante_multihop",
    "chuva_sem_mm",
    "api_max_sem",
    "prob_enchente_f03",
    "severidade_hidro_f03",
    "remanso_lagunar_idx",
    "exposicao_aterro_ativa",
    "el_nino_intensity",
)


class DemandForecaster(Protocol):
    """Interface unificada de modelos probabilísticos ex-ante (quantis P10/P50/P90/P95)."""

    @property
    def model_name(self) -> str: ...

    def fit(self, train_df: pl.DataFrame, feature_cols: Sequence[str]) -> DemandForecaster: ...

    def predict_quantiles(self, df: pl.DataFrame) -> pl.DataFrame: ...


def enforce_non_crossing_non_negative(
    q10: np.ndarray,
    q50: np.ndarray,
    q90: np.ndarray,
    q95: np.ndarray,
) -> pl.DataFrame:
    """Garante 0 <= P10 <= P50 <= P90 <= P95 por ordenação monotônica linha a linha."""
    stacked = np.vstack([q10, q50, q90, q95]).T
    stacked = np.maximum(0.0, stacked)
    stacked.sort(axis=1)
    return pl.DataFrame(
        {
            "pred_p10": stacked[:, 0],
            "pred_p50": stacked[:, 1],
            "pred_p90": stacked[:, 2],
            "pred_p95": stacked[:, 3],
        }
    )


def entity_col(df: pl.DataFrame) -> str:
    """Resolve o nome da coluna de entidade regional (`nome_regiao_saude` ou `entity`)."""
    return "nome_regiao_saude" if "nome_regiao_saude" in df.columns else "entity"
