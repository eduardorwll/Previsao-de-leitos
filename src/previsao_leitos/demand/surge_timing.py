"""Modelo de timing de surto (B3): semanas até o pico e flag conservador de surto.

Fronteira obrigatória: *Not for patient care or live clinical use.*
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingRegressor

#: Janela (semanas) que define "surto iminente" para a flag.
FLAG_WINDOW: int = 3
#: Horizonte (semanas) dentro do qual o pico é procurado.
HORIZON: int = 12

DEFAULT_FEATURES: tuple[str, ...] = (
    "chuva_sem_mm",
    "api_max_sem",
    "remanso_lagunar_idx",
    "el_nino_intensity",
    "prob_enchente_f03_oof",
)


def _weeks_to_peak(df: pl.DataFrame, target_col: str, entity_col: str) -> pl.DataFrame:
    """Rótulo causal: semanas até o máximo das próximas `HORIZON` semanas (suavizado)."""
    if df.is_empty():
        return df.with_columns(pl.lit(None, dtype=pl.Float64).alias("weeks_to_peak"))
    smoothed = (
        df.sort([entity_col, "ano_epi", "semana_epi"])
        .with_columns(
            pl.col(target_col)
            .rolling_mean(window_size=4, min_samples=1)
            .shift(-2)
            .over(entity_col)
            .alias("_smooth")
        )
    )
    frames = []
    for entity in sorted(smoothed[entity_col].unique().to_list()):
        d = smoothed.filter(pl.col(entity_col) == entity).sort(["ano_epi", "semana_epi"])
        s = d["_smooth"].to_numpy().astype(np.float64)
        w2p = np.full(len(s), np.nan)
        for i in range(len(s)):
            seg = s[i + 1 : i + 1 + HORIZON]
            if len(seg) == 0 or not np.any(np.isfinite(seg)):
                continue
            w2p[i] = float(np.nanargmax(seg) + 1)
        frames.append(d.with_columns(pl.Series("weeks_to_peak", w2p)))
    return pl.concat(frames).drop("_smooth")


class SurgeTimingModel:
    """Regressor de `weeks_to_peak` + flag conservador (`weeks_to_peak <= 3`).

    Não é um `DemandForecaster`: ele não prevê ocupação, prevê o *instante* do pico.
    A flag tem alta precisão e recall modesto por construção — é um alerta conservador.
    """

    def __init__(
        self,
        *,
        feature_cols: Sequence[str] = DEFAULT_FEATURES,
        max_iter: int = 150,
        max_depth: int = 4,
        random_state: int = 42,
    ) -> None:
        self._feature_cols = tuple(feature_cols)
        self._model = HistGradientBoostingRegressor(
            max_iter=max_iter, max_depth=max_depth, random_state=random_state
        )
        self._target_col = ""
        self._entity_col = "nome_regiao_saude"

    @property
    def model_name(self) -> str:
        return "surge_timing"

    def fit(self, df: pl.DataFrame, *, target_col: str) -> SurgeTimingModel:
        labeled = _weeks_to_peak(df, target_col, self._entity_col)
        frame = labeled.with_columns(
            (np.sin(2 * np.pi * pl.col("semana_epi") / 52)).alias("_sin"),
            (np.cos(2 * np.pi * pl.col("semana_epi") / 52)).alias("_cos"),
        )
        cols = [target_col, *self._feature_cols, "_sin", "_cos"]
        clean = frame.drop_nulls(cols).filter(
            pl.col("weeks_to_peak").is_not_nan() & pl.col("weeks_to_peak").is_not_null()
        )
        self._target_col = target_col
        self._model.fit(clean.select(cols).to_numpy(), clean["weeks_to_peak"].to_numpy())
        return self

    def predict(self, df: pl.DataFrame) -> pl.DataFrame:
        frame = df.with_columns(
            (np.sin(2 * np.pi * pl.col("semana_epi") / 52)).alias("_sin"),
            (np.cos(2 * np.pi * pl.col("semana_epi") / 52)).alias("_cos"),
        )
        cols = [self._target_col, *self._feature_cols, "_sin", "_cos"]
        pred = np.asarray(
            self._model.predict(frame.select(cols).to_numpy().astype(np.float64)),
            dtype=np.float64,
        )
        return frame.with_columns(
            pl.Series("weeks_to_peak_pred", pred.clip(1.0, HORIZON)),
            (pl.Series("weeks_to_peak_pred", pred.clip(1.0, HORIZON)) <= FLAG_WINDOW).alias(
                "surge_flag"
            ),
        )


def summarize_surge_timing(pred_df: pl.DataFrame) -> dict[str, float]:
    """Avalia a flag contra os rótulos reais (`weeks_to_peak` presente em `pred_df`)."""
    if "weeks_to_peak" not in pred_df.columns:
        raise ValueError("pred_df precisa da coluna 'weeks_to_peak' (rótulo real).")
    actual = pred_df["weeks_to_peak"].to_numpy().astype(np.float64)
    pred = pred_df["weeks_to_peak_pred"].to_numpy().astype(np.float64)
    flag = pred_df["surge_flag"].to_numpy().astype(bool)
    valid = np.isfinite(actual)
    mae = float(np.mean(np.abs(actual[valid] - pred[valid]))) if np.any(valid) else float("nan")
    true_flag = np.zeros_like(actual, dtype=bool)
    true_flag[valid] = actual[valid] <= FLAG_WINDOW
    tp = int(np.sum(flag[valid] & true_flag[valid]))
    fp = int(np.sum(flag[valid] & ~true_flag[valid]))
    fn = int(np.sum(~flag[valid] & true_flag[valid]))
    recall = tp / max(tp + fn, 1)
    precision = tp / max(tp + fp, 1)
    return {
        "mae_weeks": mae,
        "precision": precision,
        "recall": recall,
        "flagged": int(np.sum(flag)),
        "true_surges": int(np.sum(true_flag)),
    }
