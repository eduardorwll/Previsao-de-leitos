"""Testes do modelo de timing de surto (B3)."""

from __future__ import annotations

import numpy as np
import polars as pl

from previsao_leitos.demand.surge_timing import (
    SurgeTimingModel,
    _weeks_to_peak,
    summarize_surge_timing,
)


def _panel(n_regions: int = 3, n_weeks: int = 120) -> pl.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for r in range(n_regions):
        base = 100.0 + r * 30
        for w in range(n_weeks):
            season = 1.0 + 0.3 * np.sin(2 * np.pi * w / 52.0)
            rows.append(
                {
                    "nome_regiao_saude": f"R{r}",
                    "ano_epi": 2021 + w // 52,
                    "semana_epi": w % 52 + 1,
                    "uti_adulto_diarias": base * season + rng.normal(scale=4.0),
                    "chuva_sem_mm": rng.uniform(0, 200),
                    "api_max_sem": rng.uniform(0, 50),
                    "remanso_lagunar_idx": rng.uniform(0, 1),
                    "el_nino_intensity": rng.uniform(-1, 1),
                    "prob_enchente_f03_oof": rng.uniform(0, 1),
                }
            )
    return pl.DataFrame(rows)


def test_weeks_to_peak_is_bounded_and_positive() -> None:
    df = _panel()
    labeled = _weeks_to_peak(df, "uti_adulto_diarias", "nome_regiao_saude")
    v = labeled["weeks_to_peak"].drop_nulls()
    assert v.min() >= 1
    assert v.max() <= 12


def test_surge_timing_fit_predict_flag_and_summary() -> None:
    df = _panel()
    train = df.filter(pl.col("ano_epi") <= 2022)
    model = SurgeTimingModel().fit(train, target_col="uti_adulto_diarias")
    pred = model.predict(df.filter(pl.col("ano_epi") == 2023))
    assert "weeks_to_peak_pred" in pred.columns
    assert "surge_flag" in pred.columns
    assert (pred["weeks_to_peak_pred"] >= 1).all()
    assert (pred["weeks_to_peak_pred"] <= 12).all()

    labeled = _weeks_to_peak(df, "uti_adulto_diarias", "nome_regiao_saude")
    joined = pred.join(
        labeled.select(["nome_regiao_saude", "ano_epi", "semana_epi", "weeks_to_peak"]),
        on=["nome_regiao_saude", "ano_epi", "semana_epi"],
        how="left",
    )
    summary = summarize_surge_timing(joined)
    assert 0.0 <= summary["precision"] <= 1.0
    assert 0.0 <= summary["recall"] <= 1.0
    assert np.isfinite(summary["mae_weeks"])
