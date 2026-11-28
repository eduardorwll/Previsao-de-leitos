"""Teste do modelo delta-first com features exógenas (F36)."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from previsao_leitos.demand.models import ExogenousDeltaForecaster
from previsao_leitos.domain import DataContractError


def _frame(n: int, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    rain = rng.uniform(0.0, 200.0, size=n)
    api = rng.uniform(0.0, 50.0, size=n)
    y0 = rng.uniform(50.0, 300.0, size=n)
    delta = 0.05 * rain - 0.02 * api + rng.normal(scale=3.0, size=n)
    return pl.DataFrame(
        {
            "y_origin": y0,
            "y_roll4": y0,
            "y_roll12": y0,
            "y_dev_roll12": delta,
            "chuva_sem_mm": rain,
            "api_max_sem": api,
            "target_delta": delta,
            "target_y": y0 + delta,
        }
    )


def test_delta_first_excludes_anchor_features() -> None:
    df = _frame(400)
    feature_cols = (
        "y_origin",
        "y_roll4",
        "y_roll12",
        "y_dev_roll12",
        "chuva_sem_mm",
        "api_max_sem",
    )
    model = ExogenousDeltaForecaster(max_iter=60).fit(df, feature_cols)
    used = set(model._feature_cols)
    assert used == {"chuva_sem_mm", "api_max_sem"}
    assert not used & ExogenousDeltaForecaster.ANCHOR_COLS


def test_delta_first_predicts_ordered_non_negative_quantiles() -> None:
    df = _frame(400)
    feature_cols = ("y_origin", "y_roll12", "chuva_sem_mm", "api_max_sem")
    model = ExogenousDeltaForecaster(max_iter=60).fit(df, feature_cols)
    pred = model.predict_quantiles(df)
    assert pred.columns == ["pred_p10", "pred_p50", "pred_p90", "pred_p95"]
    assert (pred["pred_p10"] >= 0.0).all()
    assert (pred["pred_p10"] <= pred["pred_p50"]).all()
    assert (pred["pred_p50"] <= pred["pred_p90"]).all()
    assert (pred["pred_p90"] <= pred["pred_p95"]).all()


def test_delta_first_requires_anchor_for_reconstruction() -> None:
    df = _frame(200)
    model = ExogenousDeltaForecaster(max_iter=30).fit(df, ("chuva_sem_mm", "y_origin"))
    with pytest.raises((DataContractError, pl.exceptions.ColumnNotFoundError)):
        model.predict_quantiles(df.drop("y_origin"))


def test_delta_first_is_not_trained_on_anchor_signal() -> None:
    # y_origin idêntico ao alvo: sem as âncoras, o modelo não pode copiar o nível.
    df = _frame(300)
    model = ExogenousDeltaForecaster(max_iter=60).fit(df, ("y_origin", "y_roll12", "chuva_sem_mm"))
    assert "y_origin" not in model._feature_cols
    assert "y_roll12" not in model._feature_cols


def test_stacked_delta_chooses_weight_on_calibration_and_stays_ordered() -> None:
    from previsao_leitos.demand.models import StackedDeltaForecaster

    df = _frame(500)
    feature_cols = (
        "y_origin",
        "y_roll4",
        "y_roll12",
        "y_dev_roll12",
        "chuva_sem_mm",
        "api_max_sem",
    )
    model = StackedDeltaForecaster(max_iter=40).fit(df, feature_cols)
    model.fit_calibration(train_df=df, cal_df=df)
    assert 0.0 <= model.weight <= 0.6
    pred = model.predict_quantiles(df)
    assert (pred["pred_p10"] >= 0.0).all()
    assert (pred["pred_p10"] <= pred["pred_p50"]).all()
    assert (pred["pred_p50"] <= pred["pred_p90"]).all()
