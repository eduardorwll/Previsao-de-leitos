"""Guarda de deriva das `stress_cols` do calibrador conformal (F33 etapa 2).

O calibrador declara estressores hidrológicos por nome. Quando um nome deixa de
existir nos frames do modelo, `_compute_scale` o ignora em silêncio e a escala
roda com menos estressores do que o declarado. Este teste trava esse contrato:
toda `stress_col` default precisa ser um lag de `DYNAMIC_FEATURE_COLS`.
"""

from __future__ import annotations

import inspect

import polars as pl

from previsao_leitos.demand.baselines import PersistenceForecaster
from previsao_leitos.demand.calibration import ConformalFloodCalibrator
from previsao_leitos.demand.modeling import DYNAMIC_FEATURE_COLS


def _default_stress_cols() -> tuple[str, ...]:
    sig = inspect.signature(ConformalFloodCalibrator.__init__)
    default = sig.parameters["stress_cols"].default
    return tuple(default)


def test_default_stress_cols_exist_as_model_lags() -> None:
    lags = {f"{col}_lag{lag}" for col in DYNAMIC_FEATURE_COLS for lag in (0, 1, 2)}
    missing = [col for col in _default_stress_cols() if col not in lags]
    assert not missing, f"stress_cols sem coluna correspondente nos frames: {missing}"


def test_conformal_keeps_all_default_stress_stats() -> None:
    n = 60
    frame = pl.DataFrame(
        {
            "y_origin": [100.0] * n,
            "y_target": [100.0 + i % 7 for i in range(n)],
            "target_y": [100.0 + i % 7 for i in range(n)],
            "api_max_sem_lag0": [10.0 + i % 5 for i in range(n)],
            "chuva_montante_multihop_lag0": [20.0 + i % 3 for i in range(n)],
            "remanso_lagunar_idx_lag0": [0.1 * (i % 4) for i in range(n)],
        }
    )
    base = PersistenceForecaster().fit(frame, [])
    calibrator = ConformalFloodCalibrator(base_model=base)
    calibrator.fit_calibration(train_df=frame, cal_df=frame)
    assert set(calibrator._stress_stats) == set(_default_stress_cols())
    assert "api_montante_pond_lag0" not in calibrator._stress_stats
