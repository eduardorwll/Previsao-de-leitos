"""Testes Prove-It obrigatórios (C-09): invariante de não-vazamento temporal e espacial."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import polars as pl
import pytest

from previsao_leitos.audit.backtest import run_rolling_backtest
from previsao_leitos.audit.metrics import (
    compute_xcorr_lag,
    evaluate_probabilistic_predictions,
)
from previsao_leitos.audit.model_benchmark import (
    _count_shock_response_violations,
    _peak_timing_error,
    _scorecard_from_row,
    run_benchmark,
)
from previsao_leitos.demand.adaptive_conformal import (
    AgACIConformalCalibrator,
    SPCIConformalCalibrator,
)
from previsao_leitos.demand.baselines import PersistenceForecaster, SeasonalNaiveForecaster
from previsao_leitos.demand.modeling import (
    TARGET_SPECS,
    attach_capacity,
    make_modeling_splits,
)
from previsao_leitos.demand.models import QuantileGBDTForecaster, RegimeStackedAgaciForecaster
from previsao_leitos.demand.registry import get_candidate
from previsao_leitos.demand.surge_timing import _weeks_to_peak
from previsao_leitos.domain import DataContractError
from previsao_leitos.geo.enso_teleconnections import (
    build_causal_enso_weekly_features,
    parse_noaa_oni_table,
)


def _synthetic_panel(
    years: tuple[int, ...] = (2020, 2021, 2022, 2023, 2024, 2025, 2026),
    n_regions: int = 4,
) -> pl.DataFrame:
    rng = np.random.default_rng(77)
    rows: list[dict[str, object]] = []
    for i in range(n_regions):
        entity = f"Regiao_{i}"
        basin = f"Bacia_{i % 2}"
        cap = 280.0 if i % 2 == 0 else 60.0
        for year in years:
            for week in range(1, 53):
                season = 0.70 + 0.08 * np.sin(2.0 * np.pi * week / 52.0)
                rain = float(rng.uniform(0.0, 120.0))
                shock = float(min(1.0, rain / 180.0))
                rate = season + 0.10 * shock
                rows.append(
                    {
                        "nome_regiao_saude": entity,
                        "bacia_id": basin,
                        "ano_epi": year,
                        "semana_epi": week,
                        "uti_adulto_diarias": cap * 7.0 * rate,
                        "diarias_uti_total_ativas": cap * 7.0 * rate * 1.1,
                        "clinico_pacientes_dia": cap * 3.0 * rate,
                        "respiratorio_pacientes_dia": cap * 2.0 * rate,
                        "chuva_sem_mm": rain,
                        "chuva_montante_multihop": rain * 1.2,
                        "api_max_sem": rain * 0.8,
                        "remanso_lagunar_idx": shock * 0.5,
                        "exposicao_aterro_ativa": float(i % 2),
                        "prob_enchente_f03_oof": shock,
                        "severidade_hidro_f03_oof": shock * 1.8,
                        "el_nino_intensity": float(rng.normal(0.0, 0.4)),
                        "enso_regime": "neutro" if week % 3 else "el_nino",
                        "frac_urbano": 0.4 + 0.1 * i,
                        "frac_floresta": 0.2,
                        "indice_aterro_varzea": 0.05 * i,
                        "cnes_uti_sus_leitos": cap if (year != 2021 or week > 10) else 0.0,
                        "cnes_total_sus_leitos": cap * 3.0,
                    }
                )
    return pl.DataFrame(rows)


def _load_run_surge_timing_module() -> ModuleType:
    path = Path(__file__).resolve().parents[2] / "scripts" / "run_surge_timing.py"
    spec = importlib.util.spec_from_file_location("run_surge_timing_script", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_c09_attach_capacity_respects_train_end_year_and_blocks_future_leak() -> None:
    panel = _synthetic_panel(years=(2020, 2021, 2022, 2023, 2024))
    perturbed = panel.with_columns(
        pl.when(pl.col("ano_epi") >= 2023)
        .then(pl.col("uti_adulto_diarias") * 100.0 + 50_000.0)
        .otherwise(pl.col("uti_adulto_diarias"))
        .alias("uti_adulto_diarias"),
        pl.when(pl.col("ano_epi") >= 2023)
        .then(pl.col("cnes_uti_sus_leitos") * 25.0)
        .otherwise(pl.col("cnes_uti_sus_leitos"))
        .alias("cnes_uti_sus_leitos"),
    )

    cap_a = attach_capacity(panel, TARGET_SPECS["uti_adulto"], train_end_year=2022)
    cap_b = attach_capacity(perturbed, TARGET_SPECS["uti_adulto"], train_end_year=2022)

    sub_a = cap_a.filter(pl.col("ano_epi") <= 2022).select(
        ["nome_regiao_saude", "ano_epi", "semana_epi", "capacidade_sem", "porte_regional"]
    )
    sub_b = cap_b.filter(pl.col("ano_epi") <= 2022).select(
        ["nome_regiao_saude", "ano_epi", "semana_epi", "capacidade_sem", "porte_regional"]
    )
    assert sub_a.equals(sub_b)


def test_c09_regime_stacked_agaci_freezes_threshold_on_cal_df() -> None:
    panel = _synthetic_panel(years=(2020, 2021, 2022, 2023, 2024))
    splits = make_modeling_splits(panel, target="uti_adulto", eval_year=2024)
    model = RegimeStackedAgaciForecaster(
        weights=(0.3, 0.5), vol_quantiles=(0.5, 0.7), max_iter=30, random_state=7
    ).fit(splits.train_df, splits.feature_cols)
    model.fit_calibration(cal_df=splits.cal_df)
    thr_frozen = model.vol_threshold
    assert np.isfinite(thr_frozen)

    base_preds = model.predict_quantiles(splits.eval_df)
    perturbed_eval = splits.eval_df.with_columns(
        pl.when(pl.col("target_semana_epi") >= 30)
        .then(pl.col("y_origin") * 100.0 + 99_000.0)
        .otherwise(pl.col("y_origin"))
        .alias("y_origin")
    )
    pert_preds = model.predict_quantiles(perturbed_eval)
    assert model.vol_threshold == pytest.approx(thr_frozen)

    early_mask = splits.eval_df["target_semana_epi"].to_numpy() < 30
    np.testing.assert_allclose(
        base_preds["pred_p50"].to_numpy()[early_mask],
        pert_preds["pred_p50"].to_numpy()[early_mask],
        atol=1e-12,
    )


def test_c09_noaa_oni_causality_blocks_in_quarter_sst_leak() -> None:
    raw_a = (
        "SEAS YR TOTAL ANOM\n"
        "DJF 2023 26.0 -0.5\n"
        "JFM 2023 26.5 -0.3\n"
        "FMA 2023 27.0 0.1\n"
        "MAM 2023 27.2 0.4\n"
        "AMJ 2023 27.8 2.2\n"
    )
    raw_b = raw_a.replace("AMJ 2023 27.8 2.2", "AMJ 2023 27.8 -1.8")
    wk_a = build_causal_enso_weekly_features(
        parse_noaa_oni_table(raw_a), lags=(1, 4), publication_lag_days=7
    )
    wk_b = build_causal_enso_weekly_features(
        parse_noaa_oni_table(raw_b), lags=(1, 4), publication_lag_days=7
    )
    # AMJ 2023 (Abr-Mai-Jun) fecha em 2023-06-30; +7d = 2023-07-07 (semana ISO 28).
    # Todas as semanas de maio e junho (<= 27) não podem ver AMJ 2023.
    early_a = wk_a.filter((pl.col("ano_epi") == 2023) & (pl.col("semana_epi") <= 27))
    early_b = wk_b.filter((pl.col("ano_epi") == 2023) & (pl.col("semana_epi") <= 27))
    assert early_a.height > 0
    assert early_a.equals(early_b)


def test_c09_splits_include_2023_enforce_cal_eval_boundary_and_holdout_guards() -> None:
    panel = _synthetic_panel(years=(2020, 2021, 2022, 2023, 2024, 2025, 2026))
    with pytest.raises(DataContractError, match="holdout"):
        make_modeling_splits(panel, target="uti_adulto", eval_year=2026)
    with pytest.raises(DataContractError, match="44"):
        make_modeling_splits(panel, target="uti_adulto", eval_year=2025)

    splits_25 = make_modeling_splits(panel, target="uti_adulto", eval_year=2025, eval_max_week=44)
    assert 2023 in splits_25.train_df["target_ano_epi"].unique().to_list()
    assert splits_25.cal_df["target_ano_epi"].max() == 2024
    # Fronteira h=2: origem mínima de eval_df é 2024 sem. 51; semana 52 de cal_year não maturou.
    assert int(splits_25.cal_df["target_semana_epi"].max()) <= 51

    # Perturbar a demanda da semana 52 de 2024 não altera cal_df nem semana 1 de 2025 no online.
    pert_panel = panel.with_columns(
        pl.when((pl.col("ano_epi") == 2024) & (pl.col("semana_epi") == 52))
        .then(pl.col("uti_adulto_diarias") * 50.0 + 100_000.0)
        .otherwise(pl.col("uti_adulto_diarias"))
        .alias("uti_adulto_diarias")
    )
    splits_pert = make_modeling_splits(
        pert_panel, target="uti_adulto", eval_year=2025, eval_max_week=44
    )
    assert splits_25.cal_df.equals(splits_pert.cal_df)

    base = QuantileGBDTForecaster(max_iter=20, random_state=7).fit(
        splits_25.train_df, splits_25.feature_cols
    )
    agaci_a = AgACIConformalCalibrator(base_model=base).fit_calibration(cal_df=splits_25.cal_df)
    agaci_b = AgACIConformalCalibrator(base_model=base).fit_calibration(cal_df=splits_pert.cal_df)
    w1_mask = splits_25.eval_df["target_semana_epi"] == 1
    qa = agaci_a.predict_quantiles_online(splits_25.eval_df).filter(w1_mask)
    qb = agaci_b.predict_quantiles_online(splits_pert.eval_df).filter(w1_mask)
    assert qa.equals(qb)

    spci_a = SPCIConformalCalibrator(base_model=base, seed=7).fit_calibration(
        cal_df=splits_25.cal_df
    )
    spci_b = SPCIConformalCalibrator(base_model=base, seed=7).fit_calibration(
        cal_df=splits_pert.cal_df
    )
    sa = spci_a.predict_quantiles_online(splits_25.eval_df).filter(w1_mask)
    sb = spci_b.predict_quantiles_online(splits_pert.eval_df).filter(w1_mask)
    assert sa.equals(sb)


def test_c09_backtest_eval_max_week_truncates_only_2025() -> None:
    panel = _synthetic_panel(years=(2021, 2022, 2023, 2024, 2025))
    res = run_rolling_backtest(
        panel,
        target="uti_adulto",
        eval_years=(2024, 2025),
        candidates="persistencia",
        eval_max_week=44,
        n_boot=5,
    )
    w24 = res.predictions.filter(pl.col("eval_year") == 2024)["target_week"]
    w25 = res.predictions.filter(pl.col("eval_year") == 2025)["target_week"]
    assert int(w24.max()) == 52
    assert int(w25.max()) <= 44


def test_c09_surge_timing_entity_boundary_nan_safety_and_year_guard() -> None:
    df_a = pl.DataFrame(
        {
            "nome_regiao_saude": ["A"] * 6 + ["B"] * 6,
            "ano_epi": [2023] * 12,
            "semana_epi": list(range(1, 7)) + list(range(1, 7)),
            "uti_adulto_diarias": [10.0] * 6 + [9999.0] * 6,
        }
    )
    df_b = df_a.with_columns(
        pl.when(pl.col("nome_regiao_saude") == "B")
        .then(pl.lit(1.0))
        .otherwise(pl.col("uti_adulto_diarias"))
        .alias("uti_adulto_diarias")
    )
    out_a = _weeks_to_peak(df_a, "uti_adulto_diarias", "nome_regiao_saude").filter(
        pl.col("nome_regiao_saude") == "A"
    )
    out_b = _weeks_to_peak(df_b, "uti_adulto_diarias", "nome_regiao_saude").filter(
        pl.col("nome_regiao_saude") == "A"
    )
    assert out_a.equals(out_b)
    # Últimas 3 semanas de A são todas NaN após shift(-2); não podem virar índice 0 -> 1.0.
    assert np.isnan(out_a["weeks_to_peak"][-1])

    # Leading NaNs em `seg` não podem retornar 1.0 (índice 0).
    df_nan = pl.DataFrame(
        {
            "nome_regiao_saude": ["X"] * 7,
            "ano_epi": [2023] * 7,
            "semana_epi": list(range(1, 8)),
            "uti_adulto_diarias": [10.0, None, None, None, 10.0, 20.0, 90.0],
        }
    )
    out_nan = _weeks_to_peak(df_nan, "uti_adulto_diarias", "nome_regiao_saude")
    assert out_nan["weeks_to_peak"][0] == pytest.approx(4.0)

    # Script guard: holdout bloqueado, 2025 sem truncamento bloqueado e rótulo não espia ano+1.
    mod = _load_run_surge_timing_module()
    panel = _synthetic_panel(years=(2021, 2022, 2023, 2024, 2025, 2026), n_regions=2)
    with pytest.raises(DataContractError, match="holdout"):
        mod.run_surge_timing_eval(panel, target="uti_adulto", train_end=2024, eval_year=2026)
    with pytest.raises(DataContractError, match="44"):
        mod.run_surge_timing_eval(panel, target="uti_adulto", train_end=2023, eval_year=2025)

    panel_pert = panel.with_columns(
        pl.when(pl.col("ano_epi") == 2025)
        .then(pl.col("uti_adulto_diarias") * 100.0 + 50_000.0)
        .otherwise(pl.col("uti_adulto_diarias"))
        .alias("uti_adulto_diarias")
    )
    pred_a, _ = mod.run_surge_timing_eval(
        panel, target="uti_adulto", train_end=2023, eval_year=2024
    )
    pred_b, _ = mod.run_surge_timing_eval(
        panel_pert, target="uti_adulto", train_end=2023, eval_year=2024
    )
    assert pred_a.equals(pred_b)


def test_c09_shock_monotonicity_audit_uses_lagged_feature_cols() -> None:
    class _AntiMonotonicLagModel:
        @property
        def model_name(self) -> str:
            return "anti_mono"

        def fit(
            self, train_df: pl.DataFrame, feature_cols: tuple[str, ...]
        ) -> _AntiMonotonicLagModel:
            del train_df, feature_cols
            return self

        def predict_quantiles(self, df: pl.DataFrame) -> pl.DataFrame:
            p50 = 100.0 - 10.0 * df["prob_enchente_f03_oof_lag0"].to_numpy()
            return pl.DataFrame(
                {
                    "pred_p10": p50 - 5.0,
                    "pred_p50": p50,
                    "pred_p90": p50 + 5.0,
                    "pred_p95": p50 + 8.0,
                }
            )

    eval_df = pl.DataFrame(
        {
            "prob_enchente_f03_oof_lag0": [0.1, 0.2, 0.3],
            "prob_enchente_f03_oof_lag1": [0.1, 0.2, 0.3],
        }
    )
    violations = _count_shock_response_violations(
        _AntiMonotonicLagModel(),
        eval_df,
        feature_cols=("prob_enchente_f03_oof_lag0", "prob_enchente_f03_oof_lag1"),
    )
    assert violations == 3


def test_c09_peak_timing_and_xcorr_lag_respect_week_values_and_phase() -> None:
    # Semanas esparsas e fora de ordem: pico real na semana 20, previsto na semana 10 -> erro = 10.
    eval_df = pl.DataFrame(
        {
            "nome_regiao_saude": ["R1", "R1", "R1"],
            "target_semana_epi": [20, 1, 10],
            "target_y": [500.0, 100.0, 200.0],
        }
    )
    p50 = np.array([150.0, 100.0, 600.0])
    err = _peak_timing_error(
        eval_df,
        p50,
        entity_col="nome_regiao_saude",
        week_col="target_semana_epi",
        target_col="target_y",
    )
    assert err == pytest.approx(10.0)

    weeks = np.arange(1, 53, dtype=np.float64)
    obs = 100.0 + 30.0 * np.sin(2.0 * np.pi * weeks / 52.0)
    pred_late_2 = 100.0 + 30.0 * np.sin(2.0 * np.pi * (weeks - 2.0) / 52.0)
    pred_early_3 = 100.0 + 30.0 * np.sin(2.0 * np.pi * (weeks + 3.0) / 52.0)
    wave_df = pl.DataFrame(
        {
            "nome_regiao_saude": ["R1"] * 52,
            "target_semana_epi": list(range(1, 53)),
            "target_y": obs,
        }
    )
    assert compute_xcorr_lag(wave_df, obs) == pytest.approx(0.0)
    assert compute_xcorr_lag(wave_df, pred_late_2) == pytest.approx(2.0)
    assert compute_xcorr_lag(wave_df, pred_early_3) == pytest.approx(-3.0)


def test_c09_persistence_p50_pure_seed_propagation_and_online_flags() -> None:
    train_df = pl.DataFrame(
        {
            "y_origin": [10.0, 10.0, 10.0, 10.0, 10.0],
            "y_seasonal_naive": [10.0, 10.0, 10.0, 10.0, 10.0],
            "target_y": [30.0, 35.0, 40.0, 45.0, 50.0],
        }
    )
    eval_df = pl.DataFrame({"y_origin": [12.0, 15.0], "y_seasonal_naive": [11.0, 14.0]})
    for cls in (PersistenceForecaster, SeasonalNaiveForecaster):
        m = cls().fit(train_df, [])
        preds = m.predict_quantiles(eval_df)
        anchor_col = "y_origin" if cls is PersistenceForecaster else "y_seasonal_naive"
        expected = eval_df[anchor_col].to_numpy()
        np.testing.assert_allclose(preds["pred_p50"].to_numpy(), expected, atol=1e-12)

    assert get_candidate("f041_agaci").online is True
    assert get_candidate("f041_spci").online is True

    m1 = get_candidate("gbdt_v1").factory(seed=101)
    m2 = get_candidate("gbdt_v1").factory(seed=202)
    assert getattr(m1, "_seed", None) == 101
    assert getattr(m2, "_seed", None) == 202
    s1 = get_candidate("f041_spci").factory(seed=101)
    s2 = get_candidate("f041_spci").factory(seed=202)
    assert getattr(s1, "_seed", None) == 101
    assert getattr(s2, "_seed", None) == 202


def test_c09_scorecard_has_no_dummy_constants_and_uses_basin_bootstrap() -> None:
    panel = _synthetic_panel(years=(2020, 2021, 2022, 2023, 2024))
    splits = make_modeling_splits(panel, target="uti_adulto", eval_year=2024)
    res = run_benchmark(
        splits,
        run_id="c09-check",
        candidates="persistencia,gbdt_agaci",
        n_boot=20,
        seed=13,
    )
    assert "xcorr_lag" in res.metrics.columns
    assert "ece" in res.metrics.columns
    assert "interior_specificity" in res.metrics.columns
    row_dict = res.metrics.filter(pl.col("candidate") == "gbdt_agaci").row(0, named=True)
    card = _scorecard_from_row(row_dict, prefix="test")
    assert card.ece is not None and card.ece > 0.0

    # `evaluate_probabilistic_predictions` usa `bacia_id` quando presente e faz fallback sem erro.
    preds_dummy = pl.DataFrame(
        {
            "pred_p10": splits.eval_df["y_origin"].to_numpy() * 0.9,
            "pred_p50": splits.eval_df["y_origin"].to_numpy(),
            "pred_p90": splits.eval_df["y_origin"].to_numpy() * 1.1,
            "pred_p95": splits.eval_df["y_origin"].to_numpy() * 1.2,
        }
    )
    ev_with_basin = evaluate_probabilistic_predictions(
        splits.eval_df, preds_dummy, model_name="p", n_boot=30, seed=11
    )
    ev_no_basin = evaluate_probabilistic_predictions(
        splits.eval_df.drop("bacia_id"), preds_dummy, model_name="p", n_boot=30, seed=11
    )
    assert np.isfinite(float(str(ev_with_basin["mase_ci95_low"])))
    assert np.isfinite(float(str(ev_no_basin["mase_ci95_low"])))
