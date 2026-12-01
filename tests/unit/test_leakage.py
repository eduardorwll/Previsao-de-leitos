"""Testes Prove-It obrigatórios (C-09): invariante de não-vazamento temporal e espacial."""

from __future__ import annotations

import importlib.util
from datetime import date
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
from previsao_leitos.hydrology.oof import (
    derive_causal_hydro_fold_targets,
    generate_causal_hydro_oof_predictions,
    generate_neural_hydro_oof_predictions,
)
from previsao_leitos.ingestion.srag_vintage import (
    NON_UTI_COUNT_COLS,
    UTI_COUNT_COLS,
    aggregate_srag_region_weeks,
    validate_srag_outputs_for_raw_cleanup,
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


def _load_script_module(script_name: str, module_name: str) -> ModuleType:
    path = Path(__file__).resolve().parents[2] / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_run_surge_timing_module() -> ModuleType:
    return _load_script_module("run_surge_timing.py", "run_surge_timing_script")


def _synthetic_hydro_panel(
    years: tuple[int, ...] = (2019, 2020, 2021, 2022, 2023, 2024, 2025),
    n_regions: int = 2,
    n_weeks: int = 52,
) -> pl.DataFrame:
    rng = np.random.default_rng(123)
    rows: list[dict[str, object]] = []
    for i in range(n_regions):
        ent = f"R{i}"
        for yr in years:
            for wk in range(1, n_weeks + 1):
                rain = float(rng.gamma(2.0, 25.0))
                api = float(rain * 0.6 + 15.0 * np.sin(2.0 * np.pi * wk / 52.0) + 20.0)
                up_api = float(api * 1.1)
                remanso = float(0.2 + 0.5 * (wk in (18, 19, 20)))
                rows.append(
                    {
                        "nome_regiao_saude": ent,
                        "ano_epi": yr,
                        "semana_epi": wk,
                        "chuva_sem_mm": rain,
                        "chuva_montante_pond": rain * 1.1,
                        "chuva_montante_multihop": rain * 1.1,
                        "api_max_sem": api,
                        "api_montante_pond": up_api,
                        "remanso_lagunar_idx": remanso,
                        "umidade_solo_sem": 0.35,
                        "temp_media_sem_c": 20.0,
                        "week_sin": float(np.sin(2.0 * np.pi * wk / 52.0)),
                        "week_cos": float(np.cos(2.0 * np.pi * wk / 52.0)),
                        "el_nino_intensity": 1.2 if yr >= 2023 else -0.3,
                        "oni_c_lag4": 1.2 if yr >= 2023 else -0.3,
                        "frac_urbano": 0.5 + 0.1 * i,
                        "frac_banhado_agua": 0.1,
                        "frac_area_polder_regiao": 0.05,
                        "indice_aterro_varzea": 0.1 * i,
                        "frac_floresta": 0.3 - 0.05 * i,
                    }
                )
    return pl.DataFrame(rows)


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


def test_c09_derive_causal_hydro_fold_targets_ignores_future_years() -> None:
    panel = _synthetic_hydro_panel(years=(2020, 2021, 2022, 2023, 2024))
    pert = panel.with_columns(
        [
            pl.when(pl.col("ano_epi") >= 2023)
            .then(pl.col(c) * 100.0 + 500.0)
            .otherwise(pl.col(c))
            .alias(c)
            for c in ("chuva_sem_mm", "api_max_sem", "api_montante_pond", "remanso_lagunar_idx")
        ]
    )

    out_a = derive_causal_hydro_fold_targets(panel, fold_train_end_year=2022)
    out_b = derive_causal_hydro_fold_targets(pert, fold_train_end_year=2022)

    cols = ["ctx_rain_mean", "ctx_rain_std", "y_sev_t2", "y_event_t2"]
    sub_a = out_a.filter(pl.col("target_ano_epi") <= 2022).select(cols)
    sub_b = out_b.filter(pl.col("target_ano_epi") <= 2022).select(cols)
    assert sub_a.height > 0
    assert sub_a.equals(sub_b)


def test_c09_f03_neural_oof_per_fold_isolation_and_target_year_boundary() -> None:
    panel = _synthetic_hydro_panel(years=(2019, 2020, 2021, 2022, 2023, 2024, 2025))
    kw: dict[str, object] = {
        "entity_col": "nome_regiao_saude",
        "dyn_cols": ("chuva_sem_mm", "api_max_sem", "week_sin", "week_cos"),
        "ctx_cols": ("ctx_rain_mean", "ctx_rain_std"),
        "enso_cols": ("el_nino_intensity", "oni_c_lag4"),
        "mono_pos_cols": ("frac_urbano", "indice_aterro_varzea"),
        "mono_neg_cols": ("frac_floresta",),
        "event_col": "y_event_t2",
        "severity_col": "y_sev_t2",
        "seq_len": 4,
        "max_epochs": 1,
        "batch_size": 64,
        "hidden_dim": 8,
        "num_heads": 2,
        "seeds": (42,),
        "requested_device": "cpu",
        "derive_targets_per_fold": True,
    }

    oof_base, _ = generate_neural_hydro_oof_predictions(panel, **kw)  # type: ignore[arg-type]

    # (a) Perturbar 2023+ não pode alterar OOF <= 2022 (pega ctx, z_stats, P90 e TemperatureScaler)
    pert_2023_plus = panel.with_columns(
        [
            pl.when(pl.col("ano_epi") >= 2023)
            .then(pl.col(c) * 100.0 + 500.0)
            .otherwise(pl.col(c))
            .alias(c)
            for c in ("chuva_sem_mm", "api_max_sem", "api_montante_pond", "remanso_lagunar_idx")
        ]
    )
    oof_pert, _ = generate_neural_hydro_oof_predictions(
        pert_2023_plus, **kw  # type: ignore[arg-type]
    )
    cols = [
        "nome_regiao_saude",
        "ano_epi",
        "semana_epi",
        "prob_enchente_f03_oof",
        "severidade_hidro_f03_oof",
    ]
    assert (
        oof_base.filter(pl.col("ano_epi") <= 2022)
        .select(cols)
        .equals(oof_pert.filter(pl.col("ano_epi") <= 2022).select(cols))
    )

    # (b) Perturbar (2022, w1) não pode alterar (2022, w>=20) via fit_raw/cal_raw (<= 2021)
    #     e perturbar (2023, w1) não pode alterar (2023, w>=20) via cal_raw (target_ano_epi <= 2022)
    pert_22_w1 = panel.with_columns(
        pl.when((pl.col("ano_epi") == 2022) & (pl.col("semana_epi") == 1))
        .then(pl.col("api_max_sem") * 50.0 + 5000.0)
        .otherwise(pl.col("api_max_sem"))
        .alias("api_max_sem")
    )
    oof_22_w1, _ = generate_neural_hydro_oof_predictions(
        pert_22_w1, **kw  # type: ignore[arg-type]
    )
    pert_23_w1 = panel.with_columns(
        pl.when((pl.col("ano_epi") == 2023) & (pl.col("semana_epi") == 1))
        .then(pl.col("api_max_sem") * 50.0 + 5000.0)
        .otherwise(pl.col("api_max_sem"))
        .alias("api_max_sem")
    )
    oof_23_w1, _ = generate_neural_hydro_oof_predictions(
        pert_23_w1, **kw  # type: ignore[arg-type]
    )
    late_22_a = oof_base.filter((pl.col("ano_epi") == 2022) & (pl.col("semana_epi") >= 20)).select(
        cols
    )
    late_22_b = oof_22_w1.filter((pl.col("ano_epi") == 2022) & (pl.col("semana_epi") >= 20)).select(
        cols
    )
    late_23_a = oof_base.filter((pl.col("ano_epi") == 2023) & (pl.col("semana_epi") >= 20)).select(
        cols
    )
    late_23_c = oof_23_w1.filter((pl.col("ano_epi") == 2023) & (pl.col("semana_epi") >= 20)).select(
        cols
    )
    assert late_22_a.height > 0 and late_23_a.height > 0
    assert late_22_a.equals(late_22_b)
    assert late_23_a.equals(late_23_c)


def test_c09_f03_neural_oof_2024_invariance_completeness_and_holdout_guard() -> None:
    panel_25 = _synthetic_hydro_panel(years=(2020, 2021, 2022, 2023, 2024, 2025))
    panel_24 = panel_25.filter(pl.col("ano_epi") <= 2024)
    kw: dict[str, object] = {
        "entity_col": "nome_regiao_saude",
        "dyn_cols": ("chuva_sem_mm", "api_max_sem", "week_sin", "week_cos"),
        "ctx_cols": ("ctx_rain_mean", "ctx_rain_std"),
        "enso_cols": ("el_nino_intensity", "oni_c_lag4"),
        "mono_pos_cols": ("frac_urbano", "indice_aterro_varzea"),
        "mono_neg_cols": ("frac_floresta",),
        "event_col": "y_event_t2",
        "severity_col": "y_sev_t2",
        "seq_len": 4,
        "max_epochs": 1,
        "batch_size": 64,
        "hidden_dim": 8,
        "num_heads": 2,
        "seeds": (42,),
        "requested_device": "cpu",
        "derive_targets_per_fold": True,
    }

    oof_24, _ = generate_neural_hydro_oof_predictions(panel_24, **kw)  # type: ignore[arg-type]
    oof_25, _ = generate_neural_hydro_oof_predictions(panel_25, **kw)  # type: ignore[arg-type]
    cols = [
        "nome_regiao_saude",
        "ano_epi",
        "semana_epi",
        "prob_enchente_f03_oof",
        "severidade_hidro_f03_oof",
    ]
    assert oof_24.filter(pl.col("ano_epi") == 2024).height == 2 * 52
    assert oof_25.filter(pl.col("ano_epi") <= 2024).select(cols).equals(oof_24.select(cols))

    pert_24 = panel_25.with_columns(
        pl.when(pl.col("ano_epi") == 2024)
        .then(pl.col("api_max_sem") * 20.0 + 1000.0)
        .otherwise(pl.col("api_max_sem"))
        .alias("api_max_sem")
    )
    oof_pert24, _ = generate_neural_hydro_oof_predictions(
        pert_24, **kw  # type: ignore[arg-type]
    )
    assert (
        oof_25.filter(pl.col("ano_epi") <= 2023)
        .select(cols)
        .equals(oof_pert24.filter(pl.col("ano_epi") <= 2023).select(cols))
    )

    panel_26 = _synthetic_hydro_panel(years=(2020, 2021, 2022, 2023, 2024, 2025, 2026), n_weeks=10)
    with pytest.raises(DataContractError, match="holdout"):
        generate_neural_hydro_oof_predictions(panel_26, **kw)  # type: ignore[arg-type]


def test_c09_f03_linear_oof_per_fold_calibration_target_year_and_holdout() -> None:
    rng = np.random.default_rng(19)
    rows: list[dict[str, object]] = []
    for yr in (2020, 2021, 2022, 2023, 2024, 2025):
        for wk in range(1, 53):
            rain = float(rng.gamma(2.0, 20.0))
            ev = 1.0 if rain > 45.0 else 0.0
            sev = max(0.0, (rain - 25.0) / 30.0)
            target_yr = yr if wk <= 50 else yr + 1
            rows.append(
                {
                    "nome_regiao_saude": "R10",
                    "ano_epi": yr,
                    "semana_epi": wk,
                    "target_ano_epi": target_yr,
                    "chuva": rain,
                    "api": rain * 0.7,
                    "y_ev": ev,
                    "y_sev": sev,
                }
            )
    df = pl.DataFrame(rows)
    oof_base = generate_causal_hydro_oof_predictions(
        df, feature_cols=("chuva", "api"), event_col="y_ev", severity_col="y_sev"
    )
    df_pert23 = df.with_columns(
        pl.when(pl.col("ano_epi") == 2023)
        .then(pl.lit(1.0))
        .otherwise(pl.col("y_ev"))
        .alias("y_ev")
    )
    oof_p23 = generate_causal_hydro_oof_predictions(
        df_pert23, feature_cols=("chuva", "api"), event_col="y_ev", severity_col="y_sev"
    )
    assert oof_base.filter(pl.col("ano_epi") <= 2022).equals(
        oof_p23.filter(pl.col("ano_epi") <= 2022)
    )

    df_pert25 = df.with_columns(
        pl.when(pl.col("ano_epi") == 2025)
        .then(pl.col("chuva") * 50.0)
        .otherwise(pl.col("chuva"))
        .alias("chuva")
    )
    oof_p25 = generate_causal_hydro_oof_predictions(
        df_pert25, feature_cols=("chuva", "api"), event_col="y_ev", severity_col="y_sev"
    )
    assert oof_base.filter(pl.col("ano_epi") <= 2024).equals(
        oof_p25.filter(pl.col("ano_epi") <= 2024)
    )

    df_26 = pl.concat(
        [
            df,
            pl.DataFrame(
                {
                    "nome_regiao_saude": ["R10"],
                    "ano_epi": [2026],
                    "semana_epi": [1],
                    "target_ano_epi": [2026],
                    "chuva": [10.0],
                    "api": [7.0],
                    "y_ev": [0.0],
                    "y_sev": [0.0],
                }
            ),
        ]
    )
    with pytest.raises(DataContractError, match="holdout"):
        generate_causal_hydro_oof_predictions(
            df_26, feature_cols=("chuva", "api"), event_col="y_ev", severity_col="y_sev"
        )


def test_c09_build_modeling_panel_blocks_historical_overwrite_and_incomplete_oof(
    tmp_path: Path,
) -> None:
    mod = _load_script_module("build_rs_modeling_panel.py", "build_rs_modeling_panel_script")

    oof_24, out_24 = mod.resolve_panel_io_paths(2024)
    assert oof_24.name == "rs_f03_hydro_oof_v3.parquet"
    assert out_24.name == "rs_modeling_panel_v3.parquet"

    oof_25, out_25 = mod.resolve_panel_io_paths(2025)
    assert oof_25.name == "rs_f03_hydro_oof_v3_2025.parquet"
    assert out_25.name == "rs_modeling_panel_v3_2025.parquet"

    with pytest.raises(ValueError, match="imutável"):
        mod.resolve_panel_io_paths(2025, out_path="data/processed/rs_modeling_panel_v3.parquet")

    with pytest.raises(ValueError, match="holdout"):
        mod.resolve_panel_io_paths(2026)

    panel_25 = _synthetic_panel(years=(2023, 2024, 2025), n_regions=2)
    panel_p = tmp_path / "panel_v3.parquet"
    panel_25.write_parquet(panel_p)

    oof_short = panel_25.filter(pl.col("ano_epi") <= 2024).select(
        [
            "nome_regiao_saude",
            "ano_epi",
            "semana_epi",
            "prob_enchente_f03_oof",
            "severidade_hidro_f03_oof",
        ]
    )
    oof_p = tmp_path / "oof_24.parquet"
    oof_short.write_parquet(oof_p)

    with pytest.raises(ValueError, match="insuficiente"):
        mod.build_modeling_panel(panel_path=panel_p, oof_path=oof_p, max_year=2025)


def test_c09_srag_iso_calendar_and_vintage_dt_digita_causality(tmp_path: Path) -> None:
    ibge = pl.DataFrame(
        {
            "id_municipio": ["4314902", "4305108", "4316907"],
            "id_regiao_saude": ["43001", "43002", "43003"],
        }
    )
    # 2024-12-30 -> ISO 2025-W01 (domingo 2025-01-05)
    # 2020-12-31 & 2021-01-01 -> ISO 2020-W53 (domingo 2021-01-03)
    # 2025-11-10 -> ISO 2025-W46 (> 44, deve ser truncada)
    # 2026-01-05 -> ISO 2026-W02 (proibida, deve ser excluída)
    base_rows: list[dict[str, object]] = []
    for _ in range(6):
        base_rows.append(
            {
                "DT_SIN_PRI": date(2024, 12, 30),
                "DT_DIGITA": date(2025, 1, 4),  # d0 (<= 2025-01-05)
                "UTI": "2",
                "CO_MUN_RES": "431490",
                "CLASSI_FIN": 5,
            }
        )
    for _ in range(5):
        base_rows.append(
            {
                "DT_SIN_PRI": date(2020, 12, 31),
                "DT_DIGITA": date(2021, 1, 10),  # d1 (<= 2021-01-10 = 2021-01-03 + 7d)
                "UTI": "1",
                "CO_MUN_RES": "430510",
                "CLASSI_FIN": 2,
            }
        )
    for _ in range(3):
        # Pequena célula (n=3 < 5) em não-UTI 2021-W01 na região 43001 -> deve ser suprimida!
        base_rows.append(
            {
                "DT_SIN_PRI": date(2021, 1, 4),
                "DT_DIGITA": date(2021, 1, 8),
                "UTI": "2",
                "CO_MUN_RES": "431490",
                "CLASSI_FIN": 1,
            }
        )
    # Linhas proibidas: 2025-W46 e 2026-W02
    for d_bad in (date(2025, 11, 10), date(2026, 1, 5)):
        base_rows.append(
            {
                "DT_SIN_PRI": d_bad,
                "DT_DIGITA": d_bad,
                "UTI": "2",
                "CO_MUN_RES": "431490",
                "CLASSI_FIN": 5,
            }
        )
    df_base = pl.DataFrame(base_rows)

    # Perturbação tardia: notificações de 2024-12-30 digitadas após 14 dias (> d1 = 2025-01-12)
    late_rows = pl.DataFrame(
        [
            {
                "DT_SIN_PRI": date(2024, 12, 30),
                "DT_DIGITA": date(2025, 1, 20),  # entra só em d3/d4/final, nunca em d0/d1
                "UTI": "2",
                "CO_MUN_RES": "431490",
                "CLASSI_FIN": 5,
            }
            for _ in range(7)
        ]
    )
    df_pert = pl.concat([df_base, late_rows])

    uti_a, non_uti_a, _ = aggregate_srag_region_weeks([df_base], ibge, max_year=2025)
    uti_b, non_uti_b, _ = aggregate_srag_region_weeks([df_pert], ibge, max_year=2025)

    # Zero 2026 e 2025 truncado em <= 44
    assert int(non_uti_a["ano_epi"].max()) == 2025
    assert int(non_uti_a.filter(pl.col("ano_epi") == 2025)["semana_epi"].max()) <= 44
    assert int(uti_a.filter(pl.col("ano_epi") == 2025)["semana_epi"].max()) <= 44

    # 2020-12-31 foi para ano_epi=2020, semana_epi=53 (não 2021!)
    w53 = uti_a.filter(
        (pl.col("id_regiao_saude") == "43002")
        & (pl.col("ano_epi") == 2020)
        & (pl.col("semana_epi") == 53)
    )
    assert w53["srag_uti_adm"].item() == 5

    # Causalidade vintage: d0 e d1 em 2025-W01 são idênticos após adicionar d3 tardio
    w1_a = non_uti_a.filter(
        (pl.col("id_regiao_saude") == "43001")
        & (pl.col("ano_epi") == 2025)
        & (pl.col("semana_epi") == 1)
    )
    w1_b = non_uti_b.filter(
        (pl.col("id_regiao_saude") == "43001")
        & (pl.col("ano_epi") == 2025)
        & (pl.col("semana_epi") == 1)
    )
    assert w1_a["srag_non_uti_d0"].item() == 6
    assert w1_a["srag_non_uti_d1"].item() == 6
    assert w1_b["srag_non_uti_d0"].item() == 6
    assert w1_b["srag_non_uti_d1"].item() == 6
    assert w1_b["srag_non_uti_final"].item() == 13

    # LGPD: zero células 0 < n < 5, zeros verdadeiros preservados, e pequena célula (n=3) suprimida
    for df_chk, cols in ((uti_b, UTI_COUNT_COLS), (non_uti_b, NON_UTI_COUNT_COLS)):
        for col in cols:
            bad = df_chk.filter(pl.col(col).is_not_null() & (pl.col(col) > 0) & (pl.col(col) < 5))
            assert bad.is_empty(), f"Célula 0<n<5 em {col}"
    w1_21 = non_uti_a.filter(
        (pl.col("id_regiao_saude") == "43001")
        & (pl.col("ano_epi") == 2021)
        & (pl.col("semana_epi") == 1)
    )
    assert w1_21["srag_non_uti_final"].item() is None
    w2_21 = non_uti_a.filter(
        (pl.col("id_regiao_saude") == "43003")
        & (pl.col("ano_epi") == 2021)
        & (pl.col("semana_epi") == 2)
    )
    assert w2_21["srag_non_uti_final"].item() == 0

    uti_p = tmp_path / "uti.parquet"
    non_uti_p = tmp_path / "non_uti.parquet"
    uti_b.write_parquet(uti_p)
    non_uti_b.write_parquet(non_uti_p)
    validate_srag_outputs_for_raw_cleanup(uti_p, non_uti_p)

    with pytest.raises(DataContractError, match="holdout"):
        aggregate_srag_region_weeks([df_base], ibge, max_year=2026)


def test_run_rs_f03_hydrology_audit_2024_guard_handles_max_year_below_2024() -> None:
    """Regressão M3: `--max-year < 2024` não pode quebrar `Audit 2024` pós-gravação."""
    mod = _load_script_module("run_rs_f03_hydrology.py", "run_rs_f03_hydrology_script")
    panel = _synthetic_hydro_panel(years=(2021, 2022, 2023), n_regions=2, n_weeks=52)
    oof_out = pl.DataFrame(
        {
            "nome_regiao_saude": ["R0", "R1"],
            "ano_epi": [2023, 2023],
            "semana_epi": [10, 10],
            "prob_enchente_f03_oof": [0.1, 0.2],
            "severidade_hidro_f03_oof": [0.0, 0.1],
        }
    )
    line = mod._format_oof_audit_2024_line(oof_out, panel, max_year=2023)
    assert "indisponível" in line
    assert "--max-year=2023" in line


def test_build_readme_figures_uses_gbdt_agaci_and_guards_2025() -> None:
    """Regressão M3: `build_readme_figures.py` usa `gbdt_agaci` e trunca 2025 em <= 44."""
    mod = _load_script_module("build_readme_figures.py", "build_readme_figures_script")
    assert mod.MODELS == ("gbdt_agaci", "persistencia")
    assert mod._resolve_panel_path(None, (2024,)).name == "rs_modeling_panel_v3.parquet"
    assert mod._resolve_panel_path(None, (2025,)).name == "rs_modeling_panel_v3_2025.parquet"

