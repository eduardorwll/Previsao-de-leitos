"""Testes unitários e provas C-09 (Prove-It) da Feature F56 (Onda 4: H9 a H13).

Verifica causalidade estrita, conservação exata de massa, monotonicidade
hidrológica (ADR-0001), não-cruzamento de quantis e lacre do holdout 2026.

Fronteira clínica: Not for patient care or live clinical use.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from previsao_leitos.audit.catchment_consolidation import (
    CatchmentConsolidationCriteria,
    CatchmentGraphConsolidator,
)
from previsao_leitos.demand.registry import champion_spec, get_candidate
from previsao_leitos.demand.wave4_models import (
    HEADROOM_FEATURE_COLS,
    LITTLE_FEATURE_COLS,
    ConvexMonotonicBlendForecaster,
    OnlineDriftAgACIForecaster,
    UtilMondrianAgACICalibrator,
    attach_queue_and_headroom_features,
    classify_origin_utilization_regime,
)
from previsao_leitos.domain import DataContractError


def _make_synthetic_splits(
    *, seed: int = 42, n_regions: int = 3
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, list[str]]:
    """Gera train/cal/eval sintéticos com deriva e regimes de utilização."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    feature_cols = [
        "y_origin",
        "y_roll4",
        "y_roll12",
        "rain_roll4_lag0",
        "api_7d_lag0",
        "frac_floresta",
        "target_week_sin",
        "target_week_cos",
    ]
    for r_idx in range(n_regions):
        reg = f"REG_{r_idx + 1}"
        cap = 140.0 + 70.0 * r_idx
        level = 0.60 * cap if r_idx == 0 else (0.95 * cap if r_idx == 1 else 1.25 * cap)
        drift_bias = 0.0
        for year in (2020, 2021, 2022, 2023):
            if year == 2023:
                drift_bias = 18.0 if r_idx == 2 else 8.0
            for wk in range(1, 37):
                rain = float(rng.gamma(2.0, 12.0))
                api = float(0.6 * rain + rng.uniform(0.0, 8.0))
                floresta = 0.25 + 0.1 * r_idx
                angle = 2.0 * np.pi * wk / 52.0
                y0 = float(max(5.0, level + 10.0 * np.sin(angle) + rng.normal(0.0, 4.0)))
                noise_sd = 22.0 if r_idx == 2 else 5.0
                y_tgt = float(
                    max(
                        5.0,
                        y0 + 0.35 * rain + 0.25 * api + drift_bias + rng.normal(0.0, noise_sd),
                    )
                )
                tgt_wk = wk + 2
                tgt_yr = year if tgt_wk <= 52 else year + 1
                if tgt_wk > 52:
                    tgt_wk -= 52
                rows.append(
                    {
                        "nome_regiao_saude": reg,
                        "ano_epi": year,
                        "semana_epi": wk,
                        "target_ano_epi": tgt_yr,
                        "target_semana_epi": tgt_wk,
                        "y_origin": y0,
                        "y_roll4": y0 * 0.98,
                        "y_roll12": level,
                        "rain_roll4_lag0": rain,
                        "api_7d_lag0": api,
                        "frac_floresta": floresta,
                        "target_week_sin": float(np.sin(angle)),
                        "target_week_cos": float(np.cos(angle)),
                        "capacidade_sem": cap,
                        "target_y": y_tgt,
                        "target_delta": y_tgt - y0,
                    }
                )
    full = pl.DataFrame(rows)
    train_df = full.filter(pl.col("target_ano_epi").is_in([2020, 2021]))
    cal_df = full.filter(pl.col("target_ano_epi") == 2022)
    eval_df = full.filter(pl.col("target_ano_epi") == 2023)
    return train_df, cal_df, eval_df, feature_cols


def _assert_valid_quantiles(preds: pl.DataFrame) -> None:
    p10 = preds["pred_p10"].to_numpy()
    p50 = preds["pred_p50"].to_numpy()
    p90 = preds["pred_p90"].to_numpy()
    p95 = preds["pred_p95"].to_numpy()
    assert np.all(np.isfinite(p10))
    assert np.all(p10 >= -1e-9)
    assert np.all(p10 <= p50 + 1e-9)
    assert np.all(p50 <= p90 + 1e-9)
    assert np.all(p90 <= p95 + 1e-9)


def test_h9_causal_invariance_and_monotonicity() -> None:
    """C-09 (H9): perturbar target_y futuro não altera previsões anteriores e 0 violações."""
    train_df, cal_df, eval_df, feat_cols = _make_synthetic_splits(seed=42)
    model = OnlineDriftAgACIForecaster(
        candidate_windows=(4, 8), horizon_weeks=2, max_iter=40, max_depth=4, random_state=42
    )
    model.fit(train_df, feat_cols)
    model.fit_calibration(cal_df=cal_df)

    w_sel, theta_sel = model.drift_params
    assert w_sel in (4, 8)
    assert 0.0 <= theta_sel <= 0.8

    pred_base = model.predict_quantiles_online(eval_df)
    _assert_valid_quantiles(pred_base)

    # Corrompe target_y apenas em semanas futuras (target_semana_epi >= 15)
    eval_corrupted = eval_df.with_columns(
        pl.when(pl.col("target_semana_epi") >= 15)
        .then(pl.col("target_y") + 9999.0)
        .otherwise(pl.col("target_y"))
        .alias("target_y")
    )
    pred_corrupted = model.predict_quantiles_online(eval_corrupted)

    # Previsões para origens <= semana 14 não podem enxergar target_semana_epi >= 15
    mask_early = (eval_df["semana_epi"] <= 14).to_numpy()
    assert np.any(mask_early)
    for col in ("pred_p10", "pred_p50", "pred_p90", "pred_p95"):
        np.testing.assert_allclose(
            pred_base[col].to_numpy()[mask_early],
            pred_corrupted[col].to_numpy()[mask_early],
            atol=1e-12,
            rtol=0.0,
        )

    # Monotonicidade hidrológica exata (ADR-0001) no modo frozen predict_quantiles
    shocked = eval_df.with_columns(
        (pl.col("rain_roll4_lag0") + 50.0).alias("rain_roll4_lag0"),
        (pl.col("api_7d_lag0") + 30.0).alias("api_7d_lag0"),
    )
    p_low = model.predict_quantiles(eval_df)["pred_p50"].to_numpy()
    p_high = model.predict_quantiles(shocked)["pred_p50"].to_numpy()
    assert int(np.sum(p_high < p_low - 1e-6)) == 0


def test_h10_little_and_headroom_causal_invariance_and_holdout_guard() -> None:
    """C-09 (H10): LOS congelado em <= train_end_year, denominador intacto e bloqueio 2026."""
    panel = pl.DataFrame(
        {
            "nome_regiao_saude": ["R1"] * 4 + ["R2"] * 4,
            "ano_epi": [2021, 2022, 2023, 2024, 2021, 2022, 2023, 2024],
            "semana_epi": [1, 1, 1, 1, 1, 1, 1, 1],
            "uti_adulto_diarias": [70.0, 84.0, 105.0, 140.0, 35.0, 42.0, 49.0, 56.0],
            "uti_adulto_internacoes": [10.0, 12.0, 15.0, 20.0, 5.0, 6.0, 7.0, 8.0],
            "cnes_uti_sus_leitos": [10.0, 10.0, 10.0, 10.0, 8.0, 8.0, 8.0, 8.0],
            "cnes_uti_exist_leitos": [16.0, 16.0, 16.0, 16.0, 10.0, 10.0, 10.0, 10.0],
        }
    )
    out_a, cols_a = attach_queue_and_headroom_features(
        panel, target="uti_adulto", train_end_year=2022
    )
    assert cols_a == (*LITTLE_FEATURE_COLS, *HEADROOM_FEATURE_COLS)

    # Perturba fortemente anos futuros (> 2022)
    panel_future_mut = panel.with_columns(
        pl.when(pl.col("ano_epi") > 2022)
        .then(pl.col("uti_adulto_diarias") * 50.0)
        .otherwise(pl.col("uti_adulto_diarias"))
        .alias("uti_adulto_diarias")
    )
    out_b, _ = attach_queue_and_headroom_features(
        panel_future_mut, target="uti_adulto", train_end_year=2022
    )

    # Linhas <= 2022 precisam ser bit-a-bit idênticas
    mask_past = (panel["ano_epi"] <= 2022).to_numpy()
    for c in cols_a:
        np.testing.assert_allclose(
            out_a[c].to_numpy()[mask_past],
            out_b[c].to_numpy()[mask_past],
            atol=1e-12,
            rtol=0.0,
        )

    # Denominador canônico cnes_uti_sus_leitos não é alterado (ADR-0009)
    np.testing.assert_array_equal(
        out_a["cnes_uti_sus_leitos"].to_numpy(), panel["cnes_uti_sus_leitos"].to_numpy()
    )

    # Bloqueio rígido do holdout 2026
    panel_2026 = panel.with_columns(pl.lit(2026).alias("ano_epi"))
    with pytest.raises(DataContractError):
        attach_queue_and_headroom_features(panel_2026, target="uti_adulto", train_end_year=2022)


def test_h11_util_mondrian_regimes_non_crossing_and_monotonicity() -> None:
    """C-09 (H11): regimes ex-ante de utilização, não-cruzamento e 0 violações monotônicas."""
    train_df, cal_df, eval_df, feat_cols = _make_synthetic_splits(seed=42)
    regimes = classify_origin_utilization_regime(eval_df)
    assert set(regimes).issubset({"low", "nominal", "overflow"})
    assert "overflow" in regimes and "low" in regimes

    model = UtilMondrianAgACICalibrator(horizon_weeks=2, random_state=42)
    model.fit(train_df, feat_cols)
    model.fit_calibration(cal_df=cal_df)

    scales = model.regime_scales
    assert set(scales) == {"low", "nominal", "overflow"}
    assert all(0.5 <= v <= 2.5 for v in scales.values())

    preds = model.predict_quantiles_online(eval_df)
    _assert_valid_quantiles(preds)

    # Monotonicidade hidrológica exata (ADR-0001)
    shocked = eval_df.with_columns(
        (pl.col("rain_roll4_lag0") + 45.0).alias("rain_roll4_lag0"),
        (pl.col("api_7d_lag0") + 25.0).alias("api_7d_lag0"),
    )
    p_low = model.predict_quantiles(eval_df)["pred_p50"].to_numpy()
    p_high = model.predict_quantiles(shocked)["pred_p50"].to_numpy()
    assert int(np.sum(p_high < p_low - 1e-6)) == 0


def test_h12_catchment_consolidation_mass_conservation_and_holdout_guard() -> None:
    """C-09 (H12): consolidação ex-ante via W_ref conserva massa exata e bloqueia 2026."""
    ibge_df = pl.DataFrame(
        {
            "id_municipio": ["4300011", "4300022", "4300033"],
            "nome_regiao_saude": ["R_MICRO", "R_HUB", "R_IND"],
        }
    )
    # Em <= 2022, R_MICRO envia 80% do fluxo externo para R_HUB; R_IND é independente
    wref_df = pl.DataFrame(
        {
            "ano_epi": [2021, 2022, 2022, 2024],
            "id_municipio_residencia_6d": ["430001", "430001", "430001", "430001"],
            "id_municipio_estabelecimento_6d": ["430002", "430002", "430003", "430003"],
            "diarias_uti_total": [80.0, 80.0, 20.0, 5000.0],
        }
    )
    panel_df = pl.DataFrame(
        {
            "nome_regiao_saude": ["R_MICRO", "R_HUB", "R_IND"] * 2,
            "ano_epi": [2022, 2022, 2022, 2024, 2024, 2024],
            "semana_epi": [1, 1, 1, 1, 1, 1],
            "uti_adulto_diarias": [14.0, 210.0, 140.0, 21.0, 280.0, 150.0],
            "uti_adulto_internacoes": [2.0, 30.0, 20.0, 3.0, 40.0, 21.0],
            "cnes_uti_sus_leitos": [0.0, 40.0, 25.0, 0.0, 40.0, 25.0],
            "rain_roll4_lag0": [10.0, 20.0, 15.0, 30.0, 40.0, 25.0],
            "bacia_id": ["B1", "B1", "B2", "B1", "B1", "B2"],
            "enso_regime": ["neutro"] * 6,
        }
    )

    cons = CatchmentGraphConsolidator(
        CatchmentConsolidationCriteria(
            max_zero_cap_rate=0.05,
            min_volume_beds=5.0,
            min_referral_dominance=0.55,
        )
    )
    cons.fit(panel_df, w_ref_df=wref_df, ibge_df=ibge_df, train_end_year=2022, target="uti_adulto")
    # R_MICRO -> R_HUB (apesar do fluxo 5000 em 2024 apontar para R_IND, que é futuro!)
    assert cons.merge_map == {"R_MICRO": "R_HUB"}

    consolidated, max_abs_diff = cons.transform(panel_df)
    assert max_abs_diff == pytest.approx(0.0, abs=1e-12)
    assert consolidated["nome_regiao_saude"].n_unique() == 2

    # Bloqueio do holdout 2026
    panel_2026 = panel_df.with_columns(pl.lit(2026).alias("ano_epi"))
    with pytest.raises(DataContractError):
        cons.transform(panel_2026)
    with pytest.raises(DataContractError):
        cons.fit(
            panel_df, w_ref_df=wref_df, ibge_df=ibge_df, train_end_year=2026, target="uti_adulto"
        )


def test_h13_convex_blend_weight_and_monotonicity() -> None:
    """C-09 (H13): peso w in [0, 1] ajustado em cal_df e 0 violações ADR-0001."""
    train_df, cal_df, eval_df, feat_cols = _make_synthetic_splits(seed=42)
    model = ConvexMonotonicBlendForecaster(
        horizon_weeks=2, max_iter=40, max_depth=4, random_state=42
    )
    model.fit(train_df, feat_cols)
    model.fit_calibration(cal_df=cal_df)

    assert 0.0 <= model.weight_gbdt <= 1.0
    preds = model.predict_quantiles_online(eval_df)
    _assert_valid_quantiles(preds)

    # Monotonicidade hidrológica garantida por convexidade (0 violações)
    shocked = eval_df.with_columns(
        (pl.col("rain_roll4_lag0") + 60.0).alias("rain_roll4_lag0"),
        (pl.col("api_7d_lag0") + 40.0).alias("api_7d_lag0"),
    )
    p_low = model.predict_quantiles(eval_df)["pred_p50"].to_numpy()
    p_high = model.predict_quantiles(shocked)["pred_p50"].to_numpy()
    assert int(np.sum(p_high < p_low - 1e-6)) == 0


def test_wave4_registry_entries_are_opt_in_and_preserve_champion() -> None:
    """Candidatos da Onda 4 são opt-in e não alteram o campeão default `gbdt_agaci`."""
    assert champion_spec().name == "gbdt_agaci"
    for name in ("gbdt_drift_agaci", "gbdt_util_mondrian", "convex_gbdt_ridge_agaci"):
        spec = get_candidate(name)
        assert spec.online is True
        assert spec.fit_mode == "cal_only"
        assert spec.is_champion is False
        inst = spec.factory(seed=42)
        assert inst.model_name == name
