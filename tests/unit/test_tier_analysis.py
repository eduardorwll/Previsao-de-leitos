"""Testes unitários e Prove-It (C-09) para F53 (Auditoria Estratificada por Tiers)."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from previsao_leitos.audit.tier_analysis import (
    analyze_regional_error_drivers,
    build_attrition_table,
    classify_regions_ex_ante,
    compute_external_inflow_share,
    evaluate_pooling_ablation_decision,
    evaluate_predictions_by_tier,
    suppress_small_cell_lgpd,
)
from previsao_leitos.domain import DataContractError


def _synthetic_panel() -> pl.DataFrame:
    rows: list[dict[str, object]] = []
    # 4 regioes: Tier 0 (sem UTI), Tier 1 (polo HU), Tier 2 (interior estavel), Tier 3 (CNES=0)
    configs = [
        ("Reg_T0_SemUTI", 0.0, 0.0, 0.0),
        ("Reg_T1_Polo", 350.0, 60.0, 120.0),
        ("Reg_T2_Interior", 140.0, 30.0, 0.0),
        ("Reg_T3_Fragil", 70.0, 0.0, 0.0),
    ]
    for yr in (2021, 2022, 2023, 2024):
        for wk in range(1, 21):
            for ent, uti_d, cap, hu in configs:
                rows.append(
                    {
                        "nome_regiao_saude": ent,
                        "ano_epi": yr,
                        "semana_epi": wk,
                        "uti_adulto_diarias": uti_d + (2.0 * (wk % 5) if uti_d > 0 else 0.0),
                        "cnes_uti_sus_leitos": cap,
                        "hu_uti_adulto_diarias": hu,
                    }
                )
    return pl.DataFrame(rows)


def test_c09_tier_classification_is_strictly_ex_ante_and_blocks_2026() -> None:
    """Prove-It (C-09): perturbar anos > train_end_year não pode alterar Tiers."""
    panel = _synthetic_panel()
    t_base = classify_regions_ex_ante(panel, train_end_year=2022, target="uti_adulto")
    tier_map = dict(zip(t_base["entity"].to_list(), t_base["tier"].to_list(), strict=False))
    assert tier_map == {
        "Reg_T0_SemUTI": "Tier 0",
        "Reg_T1_Polo": "Tier 1",
        "Reg_T2_Interior": "Tier 2",
        "Reg_T3_Fragil": "Tier 3",
    }

    # Perturbacao extrema em 2023-2024 (futuro relativo a train_end_year=2022)
    panel_pert = panel.with_columns(
        pl.when(pl.col("ano_epi") >= 2023)
        .then(pl.lit(99999.0))
        .otherwise(pl.col("uti_adulto_diarias"))
        .alias("uti_adulto_diarias"),
        pl.when(pl.col("ano_epi") >= 2023)
        .then(pl.lit(0.0))
        .otherwise(pl.col("cnes_uti_sus_leitos"))
        .alias("cnes_uti_sus_leitos"),
    )
    t_pert = classify_regions_ex_ante(panel_pert, train_end_year=2022, target="uti_adulto")
    assert t_base.equals(t_pert)

    # Tabela de atrito RECORD deve listar exatamente Tier 0 e Tier 3
    attr = build_attrition_table(t_base)
    assert set(attr["entity"].to_list()) == {"Reg_T0_SemUTI", "Reg_T3_Fragil"}

    # Guarda programatica contra holdout 2026
    with pytest.raises(DataContractError, match="holdout"):
        classify_regions_ex_ante(panel, train_end_year=2026, target="uti_adulto")
    panel_2026 = panel.with_columns(pl.lit(2026, dtype=pl.Int32).alias("ano_epi"))
    with pytest.raises(DataContractError, match="holdout"):
        classify_regions_ex_ante(panel_2026, train_end_year=2024, target="uti_adulto")


def test_external_inflow_share_and_lgpd_suppression() -> None:
    ibge = pl.DataFrame(
        {
            "id_municipio": ["430010", "430020"],
            "id_regiao_saude": ["43001", "43002"],
            "nome_regiao_saude": ["Reg_A", "Reg_B"],
        }
    )
    w_ref = pl.DataFrame(
        {
            "id_municipio_residencia_6d": ["430010"],
            "id_municipio_estabelecimento_6d": ["430020"],
            "diarias_uti_total": [250.0],
        }
    )
    panel_tr = pl.DataFrame(
        {
            "nome_regiao_saude": ["Reg_A", "Reg_B"],
            "uti_adulto_diarias": [500.0, 1000.0],
        }
    )
    res = compute_external_inflow_share(w_ref, ibge, panel_tr)
    m = dict(zip(res["entity"].to_list(), res["external_inflow_share"].to_list(), strict=False))
    assert m["Reg_A"] == pytest.approx(0.0)
    assert m["Reg_B"] == pytest.approx(0.25)

    assert suppress_small_cell_lgpd(0) == "0"
    assert suppress_small_cell_lgpd(3) == "<5 (sup.)"
    assert suppress_small_cell_lgpd(5) == "5"


def test_evaluate_predictions_by_tier_drivers_and_ablation_gate() -> None:
    panel = _synthetic_panel()
    tiers = classify_regions_ex_ante(panel, train_end_year=2022, target="uti_adulto")

    rng = np.random.default_rng(7)
    pred_rows: list[dict[str, object]] = []
    for ent, base in (("Reg_T1_Polo", 350.0), ("Reg_T2_Interior", 140.0), ("Reg_T3_Fragil", 70.0)):
        series = base + np.cumsum(rng.normal(0, 5.0, size=20))
        for wk in range(3, 21):
            obs = float(series[wk - 1])
            y0 = float(series[wk - 3])
            for model, pred in (("persistencia", y0), ("gbdt_agaci", 0.5 * obs + 0.5 * y0)):
                pred_rows.append(
                    {
                        "target": "uti_adulto",
                        "model": model,
                        "eval_year": 2024,
                        "target_week": wk,
                        "entity": ent,
                        "observed": obs,
                        "pred_p50": pred,
                        "pred_p10": pred - 25.0,
                        "pred_p90": pred + 25.0,
                    }
                )
    preds_df = pl.DataFrame(pred_rows)
    per_reg, tier_sum = evaluate_predictions_by_tier(
        preds_df, tiers, target="uti_adulto", models=("gbdt_agaci", "persistencia")
    )
    assert per_reg.height == 6
    assert set(tier_sum["tier"].to_list()) == {"Tier 1", "Tier 2", "Tier 3"}

    drivers = analyze_regional_error_drivers(per_reg, model="gbdt_agaci")
    assert "spearman_mase" in drivers.columns

    # Gate pre-registrado: rejeita quando ganho e insuficiente; aceita quando cumpre os 4 criterios
    g_folds = pl.DataFrame(
        {
            "mase_pooled": [0.95],
            "delta_r2": [0.08],
            "coverage_p10_p90": [0.81],
            "monotonic_violations": [0],
        }
    )
    r_bad = pl.DataFrame(
        {
            "mase_pooled": [0.945],
            "delta_r2": [0.085],
            "coverage_p10_p90": [0.81],
            "monotonic_violations": [0],
        }
    )
    r_good = pl.DataFrame(
        {
            "mase_pooled": [0.92],
            "delta_r2": [0.12],
            "coverage_p10_p90": [0.82],
            "monotonic_violations": [0],
        }
    )
    assert evaluate_pooling_ablation_decision(g_folds, r_bad)["decision"] == "KEEP_GLOBAL_POOLING"
    assert (
        evaluate_pooling_ablation_decision(g_folds, r_good)["decision"]
        == "ACCEPT_RESTRICTED_TRAINING"
    )
