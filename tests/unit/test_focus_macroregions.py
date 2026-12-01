"""Testes unitários e Prove-It (C-09) para Foco Sul, Norte e Metropolitana (Feature F55)."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from previsao_leitos.audit.focus_macroregions import (
    FOCUS_MACROREGIONS,
    NORTH_CONSOLIDATION_TARGET,
    SurgicalHygieneCriteria,
    calibrate_focus_intervals_conformal,
    classify_surgical_hygiene,
    consolidate_north_microregions,
)
from previsao_leitos.domain import DataContractError


def _synthetic_focus_panel() -> pl.DataFrame:
    rows: list[dict[str, object]] = []
    specs = [
        ("Região 07 - Vale dos Sinos", 7, 196.0, 20.0),  # G3 alto (>130%), mas limpa no cirúrgico!
        ("Região 09 - Carbonífera/Costa Doce", 9, 14.0, 0.0),  # zcap=100%, degenerada
        ("Região 17 - Planalto", 17, 350.0, 50.0),
        ("Região 18 - Araucárias", 18, 0.0, 0.0),
        ("Região 19 - Botucaraí", 19, 7.0, 0.0),
        ("Região 20 - Rota da Produção", 20, 7.0, 0.0),
        ("Região 21 - Sul", 21, 490.0, 70.0),
    ]
    for ano in (2021, 2022, 2023):
        for sem in (1, 2):
            for ent, rid, occ, cap in specs:
                rows.append(
                    {
                        "id_regiao_saude": rid,
                        "nome_regiao_saude": ent,
                        "ano_epi": ano,
                        "semana_epi": sem,
                        "uti_adulto_diarias": occ,
                        "cnes_uti_sus_leitos": cap,
                        "chuva_sem_mm": 10.0,
                    }
                )
    return pl.DataFrame(rows)


def test_c09_surgical_hygiene_preserves_r07_and_blocks_2026() -> None:
    """Prove-It C-09: invariância a futuro, preservação de R07 e bloqueio rígido de 2026."""
    assert FOCUS_MACROREGIONS == ("Sul", "Norte", "Metropolitana")
    panel = _synthetic_focus_panel()
    base = classify_surgical_hygiene(panel, train_end_year=2022, target="uti_adulto")

    perturbed = panel.with_columns(
        pl.when(pl.col("ano_epi") == 2023)
        .then(0.0)
        .otherwise(pl.col("cnes_uti_sus_leitos"))
        .alias("cnes_uti_sus_leitos")
    )
    assert base.equals(
        classify_surgical_hygiene(perturbed, train_end_year=2022, target="uti_adulto")
    )

    by_ent = {str(r["entity"]): r for r in base.to_dicts()}
    # R07 Vale dos Sinos tem occ/cap > 1.30 mas zcap=0% e vol=28 -> PRESERVADA!
    assert by_ent["Região 07 - Vale dos Sinos"]["keep_surgical"] is True
    assert by_ent["Região 07 - Vale dos Sinos"]["sub_stratum"] == "Metro: Entorno Limpo"
    assert by_ent["Região 09 - Carbonífera/Costa Doce"]["keep_surgical"] is False
    assert by_ent["Região 21 - Sul"]["keep_surgical"] is True

    with pytest.raises(DataContractError, match="2026"):
        classify_surgical_hygiene(
            panel,
            train_end_year=2026,
            target="uti_adulto",
            criteria=SurgicalHygieneCriteria(holdout_year=2026),
        )


def test_north_consolidation_conserves_total_bed_mass_exactly() -> None:
    """Agregar R18+R19+R20 em R17 conserva 100% da soma estadual de diárias e leitos."""
    panel = _synthetic_focus_panel()
    before_sum = float(panel["uti_adulto_diarias"].sum())
    merged = consolidate_north_microregions(panel)
    after_sum = float(merged["uti_adulto_diarias"].sum())

    assert after_sum == pytest.approx(before_sum)
    ents = set(merged["nome_regiao_saude"].unique().to_list())
    assert NORTH_CONSOLIDATION_TARGET in ents
    assert "Região 18 - Araucárias" not in ents
    assert "Região 19 - Botucaraí" not in ents
    assert "Região 20 - Rota da Produção" not in ents


def test_causal_conformal_calibration_lifts_coverage_without_crossing() -> None:
    """Calibração conformal por Macrorregião eleva cobertura mantendo P10 <= P50 <= P90 <= P95."""
    rng = np.random.default_rng(42)
    n = 40
    y = 100.0 + rng.normal(0.0, 15.0, size=n)
    p50 = np.full(n, 100.0)
    # Intervalos iniciais propositalmente estreitos (~50% de cobertura)
    preds = pl.DataFrame(
        {"pred_p10": p50 - 5.0, "pred_p50": p50, "pred_p90": p50 + 5.0, "pred_p95": p50 + 7.0}
    )
    eval_df = pl.DataFrame(
        {
            "nome_regiao_saude": ["Região 10 - Capital e Vale do Gravataí"] * n,
            "target_y": y,
        }
    )
    cal_preds, scales = calibrate_focus_intervals_conformal(
        eval_df, preds, eval_df, preds, target_coverage=0.80
    )
    assert scales["Metropolitana"] > 1.0
    p10 = cal_preds["pred_p10"].to_numpy()
    p50_c = cal_preds["pred_p50"].to_numpy()
    p90 = cal_preds["pred_p90"].to_numpy()
    p95 = cal_preds["pred_p95"].to_numpy()
    assert np.all((p10 >= 0.0) & (p10 <= p50_c) & (p50_c <= p90) & (p90 <= p95))
    cov_after = float(np.mean((y >= p10) & (y <= p90)))
    assert cov_after >= 0.80
