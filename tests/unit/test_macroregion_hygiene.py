"""Testes unitários e Prove-It (C-09) para Higienização por Macrorregião (Feature F54)."""

from __future__ import annotations

import polars as pl
import pytest

from previsao_leitos.audit.macroregion_hygiene import (
    RS_MACROREGION_MAP,
    HygieneCriteria,
    classify_hygiene_flags,
    compute_leave_region_out_influence,
    resolve_macroregion,
    summarize_macroregion_before_after,
)
from previsao_leitos.domain import DataContractError


def _synthetic_panel() -> pl.DataFrame:
    rows: list[dict[str, object]] = []
    # 4 regiões em 2 macrorregiões:
    # R07 (Metropolitana): limpa (20 leitos/dia, zcap=0, sem HU)
    # R09 (Metropolitana): Filtro A (zcap>0 e baixo volume)
    # R10 (Metropolitana): Filtro B (HU + 250 leitos/dia)
    # R01 (Centro-Oeste): Filtro C (salto CNES > 2x entre 2020 e 2021)
    for ano in (2020, 2021, 2022, 2023):
        for sem in range(1, 5):
            rows.append(
                {
                    "nome_regiao_saude": "Região 07 - Vale dos Sinos",
                    "ano_epi": ano,
                    "semana_epi": sem,
                    "uti_adulto_diarias": 140.0,
                    "cnes_uti_sus_leitos": 25.0,
                    "hu_uti_adulto_diarias": 0.0,
                }
            )
            rows.append(
                {
                    "nome_regiao_saude": "Região 09 - Carbonífera/Costa Doce",
                    "ano_epi": ano,
                    "semana_epi": sem,
                    "uti_adulto_diarias": 14.0,
                    "cnes_uti_sus_leitos": 0.0 if sem == 1 else 5.0,
                    "hu_uti_adulto_diarias": 0.0,
                }
            )
            rows.append(
                {
                    "nome_regiao_saude": "Região 10 - Capital e Vale do Gravataí",
                    "ano_epi": ano,
                    "semana_epi": sem,
                    "uti_adulto_diarias": 1750.0,
                    "cnes_uti_sus_leitos": 280.0,
                    "hu_uti_adulto_diarias": 500.0,
                }
            )
            rows.append(
                {
                    "nome_regiao_saude": "Região 01 - Verdes Campos",
                    "ano_epi": ano,
                    "semana_epi": sem,
                    "uti_adulto_diarias": 84.0,
                    "cnes_uti_sus_leitos": 10.0 if ano == 2020 else 30.0,
                    "hu_uti_adulto_diarias": 0.0,
                }
            )
    return pl.DataFrame(rows)


def test_macroregion_map_covers_all_30_rs_regions_in_7_macroregions() -> None:
    """Todas as 30 regiões oficiais RS (01..30) mapeiam para exatamente 7 Macrorregiões."""
    assert len(RS_MACROREGION_MAP) == 30
    assert len(set(RS_MACROREGION_MAP.values())) == 7
    assert resolve_macroregion("Região 10 - Capital e Vale do Gravataí") == "Metropolitana"
    assert resolve_macroregion("Região 21 - Sul") == "Sul"
    with pytest.raises(DataContractError):
        resolve_macroregion("Região 99 - Inválida")


def test_c09_hygiene_flags_ex_ante_invariance_and_holdout_2026_guard() -> None:
    """Prove-It C-09: perturbar futuro (> train_end_year) não muda flags; 2026 bloqueado."""
    panel = _synthetic_panel()
    base = classify_hygiene_flags(panel, train_end_year=2022, target="uti_adulto")

    # Perturba drasticamente 2023 (futuro em relação a train_end_year=2022)
    perturbed = panel.with_columns(
        pl.when(pl.col("ano_epi") == 2023)
        .then(0.0)
        .otherwise(pl.col("cnes_uti_sus_leitos"))
        .alias("cnes_uti_sus_leitos")
    )
    after = classify_hygiene_flags(perturbed, train_end_year=2022, target="uti_adulto")
    assert base.equals(after)

    # Verifica flags esperadas A, B e C
    by_ent = {str(r["entity"]): r for r in base.to_dicts()}
    assert by_ent["Região 07 - Vale dos Sinos"]["keep_clean_abc"] is True
    assert by_ent["Região 09 - Carbonífera/Costa Doce"]["flag_a_cnes_fragile"] is True
    assert by_ent["Região 10 - Capital e Vale do Gravataí"]["flag_b_saturated_hub"] is True
    assert by_ent["Região 01 - Verdes Campos"]["flag_c_structural_break"] is True

    # Guarda rígida contra holdout 2026
    with pytest.raises(DataContractError, match="2026"):
        classify_hygiene_flags(panel, train_end_year=2026, target="uti_adulto")

    panel_2026 = pl.concat(
        [panel, panel.head(1).with_columns(pl.lit(2026, dtype=pl.Int64).alias("ano_epi"))]
    )
    with pytest.raises(DataContractError, match="2026"):
        classify_hygiene_flags(
            panel_2026,
            train_end_year=2022,
            target="uti_adulto",
            criteria=HygieneCriteria(holdout_year=2026),
        )


def test_leave_region_out_and_before_after_math() -> None:
    """Verifica aritmética exata do Leave-Region-Out e da tabela Antes vs. Depois."""
    per_reg = pl.DataFrame(
        {
            "target": ["uti_adulto", "uti_adulto", "uti_adulto"],
            "model": ["gbdt_agaci", "gbdt_agaci", "gbdt_agaci"],
            "eval_year": [2024, 2024, 2024],
            "entity": [
                "Região 07 - Vale dos Sinos",
                "Região 10 - Capital e Vale do Gravataí",
                "Região 21 - Sul",
            ],
            "tier": ["Tier 2", "Tier 1", "Tier 1"],
            "mae_model": [8.0, 20.0, 11.0],
            "mae_pers": [10.0, 20.0, 10.0],
            "mase": [0.80, 1.00, 1.10],
            "delta_r2": [0.25, 0.01, -0.05],
            "coverage_p10_p90": [0.85, 0.78, 0.80],
        }
    )
    lro = compute_leave_region_out_influence(per_reg, target="uti_adulto")
    row_poa = lro.filter(pl.col("entity") == "Região 10 - Capital e Vale do Gravataí").to_dicts()[0]
    # Metropolitana com POA: (8+20)/(10+20)=28/30=0.9333; sem POA: 8/10=0.80 -> queda de -14.2857%
    assert row_poa["macro_mase_with"] == pytest.approx(28.0 / 30.0)
    assert row_poa["macro_mase_without"] == pytest.approx(0.80)
    expected_delta = ((0.80 - 28.0 / 30.0) / (28.0 / 30.0)) * 100.0
    assert row_poa["macro_mase_delta_pct"] == pytest.approx(expected_delta)

    flags = classify_hygiene_flags(_synthetic_panel(), train_end_year=2022, target="uti_adulto")
    ba = summarize_macroregion_before_after(
        per_reg, flags, target="uti_adulto", scenario="clean_abc"
    )
    metro = ba.filter(pl.col("macroregion") == "Metropolitana").to_dicts()[0]
    assert metro["n_regions_before"] == 2
    assert metro["n_regions_after"] == 1
    assert metro["mase_pool_after"] == pytest.approx(0.80)
