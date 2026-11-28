"""Testes do runner reprodutível de higienização (F33)."""

from __future__ import annotations

import polars as pl
import pytest

from previsao_leitos.audit.hygiene_runner import (
    HOLDOUT_YEAR,
    champion_feature_columns,
    run_panel_hygiene,
)


def _panel(n_weeks: int = 60, n_regions: int = 3) -> pl.DataFrame:
    rows: list[dict[str, object]] = []
    for r in range(n_regions):
        for w in range(n_weeks):
            rows.append(
                {
                    "nome_regiao_saude": f"R{r}",
                    "ano_epi": 2023 + w // 52,
                    "semana_epi": (w % 52) + 1,
                    "uti_adulto_diarias": 60.0 + r + (w % 5),
                    "cnes_uti_sus_leitos": 15.0 + r,
                    "chuva_sem_mm": 20.0 + w + r,
                    "chuva_montante_multihop": 25.0 + 1.5 * w + r,
                    "api_max_sem": 30.0 + 0.7 * w + r,
                    "remanso_lagunar_idx": 0.1 * (w % 7) + r,
                    "exposicao_aterro_ativa": 0.2 * (w % 4) + r,
                    "prob_enchente_f03_oof": 0.01 * (w % 10),
                    "severidade_hidro_f03_oof": 0.5 * (w % 6),
                    "el_nino_intensity": 0.3 * (w % 5),
                    "frac_urbano": 0.4 + 0.1 * r,
                    "frac_floresta": 0.2 + 0.05 * r,
                    "indice_aterro_varzea": 0.3 * r,
                }
            )
    return pl.DataFrame(rows)


def test_champion_features_has_no_alias_duplicates() -> None:
    feats = champion_feature_columns()
    assert "chuva_montante_multihop" in feats
    assert not any(f.endswith("_pond") for f in feats)
    assert len(feats) == len(set(feats))


def test_run_panel_hygiene_uses_declared_features_and_respects_scope() -> None:
    panel = _panel()
    result = run_panel_hygiene(panel, max_year=2024)

    assert result["schema"] == "hygiene.run.v1"
    assert result["scope"]["max_ano_epi"] == 2024
    assert result["scope"]["holdout_year"] == HOLDOUT_YEAR
    assert result["feature_columns"]["used_in_g1"]
    assert not any(f.endswith("_pond") for f in result["feature_columns"]["used_in_g1"])
    assert [g["gate_id"] for g in result["scorecard"]["gates"]] == ["G1", "G3", "G4"]
    assert "G2" in result["not_computed_standalone"]


def test_run_panel_hygiene_rejects_holdout_year() -> None:
    with pytest.raises(ValueError, match="holdout"):
        run_panel_hygiene(_panel(), max_year=HOLDOUT_YEAR)


def test_run_panel_hygiene_rejects_empty_scope() -> None:
    with pytest.raises(ValueError, match="Nenhuma linha"):
        run_panel_hygiene(_panel(), max_year=1990)
