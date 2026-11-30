"""Testes do runner reprodutível de higienização (F33)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import polars as pl
import pytest

from previsao_leitos.audit.hygiene_runner import (
    HOLDOUT_YEAR,
    champion_feature_columns,
    run_panel_hygiene,
)
from previsao_leitos.demand.modeling import TARGET_SPECS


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
                    "diarias_uti_total_ativas": 70.0 + r + (w % 5),
                    "clinico_pacientes_dia": 40.0 + r + (w % 5),
                    "respiratorio_pacientes_dia": 20.0 + r + (w % 5),
                    "cnes_uti_sus_leitos": 15.0 + r,
                    "cnes_total_sus_leitos": 50.0 + r,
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


def test_run_panel_hygiene_evaluates_all_four_targets_and_rejects_short_panel() -> None:
    panel = _panel()
    result = run_panel_hygiene(panel, max_year=2024, targets="all")
    assert result["scope"]["targets"] == list(TARGET_SPECS.keys())
    assert set(result["by_target"].keys()) == set(TARGET_SPECS.keys())
    for key in TARGET_SPECS:
        gates = [g["gate_id"] for g in result["by_target"][key]["scorecard"]["gates"]]
        assert gates == ["G1", "G3", "G4"]
    assert result["overall_status_all_targets"] in {"PASS", "WARN", "FAIL"}

    with pytest.raises(ValueError, match="insuficiente"):
        run_panel_hygiene(panel, max_year=2025, targets="all")


def _load_run_hygiene_module() -> ModuleType:
    path = Path(__file__).resolve().parents[2] / "scripts" / "run_hygiene_rs.py"
    spec = importlib.util.spec_from_file_location("run_hygiene_rs_script", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_run_hygiene_rs_cli_auto_resolves_and_blocks_2024_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_run_hygiene_module()
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / "processed").mkdir(parents=True)
    (tmp_path / "reports" / "hygiene").mkdir(parents=True)

    panel_24 = _panel(n_weeks=60)
    panel_25 = _panel(n_weeks=110)  # 2023..2025
    panel_24.write_parquet(tmp_path / "data" / "processed" / "rs_modeling_panel_v3.parquet")
    panel_25.write_parquet(tmp_path / "data" / "processed" / "rs_modeling_panel_v3_2025.parquet")

    assert mod.main(["--max-year", "2024"]) == 0
    out_24 = tmp_path / "reports" / "hygiene" / "rs_v3_2024.json"
    assert out_24.exists()
    data_24_before = out_24.read_text(encoding="utf-8")

    # --max-year 2025 auto-resolve para rs_v3_2025.json e NÃO toca em rs_v3_2024.json
    assert mod.main(["--max-year", "2025"]) == 0
    out_25 = tmp_path / "reports" / "hygiene" / "rs_v3_2025.json"
    assert out_25.exists()
    assert json.loads(out_25.read_text(encoding="utf-8"))["scope"]["max_ano_epi"] == 2025
    assert out_24.read_text(encoding="utf-8") == data_24_before

    # Tentativa explícita de sobrescrever rs_v3_2024.json com --max-year 2025 deve falhar (código 2)
    assert mod.main(["--max-year", "2025", "--output", str(out_24)]) == 2
    assert out_24.read_text(encoding="utf-8") == data_24_before
