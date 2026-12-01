"""Testes unitários do gerador editorial de relatório técnico (Doc1)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import polars as pl
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_relatorio_tecnico as brt  # noqa: E402


def _valid_html_sample() -> str:
    return (
        "<!doctype html><html><body>"
        "<p>Not for patient care or live clinical use.</p>"
        f"<p>{brt.LGPD_BANNER_TEXT}</p>"
        "<code>codigo_limpo</code>"
        "</body></html>"
    )


def test_validate_generated_html_accepts_clean_html() -> None:
    brt.validate_generated_html(_valid_html_sample())


@pytest.mark.parametrize(
    "bad_snippet",
    [
        "texto com `backtick` cru",
        "texto com **negrito markdown**",
        "| Col | Val |\n| --- | --- |",
        "fórmula $n < 5$ em LaTeX",
        "Ano lacrado (2025+) nunca lido",
        "O holdout de 2025 nunca é lido.",
        "ajustam P10/P50/P90/P95 por <i>pinball loss</i>",
        "<td>Solicitada</td>",
    ],
)
def test_validate_generated_html_rejects_markdown_and_stale_claims(bad_snippet: str) -> None:
    html_text = _valid_html_sample().replace("</body>", f"<p>{bad_snippet}</p></body>")
    with pytest.raises(ValueError, match="HTML inválido"):
        brt.validate_generated_html(html_text)


def test_validate_generated_html_requires_clinical_and_lgpd_banners() -> None:
    with pytest.raises(ValueError, match="cláusula obrigatória ausente"):
        brt.validate_generated_html("<html><body><p>sem aviso</p></body></html>")

    only_clinical = "<html><body><p>Not for patient care or live clinical use</p></body></html>"
    with pytest.raises(ValueError, match="cláusula obrigatória ausente"):
        brt.validate_generated_html(only_clinical)


def test_load_verification_metrics_parses_audit_logs_dynamically(tmp_path: Path) -> None:
    audit_dir = tmp_path / "audit"
    audit_dir.mkdir()
    (audit_dir / "ruff.log").write_text("All checks passed!\n", encoding="utf-8")
    (audit_dir / "mypy.log").write_text(
        "Success: no issues found in 79 source files\n", encoding="utf-8"
    )
    (audit_dir / "pytest.log").write_text(
        "Total coverage: 86.42%\n279 passed, 1 deselected, 4 warnings in 95.1s\n",
        encoding="utf-8",
    )
    (audit_dir / "constraints.log").write_text(
        "[OK] Floor de CONSTRAINTS.md aprovado em 133 arquivo(s) Python.\n",
        encoding="utf-8",
    )
    (audit_dir / "pip_audit.log").write_text("No known vulnerabilities found\n", encoding="utf-8")

    got = brt.load_verification_metrics(audit_dir)
    assert got["ruff_status"] == "0 erros"
    assert got["mypy_status"] == "0 erros"
    assert got["mypy_files"] == "79"
    assert got["pytest_passed"] == "279"
    assert got["pytest_deselected"] == "1"
    assert got["coverage_pct"] == "86.42"
    assert got["constraints_status"] == "conforme"
    assert got["constraints_files"] == "133"
    assert got["pip_audit_status"] == "0 CVEs conhecidos"


def test_compute_capacity_contradictions_truncates_2025_and_blocks_2026() -> None:
    df = pl.DataFrame(
        {
            "ano_epi": [2020, 2021, 2024, 2025, 2025],
            "semana_epi": [10, 10, 20, 40, 48],
            "uti_adulto_diarias": [140.0, 140.0, 70.0, 70.0, 700.0],
            "cnes_uti_sus_leitos": [10.0, 10.0, 10.0, 10.0, 10.0],
            "cnes_uti_exist_leitos": [10.0, 20.0, 10.0, 10.0, 10.0],
        }
    )
    rows = {r["year"]: r for r in brt.compute_capacity_contradictions(df)}
    # 2020: 140/7 = 20 > 13 -> sus=1, exist=1
    assert rows[2020]["sus_over"] == 1
    assert rows[2020]["exist_over"] == 1
    # 2021: exist=20 -> 130%*20 = 26 > 20 -> sus=1, exist=0
    assert rows[2021]["sus_over"] == 1
    assert rows[2021]["exist_over"] == 0
    # 2025: semana 48 (>44) é truncada, logo apenas semana 40 (70/7=10 <= 13) é contada
    assert rows[2025]["label"] == "2025* (≤44)"
    assert rows[2025]["sus_over"] == 0

    df_2026 = pl.DataFrame({"ano_epi": [2025, 2026], "semana_epi": [1, 1]})
    with pytest.raises(ValueError, match="2026"):
        brt.assert_no_2026_frame(df_2026, context="teste")
    with pytest.raises(ValueError, match="2026"):
        brt.assert_no_2026_path(Path("data/raw/painel_2026.parquet"))


def test_suppress_count_and_project_version() -> None:
    assert brt.suppress_count(0) == "0"
    assert brt.suppress_count(1) == "&lt;5 (sup.)"
    assert brt.suppress_count(4) == "&lt;5 (sup.)"
    assert brt.suppress_count(5) == "5"
    assert brt.suppress_count(1200) == "1.200"

    from previsao_leitos import __version__

    ver = brt.read_project_version(Path(__file__).resolve().parents[2])
    assert ver == __version__


def _write_synthetic_workspace(root: Path) -> None:
    (root / "pyproject.toml").write_text(
        '[project]\nname = "previsao-de-leitos"\nversion = "2.0.0"\n', encoding="utf-8"
    )
    (root / "docs/adr").mkdir(parents=True)
    (root / "docs/adr/0001-test.md").write_text(
        "# ADR-0001: Teste (`lambda_pinn`) e ($G_{\\text{hydro}} + G_{\\text{health}}$)\n",
        encoding="utf-8",
    )
    (root / "docs/adr/0012-promocao-gbdt-agaci.md").write_text(
        "# ADR-0012: Promoção de `gbdt_agaci`\n", encoding="utf-8"
    )

    run_dir = root / "reports/runs/v20_clean_baseline"
    run_dir.mkdir(parents=True)
    (run_dir / "run_manifest.json").write_text(
        json.dumps(
            {
                "run_id": "v20_clean_baseline",
                "generated_at_utc": "2026-11-30T23:24:07Z",
                "git_sha": "abc1234",
                "seed": 42,
                "n_boot": 50,
                "g4_right_censoring": {"eval_year": 2025, "status": "FAIL", "observed_pct": 37.9},
            }
        ),
        encoding="utf-8",
    )

    targets = ("uti_adulto", "uti_total", "clinico", "respiratorio")
    cands = ("stacked_delta_agaci", "gbdt_agaci", "gbdt_conformal", "ridge_pooled", "persistencia")
    sum_rows = []
    fold_rows = []
    py_rows = []
    for t in targets:
        for c in cands:
            mase = 0.95 if c != "persistencia" else 1.0
            cov = 0.81 if c == "gbdt_agaci" else 0.77
            sum_rows.append(
                {
                    "target": t,
                    "candidate": c,
                    "mase_median": mase,
                    "mase_pooled": mase,
                    "mase_worst": mase + 0.05,
                    "coverage_median": cov,
                    "delta_r2_median": 0.12 if c != "persistencia" else 0.0,
                    "sign_hit_median": 0.55,
                    "peak_abs_median": 4.0,
                    "xcorr_lag": 2.0,
                    "event_mae": 20.0,
                    "monotonic_violations": 0,
                }
            )
            for yr in (2024, 2025):
                fold_rows.append(
                    {
                        "target": t,
                        "eval_year": yr,
                        "candidate": c,
                        "mase_macro": mase,
                        "mase_pooled": mase,
                        "coverage_p10_p90": cov,
                        "delta_r2": 0.12 if c != "persistencia" else 0.0,
                        "sign_hit": 0.55,
                        "peak_abs_weeks": 4.0,
                        "xcorr_lag": 2.0,
                        "event_mae": 20.0,
                        "monotonic_violations": 0,
                    }
                )
                py_rows.append(
                    {
                        "target": t,
                        "eval_year": yr,
                        "candidate": c,
                        "mase_pooled": mase,
                        "coverage_p10_p90": cov,
                        "delta_r2": 0.12,
                        "peak_abs_weeks": 4.0,
                        "xcorr_lag": 2.0,
                        "event_mae": 20.0,
                    }
                )
    pl.DataFrame(sum_rows).write_csv(run_dir / "backtest_summary.csv")
    pl.DataFrame(fold_rows).write_csv(run_dir / "backtest_folds.csv")
    pl.DataFrame(py_rows).write_csv(run_dir / "backtest_per_year.csv")

    # Painel sintético com 2 entidades e semanas 1..52 em 2022-2024 + 1..44 em 2025
    panel_rows = []
    pred_rows = []
    for ent_idx, ent in enumerate(("Região A", "Região B"), start=1):
        for yr in (2022, 2023, 2024, 2025):
            max_w = 44 if yr == 2025 else 52
            for wk in range(1, max_w + 1):
                val = 700.0 * ent_idx + 10.0 * (wk % 10)
                panel_rows.append(
                    {
                        "id_regiao_saude": f"4300{ent_idx}",
                        "nome_regiao_saude": ent,
                        "ano_epi": yr,
                        "semana_epi": wk,
                        "uti_adulto_diarias": val,
                        "uti_adulto_internacoes": val / 6.5,
                        "leptospirose_internacoes": 2.0 if wk == 19 else 0.0,
                        "respiratorio_pacientes_dia": 100.0,
                        "chuva_montante_multihop": 45.0 if 15 <= wk <= 24 else 10.0,
                        "cnes_uti_sus_leitos": 100.0 * ent_idx,
                        "cnes_uti_exist_leitos": 120.0 * ent_idx,
                        "prob_enchente_f03_oof": 0.6 if 17 <= wk <= 22 else 0.1,
                    }
                )
                if yr == 2024:
                    pred_rows.append(
                        {
                            "entity": ent,
                            "origin_year": 2024,
                            "origin_week": max(1, wk - 2),
                            "target_year": 2024,
                            "target_week": wk,
                            "observed": val,
                            "model": brt.CHAMPION,
                            "pred_p10": val * 0.85,
                            "pred_p50": val * 0.98,
                            "pred_p90": val * 1.15,
                            "pred_p95": val * 1.20,
                            "eval_year": 2024,
                            "target": "uti_adulto",
                        }
                    )

    (root / "data/processed").mkdir(parents=True)
    p_df = pl.DataFrame(panel_rows)
    p_df.filter(pl.col("ano_epi") <= 2024).write_parquet(
        root / "data/processed/rs_modeling_panel_v3.parquet"
    )
    p_df.write_parquet(root / "data/processed/rs_modeling_panel_v3_2025.parquet")
    pl.DataFrame(pred_rows).write_parquet(run_dir / "predictions.parquet")

    def _hyg_payload(g4_status: str, g4_val: float) -> dict[str, object]:
        gates = [
            {"gate_id": "G1", "status": "FAIL", "observed_value": 13.0, "threshold": 5.0},
            {"gate_id": "G3", "status": "FAIL", "observed_value": 8.48, "threshold": 1.3},
            {"gate_id": "G4", "status": g4_status, "observed_value": g4_val, "threshold": 25.0},
        ]
        return {
            "scorecard": {
                "overall_status": "FAIL",
                "passed_count": 0,
                "warn_count": 1 if g4_status == "WARN" else 0,
                "failed_count": 2 if g4_status == "WARN" else 3,
                "gates": gates,
            },
            "by_target": {t: {"scorecard": {"gates": gates}} for t in targets},
        }

    (root / "reports/hygiene").mkdir(parents=True)
    (root / "reports/hygiene/rs_v3_2024.json").write_text(
        json.dumps(_hyg_payload("WARN", 11.5)), encoding="utf-8"
    )
    (root / "reports/hygiene/rs_v3_2025.json").write_text(
        json.dumps(_hyg_payload("FAIL", 37.9)), encoding="utf-8"
    )

    audit_dir = root / "reports/audit"
    audit_dir.mkdir(parents=True)
    (audit_dir / "ruff.log").write_text("All checks passed!\n", encoding="utf-8")
    (audit_dir / "mypy.log").write_text(
        "Success: no issues found in 79 source files\n", encoding="utf-8"
    )
    (audit_dir / "pytest.log").write_text(
        "Total coverage: 86.50%\n280 passed, 1 deselected in 50.0s\n", encoding="utf-8"
    )
    (audit_dir / "constraints.log").write_text(
        "[OK] Floor de CONSTRAINTS.md aprovado em 133 arquivo(s) Python.\n", encoding="utf-8"
    )
    (audit_dir / "pip_audit.log").write_text("No known vulnerabilities found\n", encoding="utf-8")


def test_main_generates_validated_html_with_dynamic_metrics(tmp_path: Path) -> None:
    _write_synthetic_workspace(tmp_path)
    rc = brt.main(["--skip-pdf"], root=tmp_path)
    assert rc == 0

    html_path = tmp_path / "reports/relatorios/relatorio_tecnico.html"
    assert html_path.exists()
    content = html_path.read_text(encoding="utf-8")
    brt.validate_generated_html(content)

    assert "v2.0.0" in content
    assert "280 passando · 86.50% cobertura" in content
    assert "Not for patient care or live clinical use" in content
    assert brt.LGPD_BANNER_TEXT in content
    assert "242 passando" not in content
    assert "cobertura 84%" not in content
    assert "Solicitada" not in content
    assert "&amp;lt;" not in content
    assert "verificar log" not in content


def test_validate_generated_html_rejects_double_escape_and_stale_log() -> None:
    base = (
        f"<p>Not for patient care or live clinical use. {brt.LGPD_BANNER_TEXT}</p>"
    )
    with pytest.raises(ValueError, match="duplo escape"):
        brt.validate_generated_html(base + "<p>n &amp;lt; 5</p>")
    with pytest.raises(ValueError, match="verificar log"):
        brt.validate_generated_html(base + "<span>ruff: verificar log</span>")

