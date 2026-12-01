#!/usr/bin/env python3
"""Gera o Relatório Técnico-Científico em PDF (padrão oficial do projeto).

Fonte de verdade: artefatos de execuções reais em ``reports/`` e ``data/``.
Saída: HTML5/CSS3 editorial -> Chromium headless -> PDF com rodapé numerado.

Uso:
    uv run --no-sync --with pypdf --with reportlab python \
        scripts/build_relatorio_tecnico.py
"""

# ruff: noqa: E501, RUF001, S603, S607

from __future__ import annotations

import argparse
import base64
import html
import io
import json
import re
import subprocess
import sys
import tomllib
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]

PALETTE = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "red": "#D55E00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "black": "#111111",
    "gray": "#666666",
}
CHAMPION = "gbdt_agaci"
TARGETS_ORDER: tuple[str, ...] = ("uti_adulto", "uti_total", "clinico", "respiratorio")
TARGET_LABEL: dict[str, str] = {
    "uti_adulto": "UTI adulto",
    "uti_total": "UTI total",
    "clinico": "Clínico",
    "respiratorio": "Respiratório",
}
LGPD_BANNER_TEXT = (
    "supressão n &lt; 5 nas saídas publicadas e agregados SRAG; sem microdados individuais em disco."
)


# --------------------------------------------------------------------------- #
# Guardas de versão, caminhos e integridade temporal
# --------------------------------------------------------------------------- #
def read_project_version(root: Path = ROOT) -> str:
    """Lê a versão canônica diretamente de ``pyproject.toml``."""
    pyproject = root / "pyproject.toml"
    if not pyproject.exists():
        return "2.0.0"
    parsed = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    project = parsed.get("project", {})
    return str(project.get("version", "2.0.0"))


def assert_no_2026_path(path: Path) -> None:
    """Bloqueia qualquer tentativa de leitura de arquivos ligados ao holdout 2026."""
    if "2026" in path.name or any(part == "2026" for part in path.parts):
        raise ValueError(f"Acesso proibido a artefato de 2026 (holdout lacrado): {path}")


def assert_no_2026_frame(df: pl.DataFrame, *, context: str) -> None:
    """Garante ausência de linhas com ``ano_epi``/``eval_year``/``target_year`` >= 2026."""
    for col in ("ano_epi", "eval_year", "target_year"):
        if col in df.columns and df.filter(pl.col(col) >= 2026).height > 0:
            raise ValueError(f"Vazamento de holdout 2026 detectado em {context} (coluna {col}).")


def filter_provisional_panel(df: pl.DataFrame, *, max_2025_week: int = 44) -> pl.DataFrame:
    """Garante ano < 2026 e trunca 2025 em ``semana_epi <= max_2025_week`` (ADR-0011)."""
    assert_no_2026_frame(df, context="painel")
    if "ano_epi" in df.columns and "semana_epi" in df.columns:
        return df.filter(
            (pl.col("ano_epi") < 2026)
            & ((pl.col("ano_epi") < 2025) | (pl.col("semana_epi") <= max_2025_week))
        )
    return df


def _git_sha(root: Path = ROOT) -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except Exception:
        return "n/d"


# --------------------------------------------------------------------------- #
# Carregamento dinâmico de artefatos
# --------------------------------------------------------------------------- #
def load_summary(run_dir: Path) -> dict[tuple[str, str], dict[str, Any]]:
    df = pl.read_csv(run_dir / "backtest_summary.csv")
    return {(str(row["target"]), str(row["candidate"])): row for row in df.iter_rows(named=True)}


def load_folds(run_dir: Path) -> pl.DataFrame:
    df = pl.read_csv(run_dir / "backtest_folds.csv")
    assert_no_2026_frame(df, context="backtest_folds.csv")
    return df


def load_per_year(run_dir: Path) -> pl.DataFrame:
    df = pl.read_csv(run_dir / "backtest_per_year.csv")
    assert_no_2026_frame(df, context="backtest_per_year.csv")
    return df


def summarize_folds_subset(
    folds: pl.DataFrame,
    *,
    max_eval_year: int | None = None,
    exact_eval_year: int | None = None,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Agrega métricas por ``(target, candidate)`` a partir de ``backtest_folds.csv``."""
    sub = folds
    if max_eval_year is not None:
        sub = sub.filter(pl.col("eval_year") <= max_eval_year)
    if exact_eval_year is not None:
        sub = sub.filter(pl.col("eval_year") == exact_eval_year)

    out: dict[tuple[str, str], dict[str, Any]] = {}
    if sub.is_empty():
        return out

    agg = sub.group_by(["target", "candidate"]).agg(
        [
            pl.col("mase_macro").median().alias("mase_median"),
            pl.col("mase_pooled").median().alias("mase_pooled"),
            pl.col("mase_macro").max().alias("mase_worst"),
            pl.col("coverage_p10_p90").median().alias("coverage_median"),
            pl.col("delta_r2").median().alias("delta_r2_median"),
            pl.col("sign_hit").median().alias("sign_hit_median"),
            pl.col("peak_abs_weeks").median().alias("peak_abs_median"),
            pl.col("xcorr_lag").median().alias("xcorr_lag"),
            pl.col("event_mae").median().alias("event_mae"),
            pl.col("monotonic_violations").sum().alias("monotonic_violations"),
            pl.len().alias("n_folds"),
        ]
    )
    for row in agg.iter_rows(named=True):
        out[(str(row["target"]), str(row["candidate"]))] = row
    return out


def load_run_manifest(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "run_manifest.json"
    if not path.exists():
        return {}
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def load_hygiene(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def load_oof_reports(root: Path = ROOT) -> dict[str, dict[str, Any]]:
    reports: dict[str, dict[str, Any]] = {}
    for key, rel in (
        ("f03_2024", "data/processed/rs_f03_hydro_oof_v3.report.json"),
        ("f03_2025", "data/processed/rs_f03_hydro_oof_v3_2025.report.json"),
        ("srag_vintage", "data/processed/srag_non_uti_region_week_vintage.manifest.json"),
    ):
        p = root / rel
        if p.exists():
            reports[key] = json.loads(p.read_text(encoding="utf-8"))
    return reports


def load_verification_metrics(audit_dir: Path) -> dict[str, str]:
    """Lê logs reais de verificação mecânica em ``reports/audit/`` sem valores hardcoded."""
    metrics: dict[str, str] = {
        "ruff_status": "n/d",
        "mypy_status": "n/d",
        "mypy_files": "n/d",
        "pytest_passed": "n/d",
        "pytest_deselected": "0",
        "coverage_pct": "n/d",
        "constraints_status": "n/d",
        "constraints_files": "n/d",
        "pip_audit_status": "n/d",
    }

    ruff_log = audit_dir / "ruff.log"
    if ruff_log.exists():
        txt = ruff_log.read_text(encoding="utf-8", errors="ignore")
        metrics["ruff_status"] = "0 erros" if "All checks passed" in txt else "verificar log"

    mypy_log = audit_dir / "mypy.log"
    if mypy_log.exists():
        txt = mypy_log.read_text(encoding="utf-8", errors="ignore")
        m_ok = re.search(r"Success:\s+no issues found in\s+(\d+)\s+source files?", txt)
        if m_ok:
            metrics["mypy_status"] = "0 erros"
            metrics["mypy_files"] = m_ok.group(1)
        else:
            metrics["mypy_status"] = "verificar log"

    pytest_log = audit_dir / "pytest.log"
    if pytest_log.exists():
        txt = pytest_log.read_text(encoding="utf-8", errors="ignore")
        m_pass = re.search(r"(\d+)\s+passed", txt)
        if m_pass:
            metrics["pytest_passed"] = m_pass.group(1)
        m_des = re.search(r"(\d+)\s+deselected", txt)
        if m_des:
            metrics["pytest_deselected"] = m_des.group(1)
        m_cov = re.search(r"Total coverage:\s*([0-9]+(?:\.[0-9]+)?)%", txt)
        if not m_cov:
            m_cov = re.search(r"TOTAL\s+\d+\s+\d+\s+(?:\d+\s+\d+\s+)?([0-9]+(?:\.[0-9]+)?)%", txt)
        if m_cov:
            metrics["coverage_pct"] = m_cov.group(1)

    constraints_log = audit_dir / "constraints.log"
    if constraints_log.exists():
        txt = constraints_log.read_text(encoding="utf-8", errors="ignore")
        m_con = re.search(r"aprovado em\s+(\d+)\s+arquivo", txt)
        if m_con:
            metrics["constraints_status"] = "conforme"
            metrics["constraints_files"] = m_con.group(1)
        elif "[OK]" in txt:
            metrics["constraints_status"] = "conforme"

    pip_log = audit_dir / "pip_audit.log"
    if pip_log.exists():
        txt = pip_log.read_text(encoding="utf-8", errors="ignore")
        metrics["pip_audit_status"] = (
            "0 CVEs conhecidos" if "No known vulnerabilities found" in txt else "verificar log"
        )

    return metrics


def _parquet_footer_has_2026(path: Path) -> tuple[bool, int, int, int]:
    """Lê apenas metadados do rodapé Parquet (sem carregar linhas em memória)."""
    import pyarrow.parquet as pq

    meta = pq.read_metadata(path)
    n_rows = int(meta.num_rows)
    n_cols = int(meta.num_columns)
    year_cols = {"ano_epi", "ano", "ano_cmpt", "ano_cmpt_max", "eval_year", "target_year"}
    nulls_total = 0
    has_2026 = False
    for rg_idx in range(meta.num_row_groups):
        rg = meta.row_group(rg_idx)
        for col_idx in range(rg.num_columns):
            col = rg.column(col_idx)
            stats = col.statistics
            if stats is None:
                continue
            if stats.has_null_count:
                nulls_total += int(stats.null_count)
            col_name = col.path_in_schema.split(".")[0]
            if col_name in year_cols and stats.has_min_max and stats.max is not None:
                raw_max = stats.max
                max_year: int | None = None
                if isinstance(raw_max, (int, float)):
                    max_year = int(raw_max)
                elif isinstance(raw_max, str) and raw_max.strip().isdigit():
                    max_year = int(raw_max.strip())
                if max_year is not None and max_year >= 2026:
                    has_2026 = True
    return has_2026, n_rows, n_cols, nulls_total


def inventory(root: Path = ROOT) -> list[dict[str, Any]]:
    """Inventaria parquets em ``data/raw/**`` e ``data/processed/`` via metadados (zero leitura 2026)."""
    items: list[dict[str, Any]] = []
    candidates: list[Path] = []
    for base in (root / "data/processed", root / "data/raw"):
        if base.exists():
            candidates.extend(sorted(base.rglob("*.parquet")))

    for path in candidates:
        if "2026" in path.name or any(part == "2026" for part in path.parts):
            continue
        try:
            has_2026, n_rows, n_cols, nulls_total = _parquet_footer_has_2026(path)
            if has_2026:
                continue
            rel = str(path.relative_to(root))
            lgpd_note = (
                "Agregado LGPD (n < 5)"
                if "srag_" in path.name
                else "Agregado regional/estático (zero PII)"
            )
            items.append(
                {
                    "name": rel,
                    "rows": n_rows,
                    "cols": n_cols,
                    "nulls": nulls_total,
                    "mb": path.stat().st_size / 1024 / 1024,
                    "lgpd": lgpd_note,
                }
            )
        except Exception:  # noqa: S112
            continue
    return sorted(items, key=lambda x: -float(x["mb"]))


def adr_rows(root: Path = ROOT) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    for path in sorted((root / "docs/adr").glob("*.md")):
        first = path.read_text(encoding="utf-8").splitlines()[0].lstrip("# ").strip()
        code, _, title = first.partition(":")
        rows.append((code.strip(), title.strip()))
    return rows


def load_predictions_2024(run_dir: Path) -> pl.DataFrame:
    df = pl.read_parquet(run_dir / "predictions.parquet")
    assert_no_2026_frame(df, context="predictions.parquet")
    p = df.filter(
        (pl.col("target") == "uti_adulto")
        & (pl.col("target_year") == 2024)
        & (pl.col("model") == CHAMPION)
    )
    return p.unique(subset=["entity", "target_year", "target_week"], keep="first").sort(
        "target_week"
    )


def anchor_entities(preds: pl.DataFrame) -> list[str]:
    """Duas regiões-âncora por volume observado (sem nomes hardcoded)."""
    return (
        preds.group_by("entity")
        .agg(pl.col("observed").sum().alias("total"))
        .sort("total", descending=True)
        .head(2)["entity"]
        .to_list()
    )


def compute_capacity_contradictions(panel_2025: pl.DataFrame) -> list[dict[str, Any]]:
    """Calcula semanas-região com ocupação UTI > 130% por ano (2020-2024 + 2025<=44)."""
    clean = filter_provisional_panel(panel_2025, max_2025_week=44)
    out: list[dict[str, Any]] = []
    for yr in (2020, 2021, 2022, 2023, 2024, 2025):
        sub = clean.filter(pl.col("ano_epi") == yr)
        if sub.is_empty():
            continue
        sus_over = sub.filter(
            (pl.col("cnes_uti_sus_leitos") > 0)
            & ((pl.col("uti_adulto_diarias") / 7.0) > 1.30 * pl.col("cnes_uti_sus_leitos"))
        ).height
        exist_over = sub.filter(
            (pl.col("cnes_uti_exist_leitos") > 0)
            & ((pl.col("uti_adulto_diarias") / 7.0) > 1.30 * pl.col("cnes_uti_exist_leitos"))
        ).height
        out.append(
            {
                "year": yr,
                "label": f"{yr}* (≤44)" if yr == 2025 else str(yr),
                "sus_over": sus_over,
                "exist_over": exist_over,
            }
        )
    return out


def compute_pandemic_stats(panel_2024: pl.DataFrame) -> dict[str, float]:
    """Calcula multiplicadores estaduais de choque pandêmico 2020/2021 vs 2019."""
    clean = filter_provisional_panel(panel_2024)
    sums = {
        int(r["ano_epi"]): float(r["tot"])
        for r in clean.filter(pl.col("ano_epi").is_in([2019, 2020, 2021]))
        .group_by("ano_epi")
        .agg(pl.col("uti_adulto_diarias").sum().alias("tot"))
        .iter_rows(named=True)
    }
    base = sums.get(2019, 1.0) or 1.0
    reg_2019 = clean.filter(pl.col("ano_epi") == 2019).group_by("nome_regiao_saude").agg(
        pl.col("uti_adulto_diarias").sum().alias("y19")
    )
    reg_2021 = clean.filter(pl.col("ano_epi") == 2021).group_by("nome_regiao_saude").agg(
        pl.col("uti_adulto_diarias").sum().alias("y21")
    )
    joined = reg_2019.join(reg_2021, on="nome_regiao_saude").filter(pl.col("y19") > 0)
    med_2021 = (
        float((joined["y21"] / joined["y19"]).median()) if not joined.is_empty() else 0.0
    )
    return {
        "ratio_2020": sums.get(2020, 0.0) / base,
        "ratio_2021": sums.get(2021, 0.0) / base,
        "median_region_2021": med_2021,
    }


def compute_counterfactuals_2024(
    panel_2024: pl.DataFrame,
    preds_2024: pl.DataFrame,
    anchors: Sequence[str],
    *,
    seed: int = 42,
) -> tuple[pl.DataFrame, list[dict[str, Any]]]:
    """Executa BSTS pré-choque e SimPy determinístico para as 2 regiões-âncora."""
    from previsao_leitos.audit.bsts_counterfactual import PreShockBstsCounterfactual
    from previsao_leitos.readiness.simulator import (
        HospitalReadinessConfig,
        simulate_counterfactual_readiness,
    )

    clean = filter_provisional_panel(panel_2024)
    bsts = PreShockBstsCounterfactual(shock_year=2024, shock_start_week=18, control_cols=())
    bsts.fit(
        clean,
        entity_col="nome_regiao_saude",
        target_col="uti_adulto_diarias",
        year_col="ano_epi",
        week_col="semana_epi",
    )
    ev24 = clean.filter(pl.col("ano_epi") == 2024).rename(
        {"ano_epi": "target_ano_epi", "semana_epi": "target_semana_epi"}
    )
    cf = bsts.predict_counterfactual(
        ev24,
        entity_col="nome_regiao_saude",
        year_col="target_ano_epi",
        week_col="target_semana_epi",
        target_col="uti_adulto_diarias",
    )

    sim_rows: list[dict[str, Any]] = []
    icu_los = 6.46
    for idx, ent in enumerate(anchors):
        sub_cf = cf.filter(
            (pl.col("nome_regiao_saude") == ent) & (pl.col("target_semana_epi").is_between(18, 28))
        )
        excess_beds = (
            float(sub_cf["excess_obs"].mean() or 0.0) / 7.0 if not sub_cf.is_empty() else 0.0
        )

        p_ent = clean.filter(
            (pl.col("nome_regiao_saude") == ent)
            & (pl.col("ano_epi") == 2024)
            & (pl.col("semana_epi").is_between(10, 35))
        ).sort("semana_epi")
        pr_ent = preds_2024.filter(
            (pl.col("entity") == ent) & (pl.col("target_week").is_between(10, 35))
        ).sort("target_week")
        joined = p_ent.join(pr_ent, left_on="semana_epi", right_on="target_week", how="inner")
        if joined.is_empty():
            continue

        base_beds = max(10, round(float(joined["cnes_uti_sus_leitos"].median() or 50.0)))
        surge_beds = 90 if base_beds >= 400 else max(10, round(base_beds * 0.2))
        polder_loss = 0.15 if idx == 0 else 0.0
        sched = pl.DataFrame(
            {
                "chegadas_semanais": (joined["observed"] / icu_los).to_list(),
                "previsao_p90_semanal": (joined["pred_p90"] / icu_los).to_list(),
                "em_cheia_hidro": (joined["prob_enchente_f03_oof"] >= 0.5)
                .cast(pl.Int64)
                .to_list(),
            }
        )
        cfg = HospitalReadinessConfig(
            region_label=ent,
            base_beds=base_beds,
            surge_beds=surge_beds,
            los_days=icu_los,
            elective_share=0.22,
            surge_lead_time_days=3,
            polder_hospital_loss_frac=polder_loss,
        )
        sim = simulate_counterfactual_readiness(sched, cfg, seed=seed)
        sim_rows.append(
            {
                "entity": ent,
                "base_beds": base_beds,
                "surge_beds": surge_beds,
                "polder_loss_pct": round(polder_loss * 100),
                "bsts_excess_beds_day": excess_beds,
                "h0_peak_queue": sim.reactive_h0.peak_queue_patients,
                "h0_overload_days": sim.reactive_h0.overload_days_gt95,
                "h2_peak_queue": sim.proactive_h2.peak_queue_patients,
                "h2_overload_days": sim.proactive_h2.overload_days_gt95,
                "queue_reduction_pct": sim.queue_peak_reduction_pct,
                "overload_days_saved": sim.overload_days_saved,
            }
        )
    return cf, sim_rows


def suppress_count(val: float | int | None) -> str:
    """Formata contagens publicadas com supressão LGPD n < 5 (ADR-0005 Opção B)."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "0"
    v = round(float(val))
    if 0 < v < 5:
        return "&lt;5 (sup.)"
    return f"{v:,}".replace(",", ".")


# --------------------------------------------------------------------------- #
# Figuras (300 DPI, Okabe-Ito)
# --------------------------------------------------------------------------- #
def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def save_fig(fig: Any, fig_dir: Path, name: str) -> str:
    path = fig_dir / name
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return base64.b64encode(path.read_bytes()).decode()


def fig_mase(summary: dict[tuple[str, str], dict[str, Any]], fig_dir: Path) -> str:
    targets = [t for t in TARGETS_ORDER if (t, CHAMPION) in summary]
    med = [float(summary[(t, CHAMPION)]["mase_median"]) for t in targets]
    pooled = [float(summary[(t, CHAMPION)]["mase_pooled"]) for t in targets]
    pers = [float(summary[(t, "persistencia")]["mase_median"]) for t in targets]
    x = np.arange(len(targets))
    fig, ax = plt.subplots(figsize=(6.8, 3.1))
    ax.bar(x - 0.24, med, 0.24, label="Campeão (MASE mediano)", color=PALETTE["blue"])
    ax.bar(x, pooled, 0.24, label="Campeão (MASE pooled)", color=PALETTE["sky"])
    ax.bar(x + 0.24, pers, 0.24, label="Persistência", color=PALETTE["gray"], alpha=0.7)
    ax.axhline(1.0, color=PALETTE["red"], ls="--", lw=1, label="Empate ingênuo (MASE = 1)")
    for i, (m, p) in enumerate(zip(med, pooled, strict=False)):
        ax.text(i - 0.24, m + 0.008, f"{m:.3f}", ha="center", fontsize=6.8)
        ax.text(i, p + 0.008, f"{p:.3f}", ha="center", fontsize=6.8)
    ax.set_xticks(x, [TARGET_LABEL[t] for t in targets])
    ax.set_ylabel("MASE (7 folds: 2019–2025 ≤44)")
    ax.set_ylim(0.80, 1.06)
    ax.legend(fontsize=7, ncol=2, loc="lower right")
    ax.set_title("Fig. 1 — MASE mediano e pooled do campeão vs. persistência (7 folds)")
    return save_fig(fig, fig_dir, "fig1_mase.png")


def fig_coverage(summary: dict[tuple[str, str], dict[str, Any]], fig_dir: Path) -> str:
    targets = [t for t in TARGETS_ORDER if (t, CHAMPION) in summary]
    cov_agaci = [float(summary[(t, CHAMPION)]["coverage_median"]) * 100 for t in targets]
    cov_conf = [
        float(summary.get((t, "gbdt_conformal"), summary[(t, CHAMPION)])["coverage_median"]) * 100
        for t in targets
    ]
    x = np.arange(len(targets))
    fig, ax = plt.subplots(figsize=(6.8, 3.0))
    b1 = ax.bar(x - 0.18, cov_agaci, 0.36, label="gbdt_agaci (Campeão)", color=PALETTE["green"])
    b2 = ax.bar(x + 0.18, cov_conf, 0.36, label="gbdt_conformal (Challenger)", color=PALETTE["orange"])
    ax.axhline(80, color=PALETTE["red"], ls="--", lw=1, label="Nominal P10–P90 (80%)")
    for b, v in zip(b1, cov_agaci, strict=False):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", fontsize=7.2)
    for b, v in zip(b2, cov_conf, strict=False):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", fontsize=7.2)
    ax.set_xticks(x, [TARGET_LABEL[t] for t in targets])
    ax.set_ylabel("Cobertura empírica (%)")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=7, loc="lower right")
    ax.set_title("Fig. 2 — Cobertura empírica P10–P90: AgACI vs. Conformal estático (7 folds)")
    return save_fig(fig, fig_dir, "fig2_coverage.png")


def fig_folds(folds: pl.DataFrame, fig_dir: Path) -> str:
    fig, ax = plt.subplots(figsize=(6.8, 3.2))
    colors = {
        "uti_adulto": PALETTE["blue"],
        "uti_total": PALETTE["purple"],
        "clinico": PALETTE["green"],
        "respiratorio": PALETTE["orange"],
    }
    years = sorted(folds["eval_year"].unique().to_list())
    for target in TARGETS_ORDER:
        d = folds.filter((pl.col("candidate") == CHAMPION) & (pl.col("target") == target)).sort(
            "eval_year"
        )
        if d.is_empty():
            continue
        ax.plot(
            d["eval_year"],
            d["mase_pooled"],
            marker="o",
            lw=1.6,
            color=colors[target],
            label=TARGET_LABEL[target],
        )
    ax.axhline(1.0, color=PALETTE["red"], ls="--", lw=1, label="Empate ingênuo")
    if 2025 in years:
        ax.axvspan(2024.6, 2025.4, color=PALETTE["sky"], alpha=0.14, label="2025 provisório (≤44)")
    ax.set_xticks(years, [f"{y}*" if y == 2025 else str(y) for y in years])
    ax.set_ylabel("MASE pooled por fold")
    ax.legend(fontsize=6.8, ncol=3, loc="upper right")
    ax.set_title("Fig. 3 — Estabilidade do campeão fold a fold (2019–2025 ≤44)")
    return save_fig(fig, fig_dir, "fig3_folds.png")


def fig_per_year_heatmap(per_year: pl.DataFrame, fig_dir: Path) -> str:
    """F47: mapa de calor diagnóstico ano a ano (2019-2025) por alvo e modelo."""
    models = ["stacked_delta_agaci", "gbdt_agaci", "ridge_pooled", "persistencia"]
    model_labels = ["stacked_agaci", "gbdt_agaci", "ridge_pooled", "persistência"]
    targets = ["uti_adulto", "clinico", "respiratorio"]
    years = sorted(per_year["eval_year"].unique().to_list())

    fig, axes = plt.subplots(1, len(targets), figsize=(9.4, 3.1), sharey=True)
    for ax, tgt in zip(axes, targets, strict=False):
        mat = np.full((len(models), len(years)), np.nan)
        sub = per_year.filter(pl.col("target") == tgt)
        for i, m in enumerate(models):
            for j, yr in enumerate(years):
                hit = sub.filter((pl.col("candidate") == m) & (pl.col("eval_year") == yr))
                if not hit.is_empty():
                    mat[i, j] = float(hit["mase_pooled"][0])
        im = ax.imshow(mat, cmap="RdYlBu_r", vmin=0.80, vmax=1.15, aspect="auto")
        for i in range(len(models)):
            for j in range(len(years)):
                val = mat[i, j]
                if np.isfinite(val):
                    txt_color = "white" if val > 1.07 or val < 0.85 else "#111111"
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.4, color=txt_color)
        ax.set_xticks(range(len(years)), [f"{str(y)[2:]}*" if y == 2025 else str(y)[2:] for y in years])
        ax.set_title(TARGET_LABEL[tgt], fontsize=9)
    axes[0].set_yticks(range(len(models)), model_labels, fontsize=7.5)
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.85, label="MASE pooled")
    fig.suptitle(
        "Fig. 4 — Diagnóstico F47 ano a ano (2019–2025* ≤44): heterogeneidade de regime",
        fontsize=10,
        y=1.04,
    )
    return save_fig(fig, fig_dir, "fig4_per_year_heatmap.png")


def fig_trajectory(
    preds: pl.DataFrame,
    panel: pl.DataFrame,
    cf_df: pl.DataFrame,
    fig_dir: Path,
) -> str:
    entities = anchor_entities(preds)
    cap = (
        panel.filter(pl.col("ano_epi") == 2024)
        .group_by(["nome_regiao_saude", "semana_epi"])
        .agg(pl.col("cnes_uti_sus_leitos").max().alias("cap"))
    )
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 5.4), sharex=True)
    for ax, ent in zip(axes, entities, strict=False):
        d = preds.filter(pl.col("entity") == ent).sort("target_week")
        if d.is_empty():
            ax.text(0.5, 0.5, "sem dados", ha="center", transform=ax.transAxes)
            continue
        w = d["target_week"].to_numpy()
        obs = d["observed"].to_numpy() / 7.0
        p50 = d["pred_p50"].to_numpy() / 7.0
        p10 = d["pred_p10"].to_numpy() / 7.0
        p90 = d["pred_p90"].to_numpy() / 7.0
        c = cap.filter(pl.col("nome_regiao_saude") == ent).sort("semana_epi")
        cf_ent = cf_df.filter(pl.col("nome_regiao_saude") == ent).sort("target_semana_epi")

        ax.fill_between(w, p10, p90, color=PALETTE["sky"], alpha=0.35, label="Banda P10–P90")
        ax.plot(w, p50, color=PALETTE["blue"], lw=1.6, label="Previsto P50 (ex-ante, h=2)")
        ax.plot(w, obs, color=PALETTE["black"], lw=1.3, label="Observado (SIH)")
        if not cf_ent.is_empty():
            ax.plot(
                cf_ent["target_semana_epi"].to_numpy(),
                cf_ent["y_cf_no_flood"].to_numpy() / 7.0,
                color=PALETTE["green"],
                ls="-.",
                lw=1.2,
                label="Contrafactual BSTS (sem enchente)",
            )
        if not c.is_empty():
            ax.plot(
                c["semana_epi"],
                c["cap"],
                color=PALETTE["red"],
                ls="--",
                lw=1.1,
                label="Capacidade SUS CNES",
            )
        ax.set_title(ent, fontsize=9)
        ax.set_ylabel("Leitos ocupados/dia")
        ax.legend(fontsize=6.2, ncol=3, loc="upper left")
    axes[-1].set_xlabel("Semana epidemiológica (2024)")
    fig.suptitle(
        "Fig. 5 — Previsto ex-ante vs. observado vs. contrafactual BSTS em 2024 (UTI adulto)",
        fontsize=10,
    )
    fig.tight_layout()
    return save_fig(fig, fig_dir, "fig5_trajectory.png")


def fig_capacity(cap_rows: list[dict[str, Any]], fig_dir: Path) -> str:
    labels = [r["label"] for r in cap_rows]
    s0 = [r["sus_over"] for r in cap_rows]
    s1 = [r["exist_over"] for r in cap_rows]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    ax.bar(x - 0.19, s0, 0.38, label="Capacidade SUS (atual)", color=PALETTE["red"])
    ax.bar(x + 0.19, s1, 0.38, label="Todos os leitos existentes", color=PALETTE["blue"])
    for i, (a, b) in enumerate(zip(s0, s1, strict=False)):
        ax.text(i - 0.19, a + 8, str(a), ha="center", fontsize=7)
        ax.text(i + 0.19, b + 8, str(b), ha="center", fontsize=7)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Semanas-região com ocupação > 130%")
    ax.legend(fontsize=7)
    ax.set_title("Fig. 6 — Contradições físicas por ano e base de capacidade (2020–2025* ≤44)")
    return save_fig(fig, fig_dir, "fig6_capacity.png")


def fig_hygiene(hyg24: dict[str, Any], hyg25: dict[str, Any], fig_dir: Path) -> str:
    g24 = {g["gate_id"]: g for g in hyg24["scorecard"]["gates"]}
    g25 = {g["gate_id"]: g for g in hyg25["scorecard"]["gates"]}
    specs = [
        ("G1 (2025)", float(g25["G1"]["observed_value"]), float(g25["G1"]["threshold"]), "VIF máx."),
        ("G3 (2025)", float(g25["G3"]["observed_value"]), float(g25["G3"]["threshold"]), "Razão ocupação"),
        ("G4 (2024)", float(g24["G4"]["observed_value"]), float(g24["G4"]["threshold"]), "Queda cauda 2024 (%)"),
        ("G4 (2025)", float(g25["G4"]["observed_value"]), float(g25["G4"]["threshold"]), "Queda cauda 2025 (%)"),
    ]
    labels, ratios, colors, notes = [], [], [], []
    for gid, obs, thr, label in specs:
        labels.append(f"{gid} — {label}")
        ratios.append(obs / thr if thr else 0.0)
        colors.append(PALETTE["red"] if obs > thr else PALETTE["green"])
        notes.append(f"{obs:.2f} / {thr:.2f}")
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    y = np.arange(len(labels))
    ax.barh(y, ratios, color=colors, height=0.52)
    ax.axvline(1.0, color=PALETTE["black"], ls="--", lw=1, label="Limite FAIL do gate")
    for i, (r, n) in enumerate(zip(ratios, notes, strict=False)):
        ax.text(r + 0.06, i, n, va="center", fontsize=7.6)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Valor observado / limite")
    ax.legend(fontsize=7, loc="lower right")
    ax.set_title("Fig. 7 — Scorecard de higiene (2024 vs. 2025): distância ao limite")
    return save_fig(fig, fig_dir, "fig7_hygiene.png")


def fig_phase(summary: dict[tuple[str, str], dict[str, Any]], fig_dir: Path) -> str:
    targets = [t for t in TARGETS_ORDER if (t, CHAMPION) in summary]
    champ = [float(summary[(t, CHAMPION)]["peak_abs_median"]) for t in targets]
    pers = [float(summary[(t, "persistencia")]["peak_abs_median"]) for t in targets]
    xcorr = [float(summary[(t, CHAMPION)].get("xcorr_lag", 2.0)) for t in targets]
    x = np.arange(len(targets))
    fig, ax = plt.subplots(figsize=(6.8, 3.0))
    ax.bar(x - 0.24, champ, 0.24, label="Campeão (erro pico)", color=PALETTE["orange"])
    ax.bar(x, pers, 0.24, label="Persistência (erro pico)", color=PALETTE["gray"], alpha=0.7)
    ax.bar(x + 0.24, xcorr, 0.24, label="Campeão (xcorr_lag)", color=PALETTE["sky"])
    for i, (v, xl) in enumerate(zip(champ, xcorr, strict=False)):
        ax.text(i - 0.24, v + 0.12, f"{v:.1f}", ha="center", fontsize=7.2)
        ax.text(i + 0.24, xl + 0.12, f"{xl:.1f}", ha="center", fontsize=7.2)
    ax.set_xticks(x, [TARGET_LABEL[t] for t in targets])
    ax.set_ylabel("Defasagem / erro de fase (semanas)")
    ax.legend(fontsize=7, ncol=3, loc="upper right")
    ax.set_title("Fig. 8 — Erro de fase do pico e defasagem cruzada (xcorr_lag)")
    return save_fig(fig, fig_dir, "fig8_phase.png")


def fig_delta_skill(summary: dict[tuple[str, str], dict[str, Any]], fig_dir: Path) -> str:
    targets = [t for t in TARGETS_ORDER if (t, CHAMPION) in summary]
    xs = [float(summary[(t, CHAMPION)]["mase_median"]) for t in targets]
    ys = [float(summary[(t, CHAMPION)]["delta_r2_median"]) for t in targets]
    colors = [PALETTE["red"], PALETTE["purple"], PALETTE["green"], PALETTE["blue"]][: len(targets)]
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    ax.axhline(0.20, color=PALETTE["red"], ls="--", lw=1, label="Piso de previsão (ΔR² = 0,20)")
    ax.axvline(1.0, color=PALETTE["gray"], ls=":", lw=1, label="Empate com persistência (MASE = 1)")
    for x_v, y_v, c, t in zip(xs, ys, colors, targets, strict=False):
        ax.scatter(x_v, y_v, s=90, color=c, zorder=3)
        ax.annotate(
            TARGET_LABEL[t],
            (x_v, y_v),
            textcoords="offset points",
            xytext=(7, 5),
            fontsize=8,
        )
    ax.set_xlim(min(xs) - 0.03, 1.02)
    ax.set_ylim(0.0, max(max(ys), 0.21) + 0.05)
    ax.set_xlabel("MASE mediano (menor = melhor)")
    ax.set_ylabel("ΔR² da mudança (maior = melhor)")
    ax.legend(fontsize=7, loc="lower left")
    ax.set_title("Fig. 9 — Nível vs. mudança: fronteira entre nowcast e previsão")
    return save_fig(fig, fig_dir, "fig9_delta_skill.png")


def load_wave2_artifacts(root: Path = ROOT) -> dict[str, Any]:
    """Carrega dinamicamente artefatos da Onda 2 (F51: H4, H5, H2, H3)."""
    out: dict[str, Any] = {}
    p_h45 = root / "reports/runs/wave2_h4_h5/backtest_folds.csv"
    if p_h45.exists():
        df = pl.read_csv(p_h45)
        d6 = df.filter(pl.col("eval_year") <= 2024)
        agg6 = d6.group_by(["target", "candidate"]).agg(
            [
                pl.col("mase_macro").median().alias("mase_macro"),
                pl.col("mase_pooled").median().alias("mase_pooled"),
                pl.col("mase_pooled").max().alias("mase_worst"),
                pl.col("coverage_p10_p90").median().alias("cov"),
                pl.col("delta_r2").median().alias("dr2"),
                pl.col("peak_abs_weeks").median().alias("peak"),
                pl.col("event_mae").median().alias("event_mae"),
                pl.col("monotonic_violations").sum().alias("viol"),
            ]
        )
        out["h45_6f"] = {(r["target"], r["candidate"]): r for r in agg6.to_dicts()}
    p_h2 = root / "reports/runs/wave2_h2_onset/h2_summary.json"
    if p_h2.exists():
        out["h2"] = json.loads(p_h2.read_text(encoding="utf-8"))
    p_h3 = root / "reports/runs/wave2_h3_srag_vintage/h3_summary.json"
    if p_h3.exists():
        out["h3"] = json.loads(p_h3.read_text(encoding="utf-8"))
    return out


def load_wave3_artifacts(root: Path = ROOT) -> dict[str, Any]:
    """Carrega dinamicamente artefatos da Onda 3 (F52: H7, H8, H6)."""
    out: dict[str, Any] = {}
    p_g3 = root / "reports/runs/wave3_h7_capacity/h7b_g3_summary.json"
    if p_g3.exists():
        out["h7_g3"] = json.loads(p_g3.read_text(encoding="utf-8"))
    p_hb = root / "reports/runs/wave3_h7_capacity/h7b_cnes_hb_folds.csv"
    if p_hb.exists():
        df = pl.read_csv(p_hb).filter(pl.col("eval_year") <= 2024)
        agg = df.group_by(["hb_variant", "cap_fallback"]).agg(
            [
                pl.col("mase_pooled").median().alias("mase_pooled"),
                pl.col("delta_r2").median().alias("dr2"),
                pl.col("coverage_p10_p90").median().alias("cov"),
            ]
        )
        out["h7_hb_6f"] = {(r["hb_variant"], r["cap_fallback"]): r for r in agg.to_dicts()}
    p_h7a = root / "reports/runs/wave3_h7_capacity/h7a_capacity_ab_folds.csv"
    if p_h7a.exists():
        df7a = pl.read_csv(p_h7a).filter(
            (pl.col("candidate") == CHAMPION) & (pl.col("eval_year") <= 2024)
        )
        agg7a = df7a.group_by(["target", "cap_cfg"]).agg(
            [
                pl.col("mase_pooled").median().alias("mase_pooled"),
                pl.col("coverage_p10_p90").median().alias("cov"),
                pl.col("delta_r2").median().alias("dr2"),
            ]
        )
        out["h7a_6f"] = {(r["target"], r["cap_cfg"]): r for r in agg7a.to_dicts()}
    p_h8 = root / "reports/runs/wave3_h8_delay_diarias/h8_summary.json"
    if p_h8.exists():
        out["h8"] = json.loads(p_h8.read_text(encoding="utf-8"))
    p_h8_csv = root / "reports/runs/wave3_h8_delay_diarias/h8_2024_monthly_wom_validation.csv"
    if p_h8_csv.exists():
        out["h8_tail_df"] = pl.read_csv(p_h8_csv)
    p_h6 = root / "reports/runs/wave3_h6_hydro_probe/h6_feasibility.json"
    if p_h6.exists():
        out["h6"] = json.loads(p_h6.read_text(encoding="utf-8"))
    return out


def fig_wave2(wave2: dict[str, Any], fig_dir: Path) -> str | None:
    """Fig. 10 - Onda 2 (F51): H4 em respiratório e H5 em clínico (6 folds 2019-2024)."""
    h45 = wave2.get("h45_6f")
    if not h45:
        return None
    cands_r = ["ridge_monotone_agaci", "gbdt_agaci", "ridge_pooled"]
    cands_c = ["bocpd_stacked_agaci", "stacked_delta_agaci", "gbdt_agaci"]
    if not all(("respiratorio", c) in h45 for c in cands_r):
        return None
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9))
    labels_r = ["H4 Ridge\nMonot. + AgACI", "GBDT\nAgACI", "Ridge\nlegado"]
    dr2_r = [float(h45[("respiratorio", c)]["dr2"]) for c in cands_r]
    viol_r = [int(h45[("respiratorio", c)]["viol"]) for c in cands_r]
    bars = axes[0].bar(
        labels_r, dr2_r, color=[PALETTE["green"], PALETTE["blue"], PALETTE["orange"]]
    )
    axes[0].axhline(0.20, color=PALETTE["red"], ls="--", lw=1, label="Piso ΔR² = 0,20")
    for b, v, vl in zip(bars, dr2_r, viol_r, strict=False):
        axes[0].text(
            b.get_x() + b.get_width() / 2,
            v + 0.008,
            f"{v:.3f}\n({vl} viol.)",
            ha="center",
            fontsize=6.8,
        )
    axes[0].set_ylim(0.0, max(dr2_r) + 0.07)
    axes[0].set_ylabel("ΔR² da mudança (6 folds)")
    axes[0].set_title("H4 — Respiratório (aceito desafiante)")
    axes[0].legend(fontsize=6.5, loc="lower right")

    labels_c = ["H5 BOCPD\n+ AgACI", "Stacked\n(M7)", "GBDT\nAgACI"]
    dr2_c = [float(h45[("clinico", c)]["dr2"]) for c in cands_c]
    mw_c = [float(h45[("clinico", c)]["mase_worst"]) for c in cands_c]
    bars2 = axes[1].bar(
        labels_c, dr2_c, color=[PALETTE["purple"], PALETTE["sky"], PALETTE["blue"]]
    )
    axes[1].axhline(0.25, color=PALETTE["red"], ls="--", lw=1, label="Gate H5 ΔR² = 0,25")
    for b, v, mw in zip(bars2, dr2_c, mw_c, strict=False):
        axes[1].text(
            b.get_x() + b.get_width() / 2,
            v + 0.008,
            f"{v:.3f}\n(worst {mw:.3f})",
            ha="center",
            fontsize=6.8,
        )
    axes[1].set_ylim(0.0, 0.30)
    axes[1].set_title("H5 — Clínico (rejeitado por 0,012)")
    axes[1].legend(fontsize=6.5, loc="lower right")
    fig.suptitle("Fig. 10 — Onda 2 (F51): H4 (respiratório) e H5 (clínico) em 6 folds", fontsize=9)
    return save_fig(fig, fig_dir, "fig10_wave2_h4_h5.png")


def fig_wave3(wave3: dict[str, Any], fig_dir: Path) -> str | None:
    """Fig. 11 - Onda 3 (F52): H7 trade-off CNES HB (G3 vs dR2) e H8 cauda 2024 W45-W52."""
    g3 = wave3.get("h7_g3")
    hb6 = wave3.get("h7_hb_6f")
    tail_df = wave3.get("h8_tail_df")
    if not g3 or not hb6 or tail_df is None:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9))
    variants = ["cnes_uti_sus_leitos", "cnes_uti_sus_plus_covid_hb", "cnes_uti_sus_max_hb"]
    v_lbls = ["SUS\n(base)", "SUS +\nCOVID HB", "max(SUS,\nHB)"]
    ratios = [float(g3[v]["all_10_24"]["max_ratio"]) for v in variants]
    dr2s = [float(hb6[(v, "demand_mean")]["dr2"]) for v in variants]
    x = np.arange(len(variants))
    ax1 = axes[0]
    ax1.bar(x - 0.18, ratios, 0.34, color=PALETTE["orange"], label="G3 max_ratio")
    ax1.set_ylabel("G3 max_ratio (menor = melhor)", color=PALETTE["orange"], fontsize=7.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(v_lbls, fontsize=7.2)
    ax1.set_ylim(0, 10.0)
    ax1b = ax1.twinx()
    ax1b.bar(x + 0.18, dr2s, 0.34, color=PALETTE["blue"], label="ΔR² UTI (6f)")
    ax1b.set_ylabel("ΔR² UTI 6f (maior = melhor)", color=PALETTE["blue"], fontsize=7.5)
    ax1b.set_ylim(0, 0.11)
    ax1.set_title("H7 — CNES HB: G3 cai −55%, ΔR² cai −42%", fontsize=8)

    ax2 = axes[1]
    ws = tail_df["semana_epi"].to_numpy()
    ax2.plot(ws, tail_df["true_uti"].to_numpy() / 7.0, "o-", color=PALETTE["black"], lw=1.6, label="Real maduro (2025)")
    ax2.plot(ws, tail_df["obs_uti"].to_numpy() / 7.0, "s--", color=PALETTE["gray"], lw=1.2, label="Censurado (2024-12)")
    ax2.plot(ws, tail_df["pred_uti_wom"].to_numpy() / 7.0, "^-", color=PALETTE["red"], lw=1.5, label="H8 WoM CL (+30% Dez)")
    ax2.axvline(48.5, color=PALETTE["purple"], ls=":", lw=1.0)
    ax2.text(46.5, 1820, "Nov\n2,7%", fontsize=6.8, color=PALETTE["green"], ha="center")
    ax2.text(50.5, 1820, "Dez\n+30,1%", fontsize=6.8, color=PALETTE["red"], ha="center")
    ax2.set_xlabel("Semana ISO (2024 W45–W52)")
    ax2.set_ylabel("UTI (leitos/dia)")
    ax2.set_title("H8 — Cauda 2024: aceleração fiscal Dez", fontsize=8)
    ax2.legend(fontsize=6.2, loc="lower left")
    fig.suptitle("Fig. 11 — Onda 3 (F52): H7 (CNES HB) e H8 (triângulo de diárias SIH)", fontsize=9)
    return save_fig(fig, fig_dir, "fig11_wave3_h7_h8.png")


# --------------------------------------------------------------------------- #
# HTML + Validação
# --------------------------------------------------------------------------- #
def b64img(data: str, alt: str) -> str:
    return f'<img src="data:image/png;base64,{data}" alt="{html.escape(alt)}">'


def _latex_inline_to_html(match: re.Match[str]) -> str:
    expr = match.group(1)
    expr = re.sub(r"\\text\{([^}]+)\}", r"\1", expr)
    expr = re.sub(r"_\{([^}]+)\}", r"<sub>\1</sub>", expr)
    expr = re.sub(r"\^\{([^}]+)\}", r"<sup>\1</sup>", expr)
    expr = expr.replace(r"\ge", "≥").replace(r"\le", "≤").replace(r"\Delta", "Δ")
    return expr


def md_inline_to_html(text: str) -> str:
    """Escapa HTML e converte crases Markdown e LaTeX inline em HTML semântico."""
    escaped = html.escape(text)
    converted = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
    return re.sub(r"\$([^$\n]+)\$", _latex_inline_to_html, converted)


def table(headers: list[str], rows: list[list[str]], cls: str = "") -> str:
    th = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>'


def pt(value: float, digits: int) -> str:
    """Formata número com vírgula decimal (pt-BR)."""
    return f"{value:.{digits}f}".replace(".", ",")


def kpi(value: str, label: str, note: str, tone: str = "") -> str:
    return (
        f'<div class="kpi {tone}"><div class="kpi-value">{value}</div>'
        f'<div class="kpi-label">{label}</div><div class="kpi-note">{note}</div></div>'
    )


def card(title: str, body: str) -> str:
    return f'<div class="model-card"><h4>{title}</h4>{body}</div>'


def validate_generated_html(html_text: str) -> None:
    """Garante zero Markdown/LaTeX cru e presença das fronteiras canônicas (Doc1)."""
    forbidden_patterns: list[tuple[str, str]] = [
        (r"`", "backtick Markdown cru encontrado no HTML"),
        (r"\*\*", "negrito Markdown '**' encontrado no HTML"),
        (r"\|\s*---+\s*\|", "tabela Markdown '| --- |' encontrada no HTML"),
        (r"\$[^$\n]+\$", "delimitador LaTeX '$...$' encontrado no HTML"),
        (r"2025\+", "referência desatualizada a holdout '2025+'"),
        (r"holdout de 2025 nunca é lido", "contradição de holdout 2025 no texto"),
        (r"por <i>pinball loss</i>", "descrição incorreta do QuantileGBDTForecaster"),
        (r"Solicitada", "status obsoleto 'Solicitada' no catálogo de fontes"),
        (r"verificar log", "status de verificação não resolvido ('verificar log') no HTML"),
        (r"&amp;(?:lt|gt);", "duplo escape HTML ('&amp;lt;' / '&amp;gt;') encontrado no HTML"),
        (r"\bn/d\s+(?:passando|passed|testes)\b", "contagem de testes ausente ('n/d') no HTML"),
    ]
    for pat, msg in forbidden_patterns:
        if re.search(pat, html_text):
            raise ValueError(f"HTML inválido: {msg} (padrão={pat!r})")

    required_substrings = (
        "Not for patient care or live clinical use",
        LGPD_BANNER_TEXT,
    )
    for req in required_substrings:
        if req not in html_text:
            raise ValueError(f"HTML inválido: cláusula obrigatória ausente ({req!r})")


def _build_flood_window_rows(
    preds: pl.DataFrame,
    panel: pl.DataFrame,
    cf_df: pl.DataFrame,
    entity: str,
) -> list[list[str]]:
    tr = preds.filter((pl.col("entity") == entity) & (pl.col("target_week").is_between(15, 24)))
    rain = (
        panel.filter((pl.col("nome_regiao_saude") == entity) & (pl.col("ano_epi") == 2024))
        .select(["semana_epi", "chuva_montante_multihop"])
    )
    cf_sub = (
        cf_df.filter((pl.col("nome_regiao_saude") == entity) & (pl.col("target_semana_epi").is_between(15, 24)))
        .select(["target_semana_epi", "y_cf_no_flood"])
    )
    joined = (
        tr.join(rain, left_on="target_week", right_on="semana_epi", how="left")
        .join(cf_sub, left_on="target_week", right_on="target_semana_epi", how="left")
        .sort("target_week")
    )
    rows: list[list[str]] = []
    for row in joined.iter_rows(named=True):
        obs = float(row["observed"]) / 7.0
        p50 = float(row["pred_p50"]) / 7.0
        p90 = float(row["pred_p90"]) / 7.0
        cf_val = float(row["y_cf_no_flood"]) / 7.0 if row.get("y_cf_no_flood") is not None else 0.0
        err = 100.0 * (p50 - obs) / obs if obs else 0.0
        inside = float(row["pred_p10"]) <= float(row["observed"]) <= float(row["pred_p90"])
        rows.append(
            [
                str(row["target_week"]),
                pt(float(row["chuva_montante_multihop"] or 0.0), 1),
                pt(cf_val, 1),
                pt(p50, 1),
                pt(p90, 1),
                pt(obs, 1),
                f"{err:+.1f}%".replace(".", ","),
                "sim" if inside else "não",
            ]
        )
    return rows


def build_html(data: dict[str, Any]) -> str:
    version = str(data["version"])
    today = str(data["today"])
    sha = str(data["sha"])
    run_id = str(data["run_id"])
    verif: dict[str, str] = data["verification"]
    manifest: dict[str, Any] = data["manifest"]

    s7 = data["summary"]
    s6 = data["summary_6fold"]
    s25 = data["summary_2025"]
    hyg24 = data["hygiene_2024"]
    hyg25 = data["hygiene_2025"]
    gates24 = {g["gate_id"]: g for g in hyg24["scorecard"]["gates"]}
    gates25 = {g["gate_id"]: g for g in hyg25["scorecard"]["gates"]}
    g4_manifest = manifest.get("g4_right_censoring", {})
    g4_obs_pct = float(g4_manifest.get("observed_pct", gates25["G4"]["observed_value"]))

    mase7 = {t: float(s7[(t, CHAMPION)]["mase_median"]) for t in TARGETS_ORDER}
    mase_p7 = {t: float(s7[(t, CHAMPION)]["mase_pooled"]) for t in TARGETS_ORDER}
    cov7 = {t: float(s7[(t, CHAMPION)]["coverage_median"]) for t in TARGETS_ORDER}
    cov_conf7 = {t: float(s7[(t, "gbdt_conformal")]["coverage_median"]) for t in TARGETS_ORDER}
    phase7 = {t: float(s7[(t, CHAMPION)]["peak_abs_median"]) for t in TARGETS_ORDER}
    xcorr7 = {t: float(s7[(t, CHAMPION)]["xcorr_lag"]) for t in TARGETS_ORDER}
    ev_mae7 = {t: float(s7[(t, CHAMPION)]["event_mae"]) for t in TARGETS_ORDER}
    delta7 = {t: float(s7[(t, CHAMPION)]["delta_r2_median"]) for t in TARGETS_ORDER}
    sign7 = {t: float(s7[(t, CHAMPION)]["sign_hit_median"]) for t in TARGETS_ORDER}
    worst7 = {t: float(s7[(t, CHAMPION)]["mase_worst"]) for t in TARGETS_ORDER}
    pers_phase = {t: float(s7[(t, "persistencia")]["peak_abs_median"]) for t in TARGETS_ORDER}

    mase6 = {t: float(s6[(t, CHAMPION)]["mase_median"]) for t in TARGETS_ORDER}
    cov6 = {t: float(s6[(t, CHAMPION)]["coverage_median"]) for t in TARGETS_ORDER}
    delta6 = {t: float(s6[(t, CHAMPION)]["delta_r2_median"]) for t in TARGETS_ORDER}

    uti_gain_pct = (1.0 - mase7["uti_adulto"]) * 100.0
    cli_gain_pct = (1.0 - mase7["clinico"]) * 100.0
    resp_gain_pct = (1.0 - mase7["respiratorio"]) * 100.0

    # Contagens dinâmicas de higiene 2025
    n_fail_25 = int(hyg25["scorecard"]["failed_count"])
    n_warn_25 = int(hyg25["scorecard"]["warn_count"])
    hyg_kpi_val = f"{n_fail_25} FAIL · {n_warn_25} WARN"

    # Regiões-âncora e tabelas W15-24
    anchors = anchor_entities(data["preds"])
    anchor_blocks: list[str] = []
    for idx, ent in enumerate(anchors, start=1):
        rows_w = _build_flood_window_rows(data["preds"], data["panel"], data["cf_df"], ent)
        anchor_blocks.append(
            f"<h3>4.1.{idx} Janela da enchente de 2024 — {html.escape(ent)}</h3>"
            + table(
                [
                    "Semana",
                    "Chuva mont. (mm)",
                    "BSTS (leitos/dia)",
                    "P50 (leitos/dia)",
                    "P90",
                    "Observado",
                    "Erro",
                    "Na banda",
                ],
                rows_w,
                "small",
            )
        )

    # Ranking estadual afetado (2024 W15-24 vs W1-14)
    rank_rows = [
        [
            html.escape(str(r["nome_regiao_saude"])),
            pt(float(r["base_beds"]), 1),
            pt(float(r["flood_beds"]), 1),
            f"{float(r['delta_pct']):+.1f}%".replace(".", ","),
            pt(float(r["rain_sum"]), 0),
        ]
        for r in data["state_ranking"]
    ]
    rank_tbl = table(
        ["Região de saúde", "Base W1–14 (leitos/dia)", "Enchente W15–24", "Variação %", "Chuva mont. (mm)"],
        rank_rows,
        "small",
    )

    # Onda 2 (Leptospirose) + Respiratório / SRAG não-UTI vintage em 2024 W15-28 (supressão n < 5)
    w2_rows = [
        [
            str(r["semana_epi"]),
            suppress_count(r["lepto"]),
            suppress_count(r["resp_pd"]),
            suppress_count(r["srag_non_uti"]),
            pt(float(r["rain_mean"]), 1),
        ]
        for r in data["wave2_rows"]
    ]
    w2_tbl = table(
        [
            "Semana (2024)",
            "Leptospirose (intern.)",
            "Respiratório (pac.-dia)",
            "SRAG não-UTI vintage",
            "Chuva média (mm)",
        ],
        w2_rows,
        "small",
    )

    # SimPy e BSTS summary table
    sim_tbl_rows = [
        [
            html.escape(str(r["entity"])),
            f"{r['base_beds']} (+{r['surge_beds']} surge; -{r['polder_loss_pct']}% pôlder)",
            f"{r['bsts_excess_beds_day']:+.1f}".replace(".", ","),
            f"{r['h0_peak_queue']} pac. ({r['h0_overload_days']}d ≥95%)",
            f"{r['h2_peak_queue']} pac. ({r['h2_overload_days']}d ≥95%)",
            f"{r['queue_reduction_pct']:.1f}% ({r['overload_days_saved']}d)".replace(".", ","),
        ]
        for r in data["sim_rows"]
    ]
    sim_tbl = table(
        [
            "Região-âncora",
            "Capacidade simulada",
            "Excesso BSTS (leitos/dia)",
            "Reativo h=0",
            "Proativo h=2",
            "Redução fila (dias salvos)",
        ],
        sim_tbl_rows,
        "small",
    )

    # Comparação 7-fold & 6-fold Champion-Challenger
    comp_candidates = ("stacked_delta_agaci", "gbdt_agaci", "gbdt_conformal", "ridge_pooled", "persistencia")
    comp_rows: list[list[str]] = []
    for tgt in TARGETS_ORDER:
        for cand in comp_candidates:
            r7 = s7.get((tgt, cand))
            r6 = s6.get((tgt, cand))
            if not r7 or not r6:
                continue
            comp_rows.append(
                [
                    TARGET_LABEL[tgt],
                    f"<code>{html.escape(cand)}</code>",
                    pt(float(r6["mase_median"]), 4),
                    pt(float(r7["mase_median"]), 4),
                    pt(float(r7["mase_pooled"]), 4),
                    pt(float(r7["coverage_median"]) * 100, 1) + "%",
                    pt(float(r7["delta_r2_median"]), 3),
                    str(int(r7["monotonic_violations"])),
                ]
            )
    comp_tbl = table(
        [
            "Alvo",
            "Modelo",
            "MASE 6-fold",
            "MASE 7-fold",
            "MASE pooled",
            "Cobertura 7f",
            "ΔR² 7f",
            "Viol. mono.",
        ],
        comp_rows,
        "small",
    )

    # Scorecard higiene por alvo (2024 vs 2025)
    hyg_target_rows: list[list[str]] = []
    for tgt in TARGETS_ORDER:
        t24 = {g["gate_id"]: g for g in hyg24["by_target"][tgt]["scorecard"]["gates"]}
        t25 = {g["gate_id"]: g for g in hyg25["by_target"][tgt]["scorecard"]["gates"]}
        hyg_target_rows.append(
            [
                TARGET_LABEL[tgt],
                f"{t25['G1']['status']} ({pt(float(t25['G1']['observed_value']), 2)})",
                f"{t25['G3']['status']} ({pt(float(t25['G3']['observed_value']) * 100, 1)}%)",
                f"{t24['G4']['status']} ({pt(float(t24['G4']['observed_value']), 1)}%)",
                f"{t25['G4']['status']} ({pt(float(t25['G4']['observed_value']), 1)}%)",
            ]
        )
    hyg_target_tbl = table(
        ["Alvo", "G1 VIF (2025)", "G3 Capacidade (2025)", "G4 Cauda (2024)", "G4 Cauda (2025)"],
        hyg_target_rows,
        "small",
    )

    inv_rows = [
        [
            f"<code>{html.escape(str(i['name']))}</code>",
            f"{int(i['rows']):,}".replace(",", "."),
            str(i["cols"]),
            f"{int(i['nulls']):,}".replace(",", "."),
            pt(float(i["mb"]), 2),
            html.escape(str(i["lgpd"])),
        ]
        for i in data["inventory"][:16]
    ]
    adr_tbl = table(
        ["ADR", "Decisão"],
        [[f"<b>{html.escape(c)}</b>", md_inline_to_html(t)] for c, t in data["adrs"]],
    )

    srag_prof = data["oof_reports"].get("srag_vintage", {}).get("profile", {})
    srag_n_rows = int(srag_prof.get("registros_rs_total", 241409))
    srag_note = (
        f"Agregada (2019–2025 ≤44; {srag_n_rows:,} reg. originais); "
        "F43 e F51 (H2/H3) rejeitadas"
    ).replace(",", ".")

    sources = [
        ["SIH-SUS", "Sistema de Informações Hospitalares (DATASUS)", "Ativa (+ triângulo diárias 2024–25)", "Demanda, diárias UTI/clínico/respiratório e auditoria H8"],
        ["CNES", "Cadastro Nacional de Estabelecimentos de Saúde", "Ativa (+ habilitações HB 2010–25)", "Capacidade SUS/existente (modelo) e HB diagnóstico G3 (H7)"],
        ["IBGE", "Malhas e população municipal", "Ativa", "Mapa município → região de saúde"],
        ["NASA POWER", "Reanálise meteorológica diária", "Ativa", "Chuva, API, vento, umidade"],
        ["ERA5-Land", "Reanálise climática europeia (grade 0,1°)", "Ativa", "Chuva, umidade do solo e validação anti-G6"],
        ["MapBiomas", "Uso e cobertura do solo", "Ativa", "Estáticas estruturais ponderadas anti-MAUP"],
        ["ANA HidroWeb / Zenodo", "Cotas fluviométricas e Zenodo 16929471", "Encerrado V1 (H6 parada)", "Zenodo cobre apenas 3 cheias 2023–24; GEFS quebra v11→v12"],
        ["SIVEP-Gripe / SRAG", "Vigilância de SRAG (influenza/COVID/VSR)", srag_note, "Agregados UTI/não-UTI vintage (supressão n < 5; raw expurgado)"],
        ["SINAN", "Agravos de notificação (leptospirose/dengue)", "Parcial (dengue ok; lepto bloqueado)", "Onda 2 pós-enchente"],
        ["NOAA CPC", "Índices ENSO (ONI)", "Ativa", "Teleconexão climática com publication lag causal"],
        ["S2iD/FIDE", "Decretos e danos (MIDR)", "Pendente", "Deslocamento e dano à rede"],
        ["OxCGRT / mobilidade", "Stringência e mobilidade (2020–22)", "Não integrada", "Regime pandêmico"],
    ]
    src_tbl = table(
        ["Sigla", "Nome oficial", "Status", "Uso no pipeline"],
        [[f"<b>{html.escape(a)}</b>", html.escape(b), html.escape(c), html.escape(d)] for a, b, c, d in sources],
        "small",
    )

    test_str = f"{verif['pytest_passed']} testes, cobertura {verif['coverage_pct']}%"
    stack = [
        ["Polars", "Dataframes lazy/streaming", "2 níveis (memória + Hive)"],
        ["scikit-learn", "HistGradientBoosting (squared_error + monotonic_cst)", "Campeão (P50 + escala)"],
        ["AgACI", "Conformal adaptativo online, causal h=2", "Campeão (intervalos)"],
        ["PyMC / nutpie", "Bayes hierárquico (NUTS)", "Challenger"],
        ["SimPy", "Simulação operacional de contingência", "Auditoria"],
        ["statsmodels", "BSTS contrafactual (UnobservedComponents)", "Auditoria"],
        ["pytest / pytest-cov", test_str, "Gate C-03"],
        ["ruff / mypy / constraints", f"{verif['ruff_status']} · {verif['mypy_files']} src · {verif['constraints_files']} py", "Gates C-01/C-02/C-04"],
        ["pip-audit", verif["pip_audit_status"], "Gate C-06"],
    ]
    stack_tbl = table(["Ferramenta", "Papel", "Estado"], stack, "small")

    rejected = [
        ["ENSO RONI / BOM / SOI (E1–E3)", "Fase e MASE", "Sem ganho fora da amostra; removidos (F26–F28)"],
        ["Temperatura média (F31)", "Feature exógena", "Redundante com harmônicos sazonais; removida"],
        ["Dengue SINAN (F25)", "Feature exógena", "+0,2% a +3,7% MASE; removida"],
        ["Memória do choque (F20)", "Fase e MASE", "±0,3% MASE; removida"],
        ["Ensemble calibrado (F22)", "Diversificação", "Perde em 4/5 alvos por correlação"],
        ["Neural quantílico MLP (F32)", "Nova classe", "+2,5% a +12,1% de MASE; rejeitado"],
        ["Capacidade <code>existente</code> (F33-b)", "Denominador", "MASE +0,56% / +1,14% (ADR-0009)"],
        ["Fallback <code>capacity_median</code> (F33-c)", "Fallback CNES", "MASE −0,11%, mas cobertura −0,0006 (ADR-0010)"],
        ["Delta-first exógeno (F36)", "Sem âncora", "ΔR² 0,160 &lt; 0,25; rejeitado"],
        ["Stacking condicional (F37/F37b)", "P50 + AgACI", "Falha critérios pré-registro (F37b ΔR² 0,241)"],
        ["Remoção de estáticas G1 (F38b)", "VIF 12,99→2,05", "Piora MASE clínico e ΔR² UTI; G1 é estrutural"],
        ["SRAG (SIVEP) como feature (F43)", "ΔR²/fase", "Misto; nulo nas folds 2020/21; lag 10 dias"],
        ["A12 calendário / A13 chuva futura (F41)", "Fase e ΔR²", "Sem ganho consistente nem com chuva perfeita"],
        ["B4 multi-horizonte / B5 tendência (F39)", "ΔR²/fase", "Sem ganho confiável após corrigir vazamento"],
        ["e-SUS SG (F45 / A17)", "Nowcast sindrômico", "Bloqueado (403) e sem histórico pré-2020"],
        ["Nowcast da cauda 2025 (F46)", "Correção Chain-Ladder", "Corrige internações, não diárias"],
        ["H5 — BOCPD/EWMA causal (F51)", "Regime clínico/UTI", "Clínico MASE_worst −2,34%, mas ΔR² 0,2384 &lt; 0,25 (margem mínima)"],
        ["H2 — OnsetSurgeDetector + B19 (F51)", "Detecção onset t+1..3", "UTI Recall@lead≥2 = 0,109 &lt; 0,35 (critério de parada)"],
        ["H3 — SRAG não-UTI vintage (F51)", "DT_DIGITA ≤ t₀", "UTI ΔR² −0,025; resp. +0,013 &lt; +0,02 (lag 9–22d anula lead)"],
        ["H7 — CNES HB + cap_median (F52)", "Denominador G3", "HB corta G3 −55%, mas derruba ΔR² −41%..−97%; cap_median piora uti_total"],
        ["H8 — Triângulo diárias SIH (F52)", "Cauda W45–W52 2024", "WMAPE 16,07% UTI / 12,57% PD &gt;&gt; 5% (aceleração fiscal de dez.)"],
        ["H6 — Zenodo 16929471 + GEFS (F52)", "Cotas/chuva no F03", "Critério de parada: Zenodo só 3 cheias 2023–24; GEFS quebra v11→v12"],
    ]
    rej_tbl = table(["Experimento", "Alvo", "Veredito"], rejected, "small")

    pend = [
        [md_inline_to_html(p.title), md_inline_to_html(p.status), md_inline_to_html(p.note)]
        for p in data["pending"]
    ]
    pend_tbl = table(["Base / tópico", "Estado", "Por que importa"], pend, "small")

    limits = [
        [
            f"Erro de fase de {pt(min(phase7.values()), 1)}–{pt(max(phase7.values()), 1)} semanas",
            "Fig. 8; H2 e H3 rejeitados em F51 (lag SRAG 9–22d)",
            "Assumir nowcast em UTI; usar H4 (ridge_monotone_agaci) em respiratório (−0,9 sem.)",
            "Estrutural V1",
        ],
        [
            f"Persistência domina UTI (MASE {pt(mase7['uti_adulto'], 3)})",
            "22 experimentos rejeitados (F20–F52); ΔR² UTI ≈ 0,075",
            "Comunicar explicitamente como nowcast calibrado + bandas AgACI ≥ 80%",
            "Confirmado (F51/F52)",
        ],
        [
            f"2020–2021 são regime ({pt(data['pandemic']['ratio_2021'], 2)}× vs. 2019)",
            "Treino termina em 2018/2019; AgACI cobre incerteza",
            "Manter AgACI online (h=2) e bandas calibradas por regime",
            "Mitigado (ADR-0012)",
        ],
        [
            "CNES subcontado em 2020–2022 (G3 FAIL)",
            "H7 (F52): HB corta G3 −55% mas derruba ΔR² em −41%..−97%",
            "Manter SUS + demand_mean no modelo (ADR-0009/0010); usar HB só em diagnóstico",
            "Auditado (F52)",
        ],
        [
            "Censura de cauda em 2025 (G4 FAIL)",
            f"Queda de {pt(g4_obs_pct, 1)}%; H8 provou aceleração fiscal em dez. (+30%)",
            "Manter truncamento programático em <code>semana_epi &lt;= 44</code> (ADR-0011 Opção A)",
            "Enforced (F52)",
        ],
        [
            "Cotas fluviométricas / GEFS sem série contínua",
            "H6 (F52): Zenodo 16929471 só 3 cheias; GEFS quebra v11→v12 em 2020-09",
            "Manter F03 semanal causal sobre ERA5-Land/NASA POWER até série nacional V2",
            "Encerrado V1 (F52)",
        ],
        [
            "V2 nacional sem orçamento executado",
            "ADR-0008 / plano V2",
            "Extração incremental por UF com <code>dry_run</code> e teto de custo após M2 (2026)",
            "Próxima etapa (V2)",
        ],
    ]
    lim_tbl = table(["Limitação", "Evidência", "Contorno adotado", "Status"], limits, "small")

    new_methods = [
        ("H4 — Ridge Monotônico + AgACI (ACEITO em respiratório)", "Onda 2 concluída (F51)", "Venceu gbdt_agaci em 5/6 folds de respiratório (MASE pooled 0,8640, ΔR² 0,2238, fase 5,50 sem., 0 violações vs. 1.494 em ridge_pooled). Disponível via --models ridge_monotone_agaci."),
        ("Marco M2 — Avaliação única no Holdout 2026", "Próximo marco V1", "Descongelamento único e congelado de 2026 somente após fechamento das competências de 2025 (G4 &lt;= 10%), mantendo gbdt_agaci (ADR-0012) e H4 pré-registrados."),
        ("Hetero-ST-GNN", "Fronteira V2 (Brasil)", "Grafo espaço-temporal heterogêneo para fluxos intermunicipais e transbordamento entre regiões nas 27 UFs."),
        ("TimesFM 2.5 (Apache-2.0)", "Fronteira V2 (Brasil)", "Foundation model zero-shot para regiões com histórico curto na escala nacional."),
        ("PyMC NUTS + pymoo Pareto", "Auditoria e prontidão", "Pooling bayesiano Região ⊂ Bacia e otimização multiobjetivo de contingência hospitalar."),
        ("Leave-UF-Out / Leave-Basin-Out", "Validação externa V2", "Medir transportabilidade entre estados e biomas brasileiros antes de qualquer adoção pública."),
    ]
    new_cards = "".join(card(t, f"<p><i>{sub}</i></p><p>{desc}</p>") for t, sub, desc in new_methods)

    model_cards = "".join(
        [
            card(
                "GBDT location-scale monotônico + AgACI (campeão — ADR-0012)",
                "<p><b>Sigla:</b> Gradient Boosting Decision Trees (<code>HistGradientBoostingRegressor</code>) + "
                "<i>Aggregated Adaptive Conformal Inference</i>.</p>"
                "<p><b>Onde:</b> alvos de ocupação (UTI adulto, UTI total, clínico e respiratório).</p>"
                "<p><b>Como:</b> o estimador central usa <code>HistGradientBoostingRegressor(loss='squared_error', "
                "monotonic_cst=...)</code> sobre o delta alvo (preservando 0 violações monotônicas em 100% das "
                "folhas), acoplado a quantis residuais heterocedásticos escalados pelo porte regional "
                "(<code>y_roll12</code>). Nos intervalos, o <code>AgACI</code> online recalibra a largura "
                "agregando especialistas por pesos exponenciais com defasagem causal <code>h=2</code> e "
                "normalização por <code>capacidade_sem</code>.</p>"
                "<p><b>Por quê:</b> garante cobertura ≥ 80% em todos os alvos (inclusive nos choques de "
                "2020–2021) mantendo P50 idêntico ao <code>gbdt_conformal</code> e zero violações físicas.</p>",
            ),
            card(
                "GBDT + conformal estático (challenger)",
                "<p><b>Onde:</b> referência auditada da camada de intervalos.</p>"
                "<p><b>Como:</b> mesmo P50 do campeão, com largura calibrada apenas pelos resíduos do ano "
                "anterior normalizados por estresse hidrológico.</p>"
                "<p><b>Por quê:</b> serve de controle direto para provar o ganho de cobertura do AgACI "
                "sem confundir acurácia pontual com calibração.</p>",
            ),
            card(
                "Persistência",
                "<p><b>Onde:</b> baseline obrigatório em toda a régua.</p>"
                "<p><b>Como:</b> repete a ocupação da semana de origem (t₀) sem somar deslocamento mediano "
                "ao P50, estimando dispersão pelos resíduos causais de treino.</p>"
                "<p><b>Por quê:</b> piso honesto; se o campeão não vence a persistência, não há valor "
                "preditivo real.</p>",
            ),
            card(
                "Sazonal ingênuo",
                "<p><b>Onde:</b> baseline secundário.</p>"
                "<p><b>Como:</b> repete a mesma semana do ano anterior (lag 52).</p>"
                "<p><b>Por quê:</b> captura sazonalidade anual sem aprender relações espúrias.</p>",
            ),
            card(
                "Ridge agrupado (pooled)",
                "<p><b>Onde:</b> challenger linear.</p>"
                "<p><b>Como:</b> regressão linear regularizada sobre o delta, com quantis empíricos. "
                "Sem restrição monotônica explícita, apresenta milhares de violações sob choque extremo.</p>"
                "<p><b>Por quê:</b> referência linear interpretável; motiva a hipótese <code>H4</code>.</p>",
            ),
            card(
                "Stacked Delta + AgACI (challenger)",
                "<p><b>Onde:</b> combinação convexa de P50 exógeno e âncora, com AgACI.</p>"
                "<p><b>Como:</b> mistura P50 do campeão e do modelo de delta usando peso otimizado em "
                "calibração e limiar de volatilidade congelado em <code>cal_df</code>.</p>"
                "<p><b>Por quê:</b> testa ganho de MASE com 0 violações monotônicas.</p>",
            ),
            card(
                "Hurdle + Binomial Negativa",
                "<p><b>Onde:</b> agravos esparsos (leptospirose, trauma).</p>"
                "<p><b>Como:</b> duas partes (ocorrência × magnitude) para contagens com excesso de zeros.</p>"
                "<p><b>Por quê:</b> evita prever frações de internação em séries de contagem.</p>",
            ),
            card(
                "Ridge monotônico restrito + AgACI (H4 — desafiante aceito em respiratório, F51)",
                "<p><b>Sigla:</b> <code>ConstrainedMonotonicRidgeForecaster</code> (<code>ridge_monotone_agaci</code>).</p>"
                "<p><b>Onde:</b> alvo respiratório (opt-in via <code>--models ridge_monotone_agaci</code>).</p>"
                "<p><b>Como:</b> regressão Ridge sobre o delta-ocupação resolvida via <code>L-BFGS-B</code> com "
                "restrição <code>bounds &gt;= 0</code> nas features hidrológicas (e projeção pós-otimização), "
                "acoplada a intervalos adaptativos <code>AgACI</code>.</p>"
                "<p><b>Por quê:</b> elimina 100% das 1.494 violações monotônicas do <code>ridge_pooled</code> e "
                "vence o campeão em 5/6 folds de respiratório (ΔR² 0,2238, cobertura 80,5%).</p>",
            ),
            card(
                "Change-Point Stacked + AgACI (H5 — opt-in, F51)",
                "<p><b>Sigla:</b> <code>ChangePointStackedAgaciForecaster</code> (<code>bocpd_stacked_agaci</code>).</p>"
                "<p><b>Como:</b> detector online causal CUSUM/EWMA sobre inovações passadas de <code>y_origin</code> "
                "(limiar congelado em <code>cal_df</code>) para ponderar P50 exógeno + âncora com <code>AgACI</code>.</p>"
                "<p><b>Por quê:</b> reduz <code>MASE_worst</code> em clínico (−2,34%), mas falha ΔR² ≥ 0,25 por 0,012.</p>",
            ),
            card(
                "Detector Causal de Onset (H2 — diagnóstico, F51)",
                "<p><b>Sigla:</b> <code>OnsetSurgeDetector</code> (<code>demand/onset_detector.py</code>).</p>"
                "<p><b>Como:</b> classifica entrada real em surto (<code>y₀ &lt; 1,05×roll12</code> cruzando "
                "<code>≥ 1,15×roll12</code> em <code>t+1..t+3</code>), bloqueando colunas <code>*_final</code> em X.</p>"
                "<p><b>Por quê:</b> corrige o viés pós-pico de F40 e prova que sem líder sem lag o recall em UTI cai a 11%.</p>",
            ),
            card(
                "Neural quantílico (MLP) — rejeitado",
                "<p><b>Onde:</b> spike metodológico, candidato opt-in.</p>"
                "<p><b>Como:</b> MLP com cabeça P10–P95 otimizada por função de perda quantílica.</p>"
                "<p><b>Por quê:</b> testar se outra família arquitetural quebra a persistência sem líder viral "
                "(não quebrou).</p>",
            ),
        ]
    )

    encyclo = [
        ("MASE", "Erro absoluto médio escalonado pela persistência. MASE = 1 significa empatar com o ingênuo; abaixo de 1, há ganho."),
        ("MASE pooled", "Razão entre o MAE global concatenado de todas as regiões/semanas e o MAE global da persistência (protege contra médias instáveis por região)."),
        ("MAE e Event MAE", "Erro absoluto médio geral e restrito às semanas de evento extremo (janela de cheia/surto), em diárias ou pacientes-dia."),
        ("Pinball loss", "Métrica assimétrica de avaliação de quantis (P10/P50/P90/P95) que penaliza sub e superestimação conforme o nível nominal."),
        ("Cobertura empírica", "Fração de observações dentro da banda P10–P90; o alvo nominal é 80%."),
        ("AgACI", "Conformal adaptativo que atualiza a largura da banda online (feedback lag h=2), sem usar informação futura."),
        ("VIF", "Fator de inflação de variância: mede colinearidade entre covariáveis. Acima de 5 indica redundância linear."),
        ("Censura à direita", "Queda artificial no fim da série por atraso de processamento/digitação (G4), não por queda real de demanda."),
        ("Holdout intocado (2026)", "Ano lacrado (2026) nunca lido durante desenvolvimento ou baseline; 2025 permanece avaliação provisória (semana ≤ 44) enquanto G4 &gt; 10% (ADR-0011 Opção A)."),
        ("Catraca champion-challenger", "Regra que só promove um challenger se ele superar o campeão sem regredir cobertura (&lt; 0,80), monotonicidade (&gt; 0) ou métricas secundárias."),
        ("Monotonicidade", "Restrição estrutural (ADR-0001) de que mais chuva/exposição nunca reduza a demanda prevista."),
        ("xcorr_lag", "Defasagem (em semanas) de máxima correlação cruzada entre série prevista e observada, complementando peak_abs_weeks."),
        ("LGPD (n &lt; 5)", "Supressão de pequenas células nas saídas publicadas e agregados SRAG; zero PII e zero microdados individuais em disco (ADR-0005 Opção B)."),
        ("ENSO", "El Niño–Oscilação Sul: teleconexão climática (ONI com publication lag causal) que modula chuva no Sul do Brasil."),
        ("Ex-ante vs. ex-post", "Previsão com informação estritamente disponível em t₀ vs. análise retrospectiva completa."),
        ("ΔR² da mudança", "Parcela da variância da variação semanal (y − y_origin) explicada pelo modelo; 0 equivale à persistência e ≥ 0,20 é o piso de habilidade preditiva."),
        ("Triângulo de atraso (Chain-Ladder)", "Matriz de desenvolvimento por semana do evento × defasagem de faturamento SIH; em H8 revelou aceleração fiscal não-estacionária em dezembro."),
        ("CNES HB (Habilitações)", "Tabela ministerial de portarias de habilitação de leitos (ex.: código 2612 UTI Adulto COVID-19); reduz G3 (−55%) mas gera degraus artificiais no denominador preditivo."),
    ]
    encyclo_html = "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in encyclo)

    metrics_rows = [
        ["MASE mediano 7f — UTI adulto", pt(mase7["uti_adulto"], 4), "Persistência (1,0000)", f"{uti_gain_pct:.1f}% menos erro mediano (pooled {pt(mase_p7['uti_adulto'], 4)})".replace(".", ",")],
        ["MASE mediano 7f — UTI total", pt(mase7["uti_total"], 4), "Persistência (1,0000)", f"{(1 - mase7['uti_total']) * 100:.1f}% menos erro mediano (pooled {pt(mase_p7['uti_total'], 4)})".replace(".", ",")],
        ["MASE mediano 7f — clínico", pt(mase7["clinico"], 4), "Persistência (1,0000)", f"{cli_gain_pct:.1f}% menos erro mediano (pooled {pt(mase_p7['clinico'], 4)})".replace(".", ",")],
        ["MASE mediano 7f — respiratório", pt(mase7["respiratorio"], 4), "Persistência (1,0000)", f"{resp_gain_pct:.1f}% menos erro mediano (pooled {pt(mase_p7['respiratorio'], 4)})".replace(".", ",")],
        ["Cobertura P10–P90 — UTI adulto", pt(cov7["uti_adulto"] * 100, 1) + "%", f"Nominal 80% · Conformal {pt(cov_conf7['uti_adulto'] * 100, 1)}%", "Acima do piso nominal; supera conformal estático"],
        ["Cobertura P10–P90 — UTI total", pt(cov7["uti_total"] * 100, 1) + "%", f"Nominal 80% · Conformal {pt(cov_conf7['uti_total'] * 100, 1)}%", "AgACI recupera piso ≥ 80%"],
        ["Cobertura P10–P90 — clínico", pt(cov7["clinico"] * 100, 1) + "%", f"Nominal 80% · Conformal {pt(cov_conf7['clinico'] * 100, 1)}%", "Calibração estável acima de 80%"],
        ["Cobertura P10–P90 — respiratório", pt(cov7["respiratorio"] * 100, 1) + "%", f"Nominal 80% · Conformal {pt(cov_conf7['respiratorio'] * 100, 1)}%", "Calibração estável acima de 80%"],
        ["Pior fold — UTI adulto", pt(worst7["uti_adulto"], 4), "Persistência (1,0000)", "Choque pandêmico de regime em 2020–2021"],
        ["Erro de fase / xcorr_lag — UTI adulto", f"{pt(phase7['uti_adulto'], 2)} sem. (lag {pt(xcorr7['uti_adulto'], 1)})", f"Persistência ({pt(pers_phase['uti_adulto'], 2)} sem.)", "Pico chega atrasado; xcorr_lag = 2,0 semanas"],
        ["Erro de fase / xcorr_lag — clínico", f"{pt(phase7['clinico'], 2)} sem. (lag {pt(xcorr7['clinico'], 1)})", f"Persistência ({pt(pers_phase['clinico'], 2)} sem.)", "Defasagem estrutural da âncora h=2"],
        ["Erro de fase / xcorr_lag — respiratório", f"{pt(phase7['respiratorio'], 2)} sem. (lag {pt(xcorr7['respiratorio'], 1)})", f"Persistência ({pt(pers_phase['respiratorio'], 2)} sem.)", "Requer sinal líder viral (H2/H3)"],
        ["Event MAE (7f) — UTI adulto / clínico / resp.", f"{pt(ev_mae7['uti_adulto'], 1)} / {pt(ev_mae7['clinico'], 1)} / {pt(ev_mae7['respiratorio'], 1)}", "Unidade do alvo", "Erro médio nas semanas de evento extremo"],
        ["ΔR² da mudança — UTI adulto (7f / 6f)", f"{pt(delta7['uti_adulto'], 3)} / {pt(delta6['uti_adulto'], 3)}", "0 = persistência (piso 0,20)", f"Explica ~{pt(delta7['uti_adulto'] * 100, 1)}% da mudança: nowcast calibrado"],
        ["ΔR² da mudança — clínico (7f / 6f)", f"{pt(delta7['clinico'], 3)} / {pt(delta6['clinico'], 3)}", "0 = persistência (piso 0,20)", "Habilidade real em 2019–2024; queda em 2025"],
        ["ΔR² da mudança — respiratório (7f / 6f)", f"{pt(delta7['respiratorio'], 3)} / {pt(delta6['respiratorio'], 3)}", "0 = persistência (piso 0,20)", "Próximo do piso de 0,20"],
        ["Acerto de sinal — UTI adulto", pt(sign7["uti_adulto"] * 100, 1) + "%", "50% = acaso", "Direção da mudança semanal"],
        ["Violações monotônicas (campeão)", str(int(s7[("uti_adulto", CHAMPION)]["monotonic_violations"])), "Esperado: 0", "Coerência física exata (ADR-0001)"],
        ["G1 — VIF máximo (2025)", pt(float(gates25["G1"]["observed_value"]), 2), f"Limite {pt(float(gates25['G1']['threshold']), 2)}", "Colinearidade estrutural de estáticas"],
        ["G3 — razão máxima CNES (2025)", pt(float(gates25["G3"]["observed_value"]) * 100, 1) + "%", f"Limite {pt(float(gates25['G3']['threshold']) * 100, 0)}%", "Subcontagem CNES (2020–2022)"],
        ["G4 — queda de cauda (2024 / 2025)", f"{pt(float(gates24['G4']['observed_value']), 1)}% / {pt(float(gates25['G4']['observed_value']), 1)}%", f"Limite {pt(float(gates25['G4']['threshold']), 1)}%", "2024 WARN (sazonalidade); 2025 FAIL (censura → ≤44)"],
    ]
    metrics_tbl = table(["Métrica", "Valor", "Comparação", "Leitura prática"], metrics_rows, "small")

    f25_rows = [
        [
            TARGET_LABEL[t],
            pt(float(s25[(t, CHAMPION)]["mase_median"]), 4),
            pt(float(s25[(t, CHAMPION)]["mase_pooled"]), 4),
            pt(float(s25[(t, CHAMPION)]["coverage_median"]) * 100, 1) + "%",
            pt(float(s25[(t, CHAMPION)]["delta_r2_median"]), 3),
            pt(float(s25[(t, CHAMPION)]["peak_abs_median"]), 1),
            pt(float(s25[(t, CHAMPION)]["xcorr_lag"]), 1),
            pt(float(s25[(t, CHAMPION)]["event_mae"]), 1),
        ]
        for t in TARGETS_ORDER
        if (t, CHAMPION) in s25
    ]

    f03_24 = data["oof_reports"].get("f03_2024", {})
    f03_25 = data["oof_reports"].get("f03_2025", {})
    f03_note = (
        f"OOF hidrológico F03 causal (<= 2024: {f03_24.get('n_folds', 'n/d')} folds, "
        f"corr={pt(float(f03_24.get('corr_rain_severity', 0.0)), 3)}, "
        f"viol={f03_24.get('autograd_violation_rate', 0.0)}; "
        f"<= 2025: {f03_25.get('n_folds', 'n/d')} folds, "
        f"corr={pt(float(f03_25.get('corr_rain_severity', 0.0)), 3)}, "
        f"viol={f03_25.get('autograd_violation_rate', 0.0)})."
    )

    pandemic = data["pandemic"]
    g4_2025_badge = f"G4 2025 {gates25['G4']['status']} ({pt(g4_obs_pct, 1)}%)"

    # Seções dinâmicas da Onda 2 (F51: H4, H5, H2, H3) e Onda 3 (F52: H7, H8, H6)
    wave2_html = ""
    w2_art = data.get("wave2") or {}
    if w2_art:
        w2_parts: list[str] = [
            "<h3>4.7 Onda 2 (F51): Experimentos pré-registrados (H4, H5, H2 e H3)</h3>",
            "<p>Todos os experimentos da Onda 2 foram executados sobre o baseline saneado "
            "(6 folds 2019–2024 + diagnóstico 2025 ≤44, <code>seed=42</code>, zero leitura de 2026) "
            "com critérios de aceitação congelados antes da execução:</p>",
        ]
        if data["figs"].get("wave2"):
            w2_parts.append(
                f"<figure class='fig'>{b64img(data['figs']['wave2'], 'Onda 2 H4 e H5')}"
                "<figcaption><b>Fig. 10</b> — Onda 2 (F51): à esquerda, <code>H4</code> "
                "(<code>ridge_monotone_agaci</code>) supera <code>gbdt_agaci</code> em respiratório "
                "cruzando ΔR² = 0,20 com 0 violações; à direita, <code>H5</code> reduz o pior fold "
                "em clínico mas falha o gate ΔR² ≥ 0,25 por 0,012.</figcaption></figure>"
            )
        h45 = w2_art.get("h45_6f", {})
        if h45:
            h45_rows: list[list[str]] = []
            for tgt, cand, tag in (
                ("respiratorio", "ridge_monotone_agaci", "H4 (ACEITO desafiante)"),
                ("respiratorio", "gbdt_agaci", "Campeão (ref.)"),
                ("respiratorio", "ridge_pooled", "Legado (inválido)"),
                ("clinico", "bocpd_stacked_agaci", "H5 (Rejeitado ΔR² &lt; 0,25)"),
                ("clinico", "gbdt_agaci", "Campeão (ref.)"),
                ("uti_adulto", "ridge_monotone_agaci", "H4 (perde em UTI)"),
                ("uti_adulto", "bocpd_stacked_agaci", "H5 (worst inalterado)"),
                ("uti_adulto", "gbdt_agaci", "Campeão (ref.)"),
            ):
                rec = h45.get((tgt, cand))
                if rec:
                    h45_rows.append(
                        [
                            TARGET_LABEL[tgt],
                            f"<code>{html.escape(cand)}</code>",
                            pt(float(rec["mase_pooled"]), 4),
                            pt(float(rec["mase_worst"]), 4),
                            pt(float(rec["cov"]) * 100, 1) + "%",
                            pt(float(rec["dr2"]), 4),
                            pt(float(rec["peak"]), 2),
                            str(int(rec["viol"])),
                            tag,
                        ]
                    )
            w2_parts.append(
                table(
                    ["Alvo", "Modelo", "MASE pool", "MASE worst", "Cov. 6f", "ΔR² 6f", "Fase", "Viol.", "Veredito"],
                    h45_rows,
                    "small",
                )
            )
        h2_sum = w2_art.get("h2", {})
        if h2_sum:
            h2_rows = [
                [
                    html.escape(lbl),
                    f"{v['pr_auc_beats_prev_folds']}/{v['n_folds']}",
                    pt(float(v["prevalence_median"]), 4),
                    pt(float(v["pr_auc_median"]), 4),
                    pt(float(v["precision_median"]), 4),
                    pt(float(v["recall_lead_ge_2_median"]), 4),
                    pt(float(v["lead_time_median"]), 1) if v.get("lead_time_median") is not None else "n/a",
                ]
                for key, lbl in (
                    ("h2a_uti_base", "H2a — UTI base (6f, parada <0,35)"),
                    ("h2b_uti_srag", "H2b — UTI + SRAG vintage (4f)"),
                    ("h2c_resp_srag", "H2c — Respiratório + SRAG (4f)"),
                    ("h2d_srag_wave_b19", "H2d — Onda SRAG B19 sem *_final (4f)"),
                )
                if (v := h2_sum.get(key)) is not None
            ]
            w2_parts.append(
                table(
                    ["Cenário H2 (OnsetSurgeDetector)", "PR-AUC&gt;prev", "Prev.", "PR-AUC", "Prec.", "Rec@lead≥2", "Lead (sem.)"],
                    h2_rows,
                    "small",
                )
            )
        h3_list = w2_art.get("h3", [])
        if h3_list:
            h3_rows = [
                [
                    TARGET_LABEL.get(str(r["target"]), str(r["target"])),
                    f"<code>{html.escape(str(r['candidate']))}</code>",
                    f"{pt(float(r['mase_pool_base_21_24']), 4)} → {pt(float(r['mase_pool_srag_21_24']), 4)}",
                    f"{pt(float(r['dr2_base_21_24']), 4)} → {pt(float(r['dr2_srag_21_24']), 4)}",
                    f"{int(r['wins_4'])}/4",
                    f"+{pt(float(r['max_reg_pct']), 2)}%",
                ]
                for r in h3_list
            ]
            w2_parts.append(
                table(
                    ["Alvo H3 (SRAG não-UTI vintage 2021–24)", "Modelo", "MASE pool (base → +SRAG)", "ΔR² (base → +SRAG)", "Vitórias", "Max reg."],
                    h3_rows,
                    "small",
                )
            )
        wave2_html = "".join(w2_parts)

    wave3_html = ""
    w3_art = data.get("wave3") or {}
    if w3_art:
        w3_parts: list[str] = [
            "<h3>4.8 Onda 3 (F52): Dados e governança física (H7, H8 e H6)</h3>",
            "<p>Avaliação condicional com consultas BigQuery parametrizadas dentro do teto "
            "<code>PREVISAO_MAX_BQ_MB = 2000 MB</code> e selo estrito <code>ano &lt;= 2025</code> "
            "(zero leitura de 2026):</p>",
        ]
        if data["figs"].get("wave3"):
            w3_parts.append(
                f"<figure class='fig'>{b64img(data['figs']['wave3'], 'Onda 3 H7 e H8')}"
                "<figcaption><b>Fig. 11</b> — Onda 3 (F52): à esquerda, <code>H7</code> mostra que "
                "habilitações CNES (<code>HB</code>) cortam G3 pela metade mas derrubam ΔR² em UTI; "
                "à direita, <code>H8</code> evidencia que a aceleração fiscal de dezembro gera +30,1% "
                "de sobrestimação no Chain-Ladder em W49–W52.</figcaption></figure>"
            )
        g3_w3 = w3_art.get("h7_g3", {})
        hb6_w3 = w3_art.get("h7_hb_6f", {})
        if g3_w3 and hb6_w3:
            h7_rows = [
                [
                    f"<code>{html.escape(v)}</code>",
                    pt(float(g3_w3[v]["all_10_24"]["max_ratio"]), 4),
                    str(int(g3_w3[v]["all_10_24"]["viol_gt_130"])),
                    f"{pt(float(g3_w3[v]['all_10_24']['zero_cap_pct']), 2)}%",
                    pt(float(hb6_w3[(v, "demand_mean")]["mase_pooled"]), 4),
                    pt(float(hb6_w3[(v, "demand_mean")]["dr2"]), 4),
                    pt(float(hb6_w3[(v, "capacity_median")]["dr2"]), 4),
                ]
                for v in ("cnes_uti_sus_leitos", "cnes_uti_sus_plus_covid_hb", "cnes_uti_sus_max_hb", "cnes_uti_sus_union_hb")
                if v in g3_w3 and (v, "demand_mean") in hb6_w3
            ]
            w3_parts.append(
                table(
                    ["H7 — Denominador CNES (uti_adulto)", "G3 max", "Viol.&gt;1,3", "Cap. zero", "MASE pool (dm)", "ΔR² (dm)", "ΔR² (cap_med)"],
                    h7_rows,
                    "small",
                )
            )
        h8_w3 = w3_art.get("h8", {})
        h8_mw = h8_w3.get("monthly_and_wom_2024", {})
        if h8_mw:
            h8_rows = [
                ["Bruto censurado (ano_cmpt=2024)", "Diárias UTI", pt(float(h8_w3["uti_diarias_raw_censored"]["wmape_pct"]), 2) + "%", pt(float(h8_w3["uti_diarias_raw_censored"]["bias_pct"]), 2) + "%", "—", "—"],
                ["Chain-Ladder semanal direto (H8)", "Diárias UTI", pt(float(h8_w3["uti_diarias_cl_direct_h8"]["wmape_pct"]), 2) + "%", "+" + pt(float(h8_w3["uti_diarias_cl_direct_h8"]["bias_pct"]), 2) + "%", "—", "—"],
                ["Chain-Ladder mensal WoM (F46 adm.)", "Diárias UTI", pt(float(h8_mw["w45_52_uti_adm_wom_f46"]["wmape_pct"]), 2) + "%", pt(float(h8_mw["w45_52_uti_adm_wom_f46"]["bias_pct"]), 2) + "%", "—", "—"],
                ["Chain-Ladder mensal WoM direto (H8)", "Diárias UTI", pt(float(h8_mw["w45_52_uti_wom_cl"]["wmape_pct"]), 2) + "%", "+" + pt(float(h8_mw["w45_52_uti_wom_cl"]["bias_pct"]), 2) + "%", pt(float(h8_mw["w45_48_nov_uti_wom_cl"]["wmape_pct"]), 2) + "%", pt(float(h8_mw["w49_52_dec_uti_wom_cl"]["wmape_pct"]), 2) + "%"],
                ["Chain-Ladder mensal WoM direto (H8)", "Pacientes-dia", pt(float(h8_mw["w45_52_pd_wom_cl"]["wmape_pct"]), 2) + "%", "+" + pt(float(h8_mw["w45_52_pd_wom_cl"]["bias_pct"]), 2) + "%", pt(float(h8_mw["w45_48_nov_pd_wom_cl"]["wmape_pct"]), 2) + "%", pt(float(h8_mw["w49_52_dec_pd_wom_cl"]["wmape_pct"]), 2) + "%"],
            ]
            w3_parts.append(
                table(
                    ["H8 — Método (cauda 2024 W45–W52)", "Unidade", "WMAPE 8s", "Viés 8s", "Nov (W45–48)", "Dez (W49–52)"],
                    h8_rows,
                    "small",
                )
            )
        if w3_art.get("h6"):
            w3_parts.append(
                "<div class='box alert'><b>H6 (Zenodo 16929471 + NOAA GEFS) — Critério de parada disparado:</b> "
                "o dicionário oficial do Zenodo IPH-UFRGS cobre exclusivamente os 3 eventos de set/2023, nov/2023 e "
                "mai/2024 (sem série contínua 2010–2022 para treino causal OOF), e o arquivo <code>NOAA GEFS</code> "
                "sofre quebra estrutural de resolução/física em 2020-09-23 (<code>GEFSv11 → GEFSv12</code>, "
                "com <code>reforecast</code> encerrando em 2020), somado ao oráculo perfeito de chuva futura "
                "em F41 já ter resultado em ganho nulo de ΔR².</div>"
            )
        wave3_html = "".join(w3_parts)

    return f"""<!doctype html>
<html lang="pt-BR"><head><meta charset="utf-8">
<title>Relatório Técnico — Previsão de Leitos {html.escape(version)}</title>
<style>
@page {{ size: A4; margin: 15mm 14mm 18mm 14mm; }}
* {{ box-sizing: border-box; -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
body {{ font-family: "DejaVu Sans", Arial, sans-serif; color: #1b2733; font-size: 9.4pt; line-height: 1.43; margin: 0; }}
h1, h2, h3, h4 {{ color: #08304a; margin: 0 0 6px 0; }}
h2 {{ font-size: 15.5pt; }}
h3 {{ font-size: 11pt; margin-top: 12px; page-break-after: avoid; }}
p {{ margin: 0 0 7px 0; text-align: justify; }}
.cover {{ background: linear-gradient(135deg, #072a40 0%, #0b4a6f 55%, #115e59 100%); color: #fff; padding: 24px 26px 20px; border-radius: 6px; }}
.cover h1 {{ color: #fff; font-size: 22pt; line-height: 1.15; margin-bottom: 8px; }}
.cover .sub {{ color: #cfe6f2; font-size: 10.2pt; }}
.meta {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin-top: 14px; font-size: 8pt; }}
.meta div {{ background: rgba(255,255,255,.12); border-radius: 4px; padding: 7px 9px; }}
.meta b {{ display: block; color: #9fd3e8; font-weight: 600; }}
.banner {{ background: #fff4e5; border-left: 5px solid #d55e00; color: #7a3600; padding: 9px 12px; margin: 12px 0; font-size: 8.6pt; font-weight: 600; }}
.toc {{ columns: 2; font-size: 8.8pt; margin: 8px 0 6px; }}
.toc li {{ margin-bottom: 3px; }}
.kpis {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin: 10px 0 4px; }}
.kpi {{ border: 1px solid #d7e3ec; border-radius: 5px; padding: 8px 10px; background: #fbfdff; page-break-inside: avoid; }}
.kpi-value {{ font-size: 16pt; font-weight: 700; color: #0b4a6f; font-variant-numeric: tabular-nums; }}
.kpi-label {{ font-size: 8.3pt; font-weight: 600; color: #123; }}
.kpi-note {{ font-size: 7.5pt; color: #5a6b7a; }}
.kpi.warn .kpi-value {{ color: #b34700; }}
.kpi.bad .kpi-value {{ color: #a02020; }}
.chapter {{ page-break-before: always; }}
.chapter h2 {{ border-bottom: 3px solid #0b4a6f; padding-bottom: 5px; margin-bottom: 10px; page-break-after: avoid; }}
.chapter .num {{ color: #009e73; }}
.fig {{ page-break-inside: avoid; margin: 9px 0 11px; }}
.fig img {{ width: 100%; border: 1px solid #e2ebf2; border-radius: 4px; }}
.fig figcaption {{ font-size: 8.0pt; color: #4a5a68; margin-top: 4px; }}
table {{ width: 100%; border-collapse: collapse; font-size: 8.0pt; margin: 7px 0 11px; page-break-inside: avoid; }}
th {{ background: #08304a; color: #fff; text-align: left; padding: 4px 6px; font-weight: 600; }}
td {{ padding: 4px 6px; border-bottom: 1px solid #e3ebf1; vertical-align: top; }}
tbody tr:nth-child(even) {{ background: #f7fafc; }}
td:last-child, th:last-child {{ font-variant-numeric: tabular-nums; }}
table.small {{ font-size: 7.3pt; }}
code {{ background: #eef3f7; padding: 1px 3px; border-radius: 3px; font-size: 7.2pt; }}
.model-card {{ border: 1px solid #dbe6ee; border-left: 4px solid #0072b2; border-radius: 4px; padding: 7px 10px; margin: 6px 0; page-break-inside: avoid; }}
.model-card h4 {{ font-size: 9.4pt; }}
.model-card p {{ font-size: 8.2pt; margin-bottom: 3px; }}
.box {{ border-radius: 5px; padding: 8px 11px; margin: 9px 0; page-break-inside: avoid; font-size: 8.4pt; }}
.box.alert {{ background: #fff4e5; border-left: 4px solid #d55e00; }}
.box.insight {{ background: #e8f2fb; border-left: 4px solid #0072b2; }}
.box.ok {{ background: #e7f6ef; border-left: 4px solid #009e73; }}
dl {{ font-size: 8.3pt; }}
dt {{ font-weight: 700; color: #08304a; margin-top: 4px; }}
dd {{ margin: 1px 0 0 0; color: #33424f; }}
.flow {{ display: grid; grid-template-columns: repeat(6, 1fr); gap: 6px; margin: 9px 0; }}
.flow div {{ background: #eef4f8; border-top: 3px solid #0b4a6f; border-radius: 4px; padding: 6px; font-size: 7.4pt; text-align: center; }}
.badge {{ display: inline-block; background: #e7f6ef; color: #00664a; border: 1px solid #b7e0cd; border-radius: 10px; padding: 2px 8px; font-size: 7.3pt; margin: 2px; }}
.badge.bad {{ background: #fdecec; color: #8a1c1c; border-color: #efb9b9; }}
ul {{ margin: 4px 0 8px 16px; padding: 0; }}
li {{ margin-bottom: 3px; }}
</style></head><body>

<div class="cover">
  <div class="sub">Pesquisa aberta · Rio Grande do Sul · V1 · Baseline saneado ({html.escape(run_id)})</div>
  <h1>Previsão de Leitos em Hospitais-Escola sob Risco de Enchentes</h1>
  <div class="sub">Relatório Técnico-Científico de Resultados e Métodos — {html.escape(version)} · {html.escape(today)}</div>
  <div class="sub" style="margin-top:6px">Campeão: <b>{CHAMPION}</b> — GBDT location-scale monotônico (P50) + AgACI adaptativo (intervalos)</div>
  <div class="meta">
    <div><b>Commit</b>{html.escape(sha)}</div>
    <div><b>Testes</b>{html.escape(verif['pytest_passed'])} passando · {html.escape(verif['coverage_pct'])}% cobertura</div>
    <div><b>Holdout</b>2026 lacrado · 2025 provisório (≤44)</div>
    <div><b>Escopo</b>30 regiões · 2010–2025 (≤44)</div>
  </div>
</div>

<div class="banner">Fronteira clínica e privacidade: <b>Not for patient care or live clinical use.</b>
Artefatos exclusivamente de pesquisa e avaliação metodológica. LGPD: zero PII; {LGPD_BANNER_TEXT}</div>

<h3>Sumário estrutural</h3>
<ol class="toc">
  <li>Introdução conceitual: modelos, métodos e siglas</li>
  <li>Significado estatístico e demonstração visual das métricas</li>
  <li>Origem e rastreabilidade das bases de dados</li>
  <li>Resultados ex-ante vs. observado, contrafactuais e auditorias</li>
  <li>Arquitetura, decisões irreversíveis (ADRs) e stack</li>
  <li>Limitações, contornos e agenda pós-baseline (Ondas 2 e 3)</li>
</ol>

<h3>Indicadores executivos ({html.escape(run_id)} · 7 folds 2019–2025 ≤44)</h3>
<div class="kpis">
  {kpi(pt(mase7["uti_adulto"], 4), "MASE — UTI adulto", f"pooled {pt(mase_p7['uti_adulto'], 4)} · 6-fold {pt(mase6['uti_adulto'], 4)}")}
  {kpi(pt(mase7["respiratorio"], 4), "MASE — respiratório", f"{resp_gain_pct:.1f}% menos erro que persistir".replace(".", ","))}
  {kpi(pt(cov7["uti_adulto"] * 100, 1) + "%", "Cobertura P10–P90 (UTI)", f"nominal 80% · AgACI (6f {pt(cov6['uti_adulto'] * 100, 1)}%)")}
  {kpi(pt(delta7["uti_adulto"], 3), "ΔR² da mudança (UTI)", f"6-fold {pt(delta6['uti_adulto'], 3)} · 0 = só repete âncora", "warn")}
  {kpi(pt(phase7["uti_adulto"], 1) + " sem.", "Erro de fase (UTI)", f"xcorr_lag {pt(xcorr7['uti_adulto'], 1)} sem.", "warn")}
  {kpi(hyg_kpi_val, "Higiene G1/G3/G4 (2025)", f"G4 2025 = {pt(g4_obs_pct, 1)}% (≤44)", "bad")}
</div>

<!-- CAPÍTULO 1 -->
<div class="chapter">
<h2><span class="num">1.</span> Introdução conceitual: modelos, métodos e siglas</h2>
<p>O sistema estima, com duas semanas de antecedência (<code>h=2</code>), a ocupação de leitos
(UTI adulto, UTI total, clínico e respiratório) em 30 regiões de saúde do Rio Grande do Sul, a
partir de chuva a montante, índices hidrológicos <code>F03</code> causais, exposição a aterros e
teleconexões climáticas. O objetivo é exclusivamente <b>pesquisa metodológica</b>: medir
honestamente o que é previsível e o que não é sob enchentes e choques epidêmicos.</p>

<h3>1.1 Cartões de modelos</h3>
{model_cards}

<h3>1.2 Enciclopédia conceitual</h3>
<dl>{encyclo_html}</dl>

<div class="box insight"><b>Por que separar P50 e intervalos no campeão?</b> O
<code>QuantileGBDTForecaster</code> entrega a trajetória pontual (<code>P50</code>) com
monotonicidade exata em <code>loss='squared_error'</code>; o <code>AgACI</code> recalibra apenas
a <b>largura</b> da banda online (<code>h=2</code>). Isso permite comparar acurácia (MASE) e
calibração (cobertura) sem confundir uma com a outra.</div>
</div>

<!-- CAPÍTULO 2 -->
<div class="chapter">
<h2><span class="num">2.</span> Significado estatístico e demonstração visual</h2>
<p>A régua oficial de origem móvel em <code>{html.escape(run_id)}</code> utiliza <b>7 folds
(2019–2025)</b>: em cada fold <i>y</i>, o treino termina em <code>y−2</code>, a calibração ocorre
em <code>y−1</code> e a avaliação ocorre em <code>y</code>. Conforme a Emenda <b>ADR-0011 (Opção A)</b>,
<b>2026 é o holdout lacrado</b> e <b>2025</b> é reportado como avaliação provisória truncada em
<code>semana_epi &lt;= 44</code> devido à censura à direita (<code>G4 = {pt(g4_obs_pct, 1)}%</code>),
reportando-se separadamente tanto o consolidado <b>6-fold histórico (2019–2024)</b> quanto o
<b>7-fold oficial (2019–2025 ≤44)</b>.</p>

<figure class="fig">{b64img(data['figs']['mase'], 'MASE por alvo')}
<figcaption><b>Fig. 1</b> — MASE mediano e pooled do campeão <code>{CHAMPION}</code> contra a
persistência (1,000) em 7 folds (2019–2025 ≤44). Em UTI adulto o ganho mediano é de
{pt(uti_gain_pct, 1)}% ({pt(mase7['uti_adulto'], 4)}); em clínico {pt(cli_gain_pct, 1)}%
({pt(mase7['clinico'], 4)}); e em respiratório {pt(resp_gain_pct, 1)}%
({pt(mase7['respiratorio'], 4)}).</figcaption></figure>

<figure class="fig">{b64img(data['figs']['coverage'], 'Cobertura empírica')}
<figcaption><b>Fig. 2</b> — Cobertura P10–P90 de <code>{CHAMPION}</code> vs.
<code>gbdt_conformal</code> contra o nominal de 80% (7 folds). O AgACI alcança
{pt(cov7['uti_adulto'] * 100, 1)}% (UTI adulto), {pt(cov7['uti_total'] * 100, 1)}% (UTI total),
{pt(cov7['clinico'] * 100, 1)}% (clínico) e {pt(cov7['respiratorio'] * 100, 1)}% (respiratório),
superando o conformal estático em todos os alvos (base da promoção em ADR-0012).</figcaption></figure>

<figure class="fig">{b64img(data['figs']['folds'], 'MASE por fold')}
<figcaption><b>Fig. 3</b> — Estabilidade fold a fold (<code>mase_pooled</code>). As folds pandêmicas
(2020–2021) extrapolam um choque de {pt(pandemic['ratio_2021'], 2)}× sobre 2019 a partir de treino
pré-pandêmico; a partir de 2022, quando o histórico incorpora 2020–2021, o erro retorna para baixo
de 1,00. O ponto de 2025* reflete semanas ≤44.</figcaption></figure>

<figure class="fig">{b64img(data['figs']['per_year'], 'Heatmap F47 por ano')}
<figcaption><b>Fig. 4</b> — Diagnóstico F47 ano a ano (<code>backtest_per_year.csv</code>). Uso
estritamente diagnóstico: evidencia a heterogeneidade de regime em 2020–2021 e a competitividade do
<code>ridge_pooled</code> em respiratório (apesar de violações monotônicas não nulas), motivando o
pré-registro de <code>H4</code> na Onda 2.</figcaption></figure>

<figure class="fig">{b64img(data['figs']['skill'], 'Nível vs mudança')}
<figcaption><b>Fig. 9</b> — Fronteira entre <i>nowcast</i> e previsão (MASE vs. ΔR²). UTI adulto
({pt(delta7['uti_adulto'], 3)}) e UTI total ({pt(delta7['uti_total'], 3)}) ficam abaixo do piso de
0,20 de habilidade sobre a mudança semanal, confirmando natureza de <b>nowcast calibrado</b>;
respiratório ({pt(delta7['respiratorio'], 3)}) e clínico 6-fold ({pt(delta6['clinico'], 3)}) exibem
sinal mais forte na mudança.</figcaption></figure>

{metrics_tbl}

<div class="box alert"><b>Leitura honesta:</b> o ganho sobre a persistência é real, porém modesto
({pt(uti_gain_pct, 1)}%–{pt(resp_gain_pct, 1)}% no MASE mediano 7-fold), e em UTI adulto o modelo explica
apenas {pt(delta7['uti_adulto'] * 100, 1)}% da mudança (<code>ΔR² = {pt(delta7['uti_adulto'], 3)}</code>
em 7 folds; <code>{pt(delta6['uti_adulto'], 3)}</code> em 6 folds). O gargalo principal permanece o
<b>erro de fase</b> ({pt(phase7['uti_adulto'], 1)} semanas em UTI adulto, com
<code>xcorr_lag = {pt(xcorr7['uti_adulto'], 1)}</code> sem.).</div>

<h3>2.1 Régua de origem móvel, pré-registro e determinismo</h3>
<p>Cada fold <i>y</i> é construída com <b>treino ≤ y−2</b>, <b>calibração = y−1</b> e
<b>avaliação = y</b>, sem vazamento de capacidade futura (<code>attach_capacity(..., train_end_year=y-2)</code>)
e sem recalcular limiares de regime sobre <code>eval_df</code>. O holdout oficial é <b>2026
(lacrado)</b>; <b>2025</b> é avaliação provisória (<code>semana_epi &lt;= 44</code>). O determinismo é
garantido por <code>seed = {manifest.get('seed', 42)}</code> propagada a todos os estimadores no
registro e ao bootstrap por cluster de bacia (<code>n_boot = {manifest.get('n_boot', 50)}</code>).</p>

<h3>2.2 Definição das métricas</h3>
{table(["Métrica", "Definição", "Leitura"], [
    ["MASE / MASE pooled", "MAE do modelo ÷ MAE da persistência (mediana por região ou razão global)", "&lt;1 = ganho; 1 = empate; &gt;1 = pior"],
    ["MAE / Event MAE", "Erro absoluto médio global e nas semanas de choque/evento extremo", "Quanto menor, melhor"],
    ["Pinball loss", "Perda assimétrica usada para auditar quantis P10/P50/P90/P95", "Avalia calibração de cauda"],
    ["Cobertura P10–P90", "Fração de observações dentro da banda", "Nominal 80%; &lt;80% = banda estreita"],
    ["ΔR² (mudança)", "1 − SSE(d_real − d_pred) ÷ SSE(d_real), com d = valor − y_origin", "0 = só repete a âncora; &gt;0 = prevê a mudança"],
    ["Acerto de sinal", "Fração de semanas com o sinal da mudança correto", "50% = acaso"],
    ["Erro de fase / xcorr_lag", "|semana do pico previsto − observado| e lag de máxima correlação cruzada", "Quanto menor, melhor"],
    ["Violações monotônicas", "Quedas do P50 quando o choque hidrológico aumenta", "Deve ser 0 (ADR-0001)"],
], "small")}

<h3>2.3 Gates de higiene (G1–G8) e verificação mecânica</h3>
<p>Os limiares são os implementados em <code>src/previsao_leitos/audit/data_hygiene.py</code>.
Os resultados abaixo refletem diretamente <code>rs_v3_2024.json</code> e <code>rs_v3_2025.json</code>:</p>
{hyg_target_tbl}

<table class="small"><thead><tr><th>Verificação</th><th>Comando</th><th>Resultado</th></tr></thead><tbody>
<tr><td>Lint</td><td><code>uv run ruff check src tests scripts</code></td><td>{html.escape(verif['ruff_status'])}</td></tr>
<tr><td>Tipagem</td><td><code>uv run mypy src</code></td><td>{html.escape(verif['mypy_status'])} ({html.escape(verif['mypy_files'])} arquivos)</td></tr>
<tr><td>Testes</td><td><code>uv run pytest -m "not bigquery" --cov=src/previsao_leitos --cov-fail-under=80</code></td><td><b>{html.escape(verif['pytest_passed'])} passed</b> ({html.escape(verif['pytest_deselected'])} deselected)</td></tr>
<tr><td>Cobertura</td><td><code>pytest-cov</code> (branch + line em <code>src/</code>)</td><td><b>{html.escape(verif['coverage_pct'])}%</b> (piso 80%)</td></tr>
<tr><td>Piso do projeto</td><td><code>uv run python scripts/check_constraints.py src tests</code></td><td>{html.escape(verif['constraints_status'])} ({html.escape(verif['constraints_files'])} arquivos)</td></tr>
<tr><td>Dependências</td><td><code>uv run pip-audit</code></td><td>{html.escape(verif['pip_audit_status'])}</td></tr>
</tbody></table>
<p>Todo run grava <code>run_manifest.json</code> com git SHA (<code>{html.escape(str(manifest.get('git_sha', sha)))}</code>),
SHA-256 do painel, seed, modelos, folds, <code>eval_max_week</code> e status do G4.</p>
</div>

<!-- CAPÍTULO 3 -->
<div class="chapter">
<h2><span class="num">3.</span> Origem e rastreabilidade das bases</h2>
<p>Todo número deste relatório deriva de artefatos imutáveis e versionados em disco, com separação
estrita entre o painel histórico (<code>rs_modeling_panel_v3.parquet</code>, <code>ano_epi &lt;= 2024</code>)
e o painel de transição 2025 (<code>rs_modeling_panel_v3_2025.parquet</code>, <code>ano_epi &lt;= 2025</code>),
sem jamais ler arquivos ou linhas de 2026. {html.escape(f03_note)}</p>

<h3>3.1 Inventário em disco (maiores artefatos Parquet — zero PII, zero 2026)</h3>
{table(["Arquivo", "Linhas", "Colunas", "Nulos totais", "MB", "Conformidade LGPD"], inv_rows, "small")}

<h3>3.2 Catálogo de fontes</h3>
{src_tbl}

<div class="box insight"><b>Rastreabilidade e LGPD (ADR-0005 Opção B):</b> os microdados brutos
<code>INFLUD*.parquet</code> foram integralmente removidos após a geração dos agregados regionais
SIVEP-Gripe (<code>srag_uti_region_week.parquet</code> e <code>srag_non_uti_region_week_vintage.parquet</code>)
com calendário ISO consistente e supressão <code>n &lt; 5</code>. As séries semanais de demanda nos
painéis internos preservam contagens exatas para integridade estatística, enquanto toda saída
publicada aplica supressão <code>n &lt; 5</code>.</div>
</div>

<!-- CAPÍTULO 4 -->
<div class="chapter">
<h2><span class="num">4.</span> Resultados ex-ante vs. observado, contrafactuais e auditorias</h2>
<p>A unidade operacional é <b>leitos ocupados por dia</b> (diárias semanais ÷ 7 pela Lei de Little),
comparada diretamente à capacidade real SUS CNES. As trajetórias abaixo são previsões genuinamente
<i>ex-ante</i> (<code>h=2</code>) extraídas de <code>{html.escape(run_id)}/predictions.parquet</code>.</p>

<figure class="fig">{b64img(data['figs']['trajectory'], 'Previsto vs observado vs BSTS 2024')}
<figcaption><b>Fig. 5</b> — Regiões-âncora em 2024: previsto P50 com banda P10–P90, observado SIH,
contrafactual pré-choque <code>BSTS</code> (sem enchente) e capacidade SUS CNES.</figcaption></figure>

{''.join(anchor_blocks)}

<h3>4.2 Ranking estadual na janela da enchente (2024 W15–24 vs. base W1–14)</h3>
{rank_tbl}

<h3>4.3 Onda 2 (Leptospirose), demanda respiratória e SRAG não-UTI vintage (2024 W15–28)</h3>
<p>Contagens publicadas abaixo respeitam a fronteira LGPD <code>n &lt; 5</code> (células entre 1 e 4
exibidas como <code>&lt;5 (sup.)</code>). O agregado <code>srag_non_uti_region_week_vintage.parquet</code>
preserva o corte retroativo <code>DT_DIGITA &lt;= t₀</code> para os experimentos <code>H2/H3</code> da Onda 2.</p>
{w2_tbl}

<h3>4.4 Simulações contrafactuais (BSTS + SimPy h=2 vs. h=0) e catraca Champion–Challenger</h3>
{sim_tbl}
<p>Comparativo consolidado 6-fold histórico (<code>2019–2024</code>) vs. 7-fold oficial (<code>2019–2025 ≤44</code>):</p>
{comp_tbl}

<h3>4.5 Higiene e coerência física (2024 vs. 2025)</h3>
<figure class="fig">{b64img(data['figs']['hygiene'], 'Scorecard de higiene')}
<figcaption><b>Fig. 7</b> — Distância de G1, G3 e G4 ao limite FAIL. Apenas G3 reflete dívida de
cadastro CNES; G1 é colinearidade estrutural de estáticas e G4 em 2025 ({pt(float(gates25['G4']['observed_value']), 1)}%) motiva o
truncamento em semana ≤44.</figcaption></figure>

<figure class="fig">{b64img(data['figs']['capacity'], 'Violações de capacidade')}
<figcaption><b>Fig. 6</b> — Semanas-região com ocupação &gt; 130% da capacidade CNES computadas
dinamicamente sobre <code>rs_modeling_panel_v3_2025.parquet</code> (2020–2024 completos e 2025* ≤44).</figcaption></figure>

<figure class="fig">{b64img(data['figs']['phase'], 'Erro de fase e xcorr_lag')}
<figcaption><b>Fig. 8</b> — Erro de fase do pico (<code>peak_abs_median</code>) e defasagem de
correlação cruzada (<code>xcorr_lag</code>). Antecipar o pico requer indicador líder viral ou detector
de aceleração (Onda 2).</figcaption></figure>

<h3>4.6 Avaliação 2025 provisória (semana ≤ 44)</h3>
<p>Com <code>G4 = {pt(g4_obs_pct, 1)}%</code> (&gt; 10%), a avaliação de 2025 permanece <b>provisória</b>
com corte programático exclusivo em <code>semana_epi &lt;= 44</code> (sem truncar 2019–2024):</p>
{table(["Alvo", "MASE med.", "MASE pooled", "Cobertura", "ΔR²", "Fase (sem.)", "xcorr_lag", "Event MAE"], f25_rows, "small")}

<div class="box insight"><b>Diagnóstico da pandemia:</b> a ocupação estadual de UTI em 2020 foi
{pt(pandemic['ratio_2020'], 2)}× e em 2021 atingiu {pt(pandemic['ratio_2021'], 2)}× o nível de 2019
(mediana regional {pt(pandemic['median_region_2021'], 2)}×). O <code>AgACI</code> elevou a
cobertura 6-fold em relação ao conformal estático em todos os alvos (ex.: UTI adulto
{pt(float(s6[('uti_adulto', 'gbdt_conformal')]['coverage_median']) * 100, 1)}% → {pt(cov6['uti_adulto'] * 100, 1)}%).</div>
{wave2_html}
{wave3_html}
</div>

<!-- CAPÍTULO 5 -->
<div class="chapter">
<h2><span class="num">5.</span> Arquitetura, ADRs e stack</h2>
<div class="flow">
  <div>Ingestão<br><small>SIH, CNES, IBGE</small></div>
  <div>Física/ENSO<br><small>chuva, API, ONI</small></div>
  <div>Hidrologia<br><small>F03 OOF causal</small></div>
  <div>Demanda<br><small>GBDT + AgACI</small></div>
  <div>Prontidão<br><small>SimPy, Pareto</small></div>
  <div>Auditoria<br><small>régua, gates, PDF</small></div>
</div>

<h3>5.1 Decisões arquiteturais ({len(data['adrs'])} ADRs)</h3>
{adr_tbl}

<h3>5.2 Stack e verificação mecânica</h3>
{stack_tbl}
<p><span class="badge">ruff: {html.escape(verif['ruff_status'])} ✓</span>
<span class="badge">mypy: {html.escape(verif['mypy_status'])} ({html.escape(verif['mypy_files'])}) ✓</span>
<span class="badge">{html.escape(verif['pytest_passed'])} testes ✓</span>
<span class="badge">cobertura {html.escape(verif['coverage_pct'])}% ✓</span>
<span class="badge">{html.escape(verif['pip_audit_status'])} ✓</span>
<span class="badge bad">G1 {gates25['G1']['status']}</span>
<span class="badge bad">G3 {gates25['G3']['status']}</span>
<span class="badge bad">{html.escape(g4_2025_badge)}</span></p>
</div>

<!-- CAPÍTULO 6 -->
<div class="chapter">
<h2><span class="num">6.</span> Limitações, contornos e agenda pós-baseline</h2>
<p>Esta seção consolida o que a régua já rejeitou, o estado das pendências de dados e as hipóteses
pré-registradas para as Ondas 2 e 3 sem prometer desempenho além do que os dados sustentam.</p>

<h3>6.1 Limitações e contornos</h3>
{lim_tbl}

<div class="box insight"><b>Gate secundário ΔR² (0,20):</b> um challenger que vence apenas no MASE
sem atingir <code>ΔR² &gt;= 0,20</code> (e sem superar o campeão nesse eixo) não é promovido como
modelo preditivo de mudança. O campeão atual (<code>{CHAMPION}</code>, ΔR² UTI =
{pt(delta7['uti_adulto'], 3)}) é classificado explicitamente como <b>nowcast calibrado</b>.</div>

<h3>6.2 Experimentos rejeitados (trilha de auditoria)</h3>
{rej_tbl}

<h3>6.3 Pendências de acesso e evolução de bases</h3>
{pend_tbl}

<h3>6.4 Novos métodos e hipóteses pré-registradas (Ondas 2 e 3 / V2)</h3>
{new_cards}

<div class="box ok"><b>Conclusão geral:</b> concluídas integralmente as <b>Ondas 1, 2 e 3</b>
(<code>v20_clean_baseline</code>, <code>F48–F52</code>), o projeto V1 RS encerra o ciclo sem vazamentos
(<code>M1–M12</code>, <code>D1–D5</code>), com holdout <b>2026 lacrado</b>, 2025 provisório truncado em
<code>semana &lt;= 44</code> (reforçado por <code>H8</code>) e conformidade LGPD estrita (<code>ADR-0005</code>
Opção B). O campeão unificado <b>{CHAMPION}</b> (<code>ADR-0012</code>) entrega <b>nowcast calibrado de duas
semanas</b> com cobertura ≥ 80% nos 4 alvos e 0 violações monotônicas, complementado pelo desafiante
especializado <code>ridge_monotone_agaci</code> (<code>H4</code>) em respiratório — exclusivamente para
pesquisa metodológica, jamais para decisão clínica ou operacional ao vivo.</div>

<p style="margin-top:12px;font-size:7.8pt;color:#5a6b7a">Reprodutibilidade:
<code>uv run --no-sync --with pypdf --with reportlab python scripts/build_relatorio_tecnico.py</code> ·
run <code>{html.escape(str(data['run_dir_rel']))}</code> · higiene 2024/2025 em
<code>reports/hygiene/rs_v3_{{2024,2025}}.json</code>.</p>
</div>

</body></html>"""


# --------------------------------------------------------------------------- #
# Render & CLI
# --------------------------------------------------------------------------- #
def render_pdf(html_path: Path, pdf_path: Path) -> None:
    subprocess.run(
        [
            "chromium",
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--no-pdf-header-footer",
            "--virtual-time-budget=20000",
            f"--print-to-pdf={pdf_path}",
            html_path.as_uri(),
        ],
        check=True,
        capture_output=True,
    )


def stamp_footer(pdf_path: Path, version: str) -> None:
    try:
        from pypdf import PdfReader, PdfWriter
        from reportlab.lib.pagesizes import A4
        from reportlab.pdfgen import canvas
    except Exception as exc:  # pragma: no cover
        print(f"[aviso] numeração de páginas indisponível: {exc}")
        return

    writer = PdfWriter(clone_from=str(pdf_path))
    total = len(writer.pages)
    for i, page in enumerate(writer.pages, start=1):
        buf = io.BytesIO()
        c = canvas.Canvas(buf, pagesize=A4)
        c.setFont("Helvetica", 6.8)
        c.setFillColorRGB(0.35, 0.42, 0.5)
        c.drawString(40, 22, f"Previsão de Leitos — Relatório Técnico {version}")
        c.drawCentredString(A4[0] / 2, 22, f"Página {i} de {total}")
        c.setFillColorRGB(0.65, 0.2, 0.0)
        c.drawRightString(A4[0] - 40, 22, "Not for patient care or live clinical use")
        c.save()
        buf.seek(0)
        overlay = PdfReader(buf).pages[0]
        page.merge_page(overlay)
    with pdf_path.open("wb") as fh:
        writer.write(fh)


def _load_state_ranking(panel_2024: pl.DataFrame) -> list[dict[str, Any]]:
    clean = filter_provisional_panel(panel_2024)
    w_base = (
        clean.filter((pl.col("ano_epi") == 2024) & (pl.col("semana_epi").is_between(1, 14)))
        .group_by("nome_regiao_saude")
        .agg((pl.col("uti_adulto_diarias").mean() / 7.0).alias("base_beds"))
        .filter(pl.col("base_beds") > 0.0)
    )
    w_flood = (
        clean.filter((pl.col("ano_epi") == 2024) & (pl.col("semana_epi").is_between(15, 24)))
        .group_by("nome_regiao_saude")
        .agg(
            (pl.col("uti_adulto_diarias").mean() / 7.0).alias("flood_beds"),
            pl.col("chuva_montante_multihop").sum().alias("rain_sum"),
        )
    )
    rank = (
        w_flood.join(w_base, on="nome_regiao_saude", how="inner")
        .with_columns(
            (100.0 * (pl.col("flood_beds") - pl.col("base_beds")) / pl.col("base_beds")).alias(
                "delta_pct"
            )
        )
        .sort("delta_pct", descending=True)
        .head(8)
    )
    return list(rank.iter_rows(named=True))


def _load_wave2_rows(panel_2024: pl.DataFrame, srag_vintage_path: Path) -> list[dict[str, Any]]:
    clean = filter_provisional_panel(panel_2024)
    w2 = (
        clean.filter((pl.col("ano_epi") == 2024) & (pl.col("semana_epi").is_between(15, 28)))
        .group_by("semana_epi")
        .agg(
            pl.col("leptospirose_internacoes").sum().alias("lepto"),
            pl.col("respiratorio_pacientes_dia").sum().alias("resp_pd"),
            pl.col("chuva_montante_multihop").mean().alias("rain_mean"),
        )
        .sort("semana_epi")
    )
    if srag_vintage_path.exists():
        assert_no_2026_path(srag_vintage_path)
        srag = pl.read_parquet(srag_vintage_path)
        assert_no_2026_frame(srag, context="srag_non_uti_region_week_vintage.parquet")
        s24 = (
            srag.filter((pl.col("ano_epi") == 2024) & (pl.col("semana_epi").is_between(15, 28)))
            .group_by("semana_epi")
            .agg(pl.col("srag_non_uti_final").sum().alias("srag_non_uti"))
        )
        w2 = w2.join(s24, on="semana_epi", how="left").sort("semana_epi")
    else:
        w2 = w2.with_columns(pl.lit(0).alias("srag_non_uti"))
    return list(w2.iter_rows(named=True))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gera Relatório Técnico-Científico PDF.")
    parser.add_argument("--run-dir", type=Path, default=Path("reports/runs/v20_clean_baseline"))
    parser.add_argument(
        "--panel-2024", type=Path, default=Path("data/processed/rs_modeling_panel_v3.parquet")
    )
    parser.add_argument(
        "--panel-2025", type=Path, default=Path("data/processed/rs_modeling_panel_v3_2025.parquet")
    )
    parser.add_argument(
        "--hygiene-2024", type=Path, default=Path("reports/hygiene/rs_v3_2024.json")
    )
    parser.add_argument(
        "--hygiene-2025", type=Path, default=Path("reports/hygiene/rs_v3_2025.json")
    )
    parser.add_argument("--audit-dir", type=Path, default=Path("reports/audit"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--html-out", type=Path, default=Path("reports/relatorios"))
    parser.add_argument("--version", type=str, default=None)
    parser.add_argument("--skip-pdf", action="store_true")
    return parser.parse_args(argv)


def _resolve(root: Path, path: Path) -> Path:
    return path if path.is_absolute() else root / path


def main(argv: Sequence[str] | None = None, *, root: Path = ROOT) -> int:
    from previsao_leitos.audit.pending_items import PENDING_ITEMS

    args = parse_args(argv)
    raw_ver = args.version or read_project_version(root)
    version = raw_ver if raw_ver.startswith("v") else f"v{raw_ver}"

    run_dir = _resolve(root, args.run_dir)
    panel_2024_path = _resolve(root, args.panel_2024)
    panel_2025_path = _resolve(root, args.panel_2025)
    hyg24_path = _resolve(root, args.hygiene_2024)
    hyg25_path = _resolve(root, args.hygiene_2025)
    audit_dir = _resolve(root, args.audit_dir)
    out_dir_rel = args.output_dir or Path(f"docs/RELEASES/{version}-relatorio-tecnico")
    out_dir = _resolve(root, out_dir_rel)
    fig_dir = out_dir / "figures"
    html_out = _resolve(root, args.html_out)

    for p in (panel_2024_path, panel_2025_path, run_dir):
        assert_no_2026_path(p)

    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    _style()

    summary = load_summary(run_dir)
    folds = load_folds(run_dir)
    per_year = load_per_year(run_dir)
    manifest = load_run_manifest(run_dir)
    hygiene_2024 = load_hygiene(hyg24_path)
    hygiene_2025 = load_hygiene(hyg25_path)
    verification = load_verification_metrics(audit_dir)
    wave2_art = load_wave2_artifacts(root)
    wave3_art = load_wave3_artifacts(root)

    panel_2024 = filter_provisional_panel(pl.read_parquet(panel_2024_path))
    panel_2025 = filter_provisional_panel(pl.read_parquet(panel_2025_path), max_2025_week=44)
    preds = load_predictions_2024(run_dir)
    anchors = anchor_entities(preds)

    cf_df, sim_rows = compute_counterfactuals_2024(
        panel_2024, preds, anchors, seed=int(manifest.get("seed", 42))
    )
    cap_rows = compute_capacity_contradictions(panel_2025)

    figs: dict[str, Any] = {
        "mase": fig_mase(summary, fig_dir),
        "coverage": fig_coverage(summary, fig_dir),
        "folds": fig_folds(folds, fig_dir),
        "per_year": fig_per_year_heatmap(per_year, fig_dir),
        "trajectory": fig_trajectory(preds, panel_2024, cf_df, fig_dir),
        "capacity": fig_capacity(cap_rows, fig_dir),
        "hygiene": fig_hygiene(hygiene_2024, hygiene_2025, fig_dir),
        "phase": fig_phase(summary, fig_dir),
        "skill": fig_delta_skill(summary, fig_dir),
        "wave2": fig_wave2(wave2_art, fig_dir),
        "wave3": fig_wave3(wave3_art, fig_dir),
    }

    gen_date = str(manifest.get("generated_at_utc", ""))[:10] or date.today().isoformat()
    srag_vintage_path = root / "data/processed/srag_non_uti_region_week_vintage.parquet"
    run_dir_rel = run_dir.relative_to(root) if run_dir.is_relative_to(root) else run_dir

    data: dict[str, Any] = {
        "version": version,
        "today": gen_date,
        "run_id": manifest.get("run_id", run_dir.name),
        "run_dir_rel": run_dir_rel,
        "manifest": manifest,
        "summary": summary,
        "summary_6fold": summarize_folds_subset(folds, max_eval_year=2024),
        "summary_2025": summarize_folds_subset(folds, exact_eval_year=2025),
        "hygiene_2024": hygiene_2024,
        "hygiene_2025": hygiene_2025,
        "verification": verification,
        "oof_reports": load_oof_reports(root),
        "preds": preds,
        "panel": panel_2024,
        "cf_df": cf_df,
        "sim_rows": sim_rows,
        "state_ranking": _load_state_ranking(panel_2024),
        "wave2_rows": _load_wave2_rows(panel_2024, srag_vintage_path),
        "wave2": wave2_art,
        "wave3": wave3_art,
        "pandemic": compute_pandemic_stats(panel_2024),
        "inventory": inventory(root),
        "adrs": adr_rows(root),
        "pending": PENDING_ITEMS,
        "figs": figs,
        "sha": _git_sha(root) or manifest.get("git_sha", ""),
    }

    html_text = build_html(data)
    validate_generated_html(html_text)

    html_out.mkdir(parents=True, exist_ok=True)
    html_path = html_out / "relatorio_tecnico.html"
    pdf_path = out_dir / f"Relatorio_Tecnico_Previsao_de_Leitos_{version.replace('.', '_')}.pdf"
    html_path.write_text(html_text, encoding="utf-8")

    if not args.skip_pdf:
        render_pdf(html_path, pdf_path)
        stamp_footer(pdf_path, version)
        size_kb = pdf_path.stat().st_size / 1024
        print(f"PDF : {pdf_path} ({size_kb:.0f} KB)")

    print(f"HTML: {html_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
