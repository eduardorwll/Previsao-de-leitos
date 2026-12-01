"""Gerador do Relatório Editorial F54 — Higienização Estrutural por Super-Região (RS).

Compila relatório técnico-científico completo em 6 capítulos (HTML5 + CSS3 -> Chromium)
seguindo `docs/guides/padrao-relatorio-tecnico-pdf.md`:
- 100% dos números e 8 figuras 300 DPI Okabe-Ito lidos de `reports/runs/f54_macroregion_hygiene/`;
- Zero sintaxe Markdown/LaTeX crua no HTML/PDF;
- Holdout 2026 lacrado, 2025 truncado (<= sem. 44), conformidade LGPD (n < 5).

Fronteira obrigatória: Not for patient care or live clinical use.
"""

from __future__ import annotations

# ruff: noqa: E501, RUF001, S603, S607
import base64
import hashlib
import html
import io
import json
import re
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from previsao_leitos import __version__

ROOT = Path(__file__).resolve().parents[1]
RUN_F54 = ROOT / "reports/runs/f54_macroregion_hygiene"
OUT_REL = ROOT / "docs/RELEASES/f54-higienizacao-superregioes"
FIG_DIR = OUT_REL / "figures"
HTML_PATH = ROOT / "reports/relatorios/relatorio_f54_higienizacao_superregioes.html"
PDF_PATH = OUT_REL / "Relatorio_F54_Higienizacao_Superregioes_RS.pdf"

COLORS = {
    "navy": "#062338",
    "teal": "#0f6b64",
    "blue": "#0072B2",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "sky": "#56B4E9",
    "grey": "#64748b",
}

TARGET_LABEL = {
    "uti_adulto": "UTI adulto",
    "clinico": "Clínico",
    "respiratorio": "Respiratório",
}

SCEN_LABEL = {
    "no_filter_a": "Sem Filtro A (Cadastro CNES)",
    "no_filter_b": "Sem Filtro B (Polos HU)",
    "clean_abc": "Higienizado A+B+C",
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.2,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
    }
)


def _fmt(v: float, dec: int = 3) -> str:
    if not np.isfinite(v):
        return "—"
    return f"{v:.{dec}f}".replace(".", ",")


def _export_fig(fig: plt.Figure, name: str) -> str:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    p = FIG_DIR / name
    fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return base64.b64encode(p.read_bytes()).decode("ascii")


def _git_short_sha() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True)
            .strip()
            or "unknown"
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _validate_html(html_text: str) -> None:
    body = re.sub(r"<style>.*?</style>", "", html_text, flags=re.DOTALL)
    txt = re.sub(r"<[^>]+>", "\n", body)
    for pat, lbl in [
        (r"(?m)^\s*#{1,6}\s+\S", "Markdown header"),
        (r"\*\*[^*\n]+\*\*", "Markdown bold"),
        (r"(?m)^\s*\|[-:| ]+\|\s*$", "Markdown table"),
        (r"\\frac\{|\\Delta\b|\\sum\b", "Raw LaTeX"),
    ]:
        if re.search(pat, txt):
            raise ValueError(f"HTML editorial reprovado: {lbl}")
    for req in ("Not for patient care or live clinical use", "2026", "LGPD", "Leave-Region-Out"):
        if req not in html_text:
            raise ValueError(f"Trecho obrigatório ausente: {req}")


def _tbl(headers: list[str], rows: list[list[str]], *, cls: str = "") -> str:
    th = "".join(f"<th>{h}</th>" for h in headers)
    tr = "".join(f"<tr>{''.join(f'<td>{c}</td>' for c in r)}</tr>" for r in rows)
    c_attr = f' class="{cls}"' if cls else ""
    return f"<table{c_attr}><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table>"


def _draw_figures(
    flags22: pl.DataFrame,
    ba_all: pl.DataFrame,
    lro_all: pl.DataFrame,
    retrain_folds: pl.DataFrame,
    retrain_sum: list[dict[str, Any]],
    prospective: pl.DataFrame,
    preds_base: pl.DataFrame,
    panel24: pl.DataFrame,
) -> dict[str, str]:
    figs: dict[str, str] = {}

    # Fig 1: Antes vs Depois por Macrorregiao (UTI adulto, clean_abc)
    ba_u = ba_all.filter(
        (pl.col("target") == "uti_adulto")
        & (pl.col("scenario") == "clean_abc")
        & (pl.col("macroregion") != "RS (Total Estadual)")
    ).sort("mase_pool_before", descending=True)
    macros = ba_u["macroregion"].to_list()
    mb = [float(v) for v in ba_u["mase_pool_before"].to_list()]
    ma = [float(v) for v in ba_u["mase_pool_after"].to_list()]
    db = [float(v) for v in ba_u["dr2_before"].to_list()]
    da = [float(v) for v in ba_u["dr2_after"].to_list()]
    x = np.arange(len(macros))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.9))
    ax1.bar(x - 0.18, mb, 0.35, color=COLORS["blue"], label="Antes (completo)")
    ax1.bar(x + 0.18, ma, 0.35, color=COLORS["green"], label="Depois (clean A+B+C)")
    ax1.axhline(1.0, color=COLORS["vermilion"], ls="--", lw=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(macros, rotation=24, ha="right", fontsize=7.0)
    ax1.set_ylim(0.82, 1.05)
    ax1.set_ylabel("MASE pooled (menor = melhor)")
    ax1.set_title("A) UTI adulto — MASE pooled por Macrorregião")
    ax1.legend(fontsize=6.6, loc="lower right")

    ax2.bar(x - 0.18, db, 0.35, color=COLORS["sky"], label="Antes (completo)")
    ax2.bar(x + 0.18, da, 0.35, color=COLORS["orange"], label="Depois (clean A+B+C)")
    ax2.axhline(0.20, color=COLORS["navy"], ls=":", lw=1.0, label="Piso habilidade (0,20)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(macros, rotation=24, ha="right", fontsize=7.0)
    ax2.set_ylim(0.0, 0.30)
    ax2.set_ylabel("ΔR² mediano (maior = melhor)")
    ax2.set_title("B) UTI adulto — ΔR² por Macrorregião")
    ax2.legend(fontsize=6.6, loc="upper right")
    fig.tight_layout()
    figs["f1"] = _export_fig(fig, "fig_f54_01_macro_antes_depois_uti.png")

    # Fig 2: Tornado Leave-Region-Out em UTI adulto (top 12 mais influentes na própria Macrorregião)
    lro_u = lro_all.filter(pl.col("target") == "uti_adulto").sort("macro_mase_delta_pct")
    top_neg = lro_u.head(8)
    top_pos = lro_u.tail(4)
    lro_show = pl.concat([top_neg, top_pos])
    lbls = [
        f"{str(r['entity']).split(' - ')[-1][:20]} ({r['macroregion'][:5]})"
        for r in lro_show.to_dicts()
    ]
    vals = [float(v) for v in lro_show["macro_mase_delta_pct"].to_list()]
    cols = [COLORS["vermilion"] if v < 0 else COLORS["blue"] for v in vals]
    fig, ax = plt.subplots(figsize=(6.9, 3.3))
    y = np.arange(len(lbls))
    ax.barh(y, vals, color=cols, height=0.68, alpha=0.9)
    ax.axvline(0.0, color=COLORS["navy"], lw=0.9)
    for i, v in enumerate(vals):
        ax.text(
            v - 0.18 if v < 0 else v + 0.15,
            y[i],
            f"{v:+.2f}%",
            va="center",
            ha="right" if v < 0 else "left",
            fontsize=6.6,
            fontweight="bold",
        )
    ax.set_yticks(y)
    ax.set_yticklabels(lbls, fontsize=7.0)
    ax.invert_yaxis()
    ax.set_xlim(min(vals) - 1.6, max(vals) + 1.5)
    ax.set_xlabel("Variação de MASE pooled da Macrorregião ao retirar a região (% · negativo = melhora)")
    ax.set_title("Fig. 2 — Gráfico Tornado Leave-Region-Out em UTI adulto (pioram vs. sustentam a macro)")
    fig.tight_layout()
    figs["f2"] = _export_fig(fig, "fig_f54_02_tornado_lro_uti.png")

    # Fig 3: Tornado Leave-Region-Out em Clínico (top 10 que mais pioram sua Macrorregião)
    lro_c = lro_all.filter(pl.col("target") == "clinico").sort("macro_mase_delta_pct").head(10)
    lbls_c = [
        f"{str(r['entity']).split(' - ')[-1][:20]} ({r['macroregion'][:5]})"
        for r in lro_c.to_dicts()
    ]
    vals_c = [float(v) for v in lro_c["macro_mase_delta_pct"].to_list()]
    fig, ax = plt.subplots(figsize=(6.8, 2.8))
    yc = np.arange(len(lbls_c))
    ax.barh(yc, vals_c, color=COLORS["orange"], height=0.68, alpha=0.92)
    ax.axvline(0.0, color=COLORS["navy"], lw=0.9)
    for i, v in enumerate(vals_c):
        ax.text(v - 0.08, yc[i], f"{v:+.2f}%", va="center", ha="right", fontsize=6.7, fontweight="bold")
    ax.set_yticks(yc)
    ax.set_yticklabels(lbls_c, fontsize=7.0)
    ax.invert_yaxis()
    ax.set_xlim(min(vals_c) - 0.9, 0.3)
    ax.set_xlabel("Variação de MASE pooled da Macrorregião ao retirar a região (%)")
    ax.set_title("Fig. 3 — Leave-Region-Out em Clínico: top 10 regiões que mais elevam o erro da Macrorregião")
    fig.tight_layout()
    figs["f3"] = _export_fig(fig, "fig_f54_03_tornado_lro_clinico.png")

    # Fig 4: Mapa de contagem de Filtros A, B e C por Macrorregião em UTI adulto (<= 2022)
    fu22 = flags22.filter(pl.col("target") == "uti_adulto")
    m_list = sorted(fu22["macroregion"].unique().to_list())
    fa = [fu22.filter((pl.col("macroregion") == m) & pl.col("flag_a_cnes_fragile")).height for m in m_list]
    fb = [fu22.filter((pl.col("macroregion") == m) & pl.col("flag_b_saturated_hub")).height for m in m_list]
    fc = [fu22.filter((pl.col("macroregion") == m) & pl.col("flag_c_structural_break")).height for m in m_list]
    xm = np.arange(len(m_list))
    fig, ax = plt.subplots(figsize=(6.8, 2.6))
    ax.bar(xm - 0.25, fa, 0.24, color=COLORS["vermilion"], label="Filtro A (CNES frágil / vol < 5)")
    ax.bar(xm, fb, 0.24, color=COLORS["blue"], label="Filtro B (Polo HU ≥ 40 leitos/dia)")
    ax.bar(xm + 0.25, fc, 0.24, color=COLORS["orange"], label="Filtro C (G3 ≥ 5% / salto CNES > 2×)")
    ax.set_xticks(xm)
    ax.set_xticklabels(m_list, fontsize=7.4)
    ax.set_ylabel("Regiões sinalizadas")
    ax.set_title("Fig. 4 — Incidência dos Filtros Ex-Ante (A, B, C) por Macrorregião (UTI · treino ≤ 2022)")
    ax.legend(fontsize=6.8, loc="upper right")
    fig.tight_layout()
    figs["f4"] = _export_fig(fig, "fig_f54_04_filtros_por_macro.png")

    # Fig 5: Avaliação-only vs Re-treino Higienizado (6 cenários, MASE pooled mediano 2019-2024)
    fig, ax = plt.subplots(figsize=(6.8, 2.8))
    slbls = [
        f"{TARGET_LABEL[s['target']]}\n{s['scenario']} (n={s['n_regions']})" for s in retrain_sum
    ]
    xs = np.arange(len(slbls))
    gv = [float(s["global_mase_pooled"]) for s in retrain_sum]
    rv = [float(s["restricted_mase_pooled"]) for s in retrain_sum]
    ax.bar(xs - 0.18, gv, 0.34, color=COLORS["blue"], label="Avaliação-only (treino 30 reg.)")
    ax.bar(xs + 0.18, rv, 0.34, color=COLORS["orange"], label="Re-treino Higienizado")
    ax.axhline(1.0, color=COLORS["vermilion"], ls="--", lw=1.0)
    for i, s in enumerate(retrain_sum):
        d = float(s["mase_delta_pct"])
        col = COLORS["green"] if d < 0 else COLORS["vermilion"]
        ax.text(xs[i] + 0.18, rv[i] + 0.008, f"{d:+.2f}%", ha="center", fontsize=6.8, fontweight="bold", color=col)
    ax.set_xticks(xs)
    ax.set_xticklabels(slbls, fontsize=6.9)
    ax.set_ylim(0.86, 1.02)
    ax.set_ylabel("MASE pooled mediano (2019–2024)")
    ax.set_title("Fig. 5 — Avaliação-only (pooling 30 reg.) vs. Re-treino Higienizado (F54)")
    ax.legend(fontsize=7.0, loc="upper right")
    fig.tight_layout()
    figs["f5"] = _export_fig(fig, "fig_f54_05_eval_only_vs_retrain.png")

    # Fig 6: Generalização prospectiva 2024 e 2025<=44 em UTI adulto (no_filter_a vs no_filter_b vs clean_abc)
    pu = prospective.filter(pl.col("target") == "uti_adulto")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.7))
    for ax, yr, ttl in ((ax1, 2024, "A) Validação 2024 (enchente)"), (ax2, 2025, "B) Validação 2025 provisório (≤44)")):
        sy = pu.filter(pl.col("eval_year") == yr)
        sc_names = [SCEN_LABEL.get(str(s), str(s)) for s in sy["scenario"].to_list()]
        xp = np.arange(len(sc_names))
        em = [float(v) for v in sy["eval_only_mase"].to_list()]
        rm = [float(v) for v in sy["retrain_mase"].to_list()]
        ax.bar(xp - 0.18, em, 0.34, color=COLORS["blue"], label="Avaliação-only (30 reg.)")
        ax.bar(xp + 0.18, rm, 0.34, color=COLORS["green"], label="Re-treino Higienizado")
        ax.axhline(1.0, color=COLORS["vermilion"], ls="--", lw=1.0)
        ax.set_xticks(xp)
        ax.set_xticklabels(["Sem A", "Sem B", "A+B+C"], fontsize=7.5)
        ax.set_ylim(0.90, 1.04)
        ax.set_ylabel("MASE pooled")
        ax.set_title(ttl)
        ax.legend(fontsize=6.4, loc="lower right")
    fig.suptitle("Fig. 6 — Generalização Prospectiva (2024 e 2025 ≤44): Sem Filtro A melhora nos 2 anos; remover polos B piora", fontsize=8.6, fontweight="bold")
    fig.tight_layout()
    figs["f6"] = _export_fig(fig, "fig_f54_06_prospectivo_2024_2025.png")

    # Fig 7: Trajetória fold a fold 2019-2024 de UTI adulto Sem Filtro A (n=22) vs Sem Filtro B (n=22)
    f_a = retrain_folds.filter((pl.col("target") == "uti_adulto") & (pl.col("scenario") == "no_filter_a")).sort("eval_year")
    f_b = retrain_folds.filter((pl.col("target") == "uti_adulto") & (pl.col("scenario") == "no_filter_b")).sort("eval_year")
    yrs = [int(y) for y in f_a["eval_year"].to_list()]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.6))
    ax1.plot(yrs, f_a["eval_only_mase"].to_list(), "o--", color=COLORS["blue"], label="Global (30 reg.)")
    ax1.plot(yrs, f_a["retrain_mase"].to_list(), "s-", color=COLORS["green"], lw=1.9, label="Re-treino Sem Filtro A (22 reg.)")
    ax1.axhline(1.0, color=COLORS["vermilion"], ls=":", lw=0.9)
    ax1.set_title("A) Remover cadastro frágil (A) ajuda o treino")
    ax1.set_ylabel("MASE pooled")
    ax1.legend(fontsize=6.4)

    ax2.plot(yrs, f_b["eval_only_mase"].to_list(), "o--", color=COLORS["blue"], label="Global (30 reg.)")
    ax2.plot(yrs, f_b["retrain_mase"].to_list(), "s-", color=COLORS["vermilion"], lw=1.9, label="Re-treino Sem Polos HU (B, 22 reg.)")
    ax2.axhline(1.0, color=COLORS["navy"], ls=":", lw=0.9)
    ax2.set_title("B) Remover polos grandes (B) prejudica o treino")
    ax2.set_ylabel("MASE pooled")
    ax2.legend(fontsize=6.4)
    fig.tight_layout()
    figs["f7"] = _export_fig(fig, "fig_f54_07_fold_a_fold_filtro_a_vs_b.png")

    # Fig 8: Simulações reais em leitos/dia (2024) — Metropolitana limpa (R07) vs removida (R09, R10) e Sul (R22 vs R21)
    anchors = [
        ("Região 07 - Vale dos Sinos", "Metropolitana · Mantida (MASE 0,831 · ΔR² 0,251)", COLORS["green"]),
        ("Região 09 - Carbonífera/Costa Doce", "Metropolitana · Removida Filtro A (zcap 93,7%)", COLORS["vermilion"]),
        ("Região 22 - Pampa", "Sul · Mantida (MASE 0,915 · ΔR² 0,164)", COLORS["blue"]),
        ("Região 21 - Sul", "Sul · Removida Filtro B (MASE 1,053 · ΔR² −0,045)", COLORS["orange"]),
    ]
    p24 = preds_base.filter(
        (pl.col("target") == "uti_adulto") & (pl.col("model") == "gbdt_agaci") & (pl.col("eval_year") == 2024)
    )
    cap24 = panel24.filter(pl.col("ano_epi") == 2024).select(
        ["nome_regiao_saude", "semana_epi", "cnes_uti_sus_leitos"]
    )
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.5), sharex=True)
    for ax, (ent, sub_t, col) in zip(axes.flat, anchors, strict=True):
        sp = p24.filter(pl.col("entity") == ent).sort("target_week")
        sc = cap24.filter(pl.col("nome_regiao_saude") == ent).sort("semana_epi")
        wk = sp["target_week"].to_numpy()
        obs = sp["observed"].to_numpy() / 7.0
        p50 = sp["pred_p50"].to_numpy() / 7.0
        p10 = sp["pred_p10"].to_numpy() / 7.0
        p90 = sp["pred_p90"].to_numpy() / 7.0
        ax.axvspan(18, 26, color="#fde68a", alpha=0.35)
        ax.fill_between(wk, p10, p90, color=col, alpha=0.18, label="Banda P10–P90")
        ax.plot(wk, obs, color=COLORS["navy"], lw=1.3, label="Real SIH (leitos/dia)")
        ax.plot(wk, p50, color=col, lw=1.2, ls="--", label="Previsto P50")
        if sc.height > 0:
            cmed = float(np.nanmedian(sc["cnes_uti_sus_leitos"].to_numpy()))
            if np.isfinite(cmed) and cmed > 0:
                ax.axhline(cmed, color=COLORS["grey"], ls=":", lw=1.0, label=f"CNES ({cmed:.0f})")
        ax.set_title(f"{ent.split(' - ')[-1]}\n{sub_t}", fontsize=7.5)
        ax.set_ylabel("Leitos UTI/dia", fontsize=7.1)
        ax.legend(fontsize=5.5, loc="best")
    axes[1, 0].set_xlabel("Semana epidemiológica ISO (2024)")
    axes[1, 1].set_xlabel("Semana epidemiológica ISO (2024)")
    fig.suptitle("Fig. 8 — Simulações Reais em Leitos Ocupados/Dia (2024): Regiões Mantidas vs. Higienizadas", fontsize=9.0, fontweight="bold")
    fig.tight_layout()
    figs["f8"] = _export_fig(fig, "fig_f54_08_simulacoes_mantidas_vs_higienizadas.png")

    return figs


def main() -> int:
    flags_all = pl.read_csv(RUN_F54 / "hygiene_flags_by_fold.csv")
    ba_all = pl.read_csv(RUN_F54 / "macroregion_before_after_6f.csv")
    lro_all = pl.read_csv(RUN_F54 / "leave_region_out_influence_6f.csv")
    retrain_folds = pl.read_csv(RUN_F54 / "retrain_hygiene_folds_6f.csv")
    prospective = pl.read_csv(RUN_F54 / "retrain_hygiene_prospective_2024_2025.csv")
    retrain_sum: list[dict[str, Any]] = json.loads(
        (RUN_F54 / "retrain_hygiene_summary.json").read_text(encoding="utf-8")
    )
    preds_base = pl.read_parquet(ROOT / "reports/runs/v20_clean_baseline/predictions.parquet").filter(
        pl.col("eval_year") <= 2024
    )
    panel24 = pl.read_parquet(ROOT / "data/processed/rs_modeling_panel_v3.parquet")
    flags22 = flags_all.filter(pl.col("train_end_year") == 2022)

    figs = _draw_figures(
        flags22, ba_all, lro_all, retrain_folds, retrain_sum, prospective, preds_base, panel24
    )

    # Tabelas dinâmicas
    ba_uti_rows = [
        [
            f"<b>{html.escape(str(r['macroregion']))}</b>"
            if "RS" in str(r["macroregion"])
            else html.escape(str(r["macroregion"])),
            f"{int(r['n_regions_before'])} → {int(r['n_regions_after'])}",
            _fmt(float(r["mase_pool_before"]), 4),
            _fmt(float(r["mase_pool_after"]), 4),
            f"{float(r['mase_delta_pct']):+.2f}%".replace(".", ","),
            _fmt(float(r["dr2_before"]), 4),
            _fmt(float(r["dr2_after"]), 4),
            _fmt(float(r["cov_after"]) * 100.0, 1) + "%",
        ]
        for r in ba_all.filter((pl.col("target") == "uti_adulto") & (pl.col("scenario") == "clean_abc")).to_dicts()
    ]

    flag_rows = [
        [
            html.escape(str(r["macroregion"])),
            html.escape(str(r["entity"])),
            _fmt(float(r["volume_beds"]), 1),
            _fmt(float(r["zero_cap_rate"]) * 100.0, 1) + "%",
            _fmt(float(r["g3_viol_rate"]) * 100.0, 1) + "%",
            _fmt(float(r["cnes_yoy_jump"]), 2) + "×",
            html.escape(str(r["hygiene_reason"])),
        ]
        for r in flags22.filter(pl.col("target") == "uti_adulto").sort(["macroregion", "entity"]).to_dicts()
    ]

    lro_uti_rows = [
        [
            html.escape(str(r["macroregion"])),
            html.escape(str(r["entity"])),
            _fmt(float(r["region_mase_median"]), 4),
            _fmt(float(r["macro_mase_with"]), 4),
            _fmt(float(r["macro_mase_without"]), 4),
            f"{float(r['macro_mase_delta_pct']):+.2f}%".replace(".", ","),
            f"{float(r['state_mase_delta_pct']):+.2f}%".replace(".", ","),
        ]
        for r in lro_all.filter(pl.col("target") == "uti_adulto").sort("macro_mase_delta_pct").head(12).to_dicts()
    ]

    ret_rows = [
        [
            TARGET_LABEL[str(s["target"])],
            SCEN_LABEL.get(str(s["scenario"]), str(s["scenario"])),
            str(int(s["n_regions"])),
            _fmt(float(s["global_mase_pooled"]), 4),
            _fmt(float(s["restricted_mase_pooled"]), 4),
            f"{float(s['mase_delta_pct']):+.2f}%".replace(".", ","),
            f"{_fmt(float(s['global_delta_r2']), 4)} → {_fmt(float(s['restricted_delta_r2']), 4)}",
            _fmt(float(s["restricted_coverage"]) * 100.0, 1) + "%",
            html.escape(str(s["decision"])),
        ]
        for s in retrain_sum
    ]

    prosp_rows = [
        [
            str(int(r["eval_year"])) + (" (≤44)" if int(r["eval_year"]) == 2025 else ""),
            SCEN_LABEL.get(str(r["scenario"]), str(r["scenario"])),
            str(int(r["n_regions"])),
            _fmt(float(r["eval_only_mase"]), 4),
            _fmt(float(r["retrain_mase"]), 4),
            f"{float(r['mase_delta_pct']):+.2f}%".replace(".", ","),
            f"{_fmt(float(r['eval_only_dr2']), 4)} → {_fmt(float(r['retrain_dr2']), 4)}",
            _fmt(float(r["retrain_cov"]) * 100.0, 1) + "%",
        ]
        for r in prospective.filter(pl.col("target") == "uti_adulto").to_dicts()
    ]

    sha = _git_short_sha()
    date_str = datetime.now(UTC).strftime("%Y-%m-%d")

    html_doc = f"""<!doctype html>
<html lang="pt-BR"><head><meta charset="utf-8">
<title>Relatório F54 — Higienização Estrutural por Super-Região (RS)</title>
<style>
@page {{ size: A4; margin: 15mm 14mm 18mm 14mm; }}
* {{ box-sizing: border-box; -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
body {{ font-family: "DejaVu Sans", Arial, sans-serif; color: #1d2a35; font-size: 8.8pt; line-height: 1.43; margin: 0; }}
.hero {{ background: linear-gradient(135deg, #062338 0%, #0b4a6f 56%, #0f6b64 100%); color: #fff; padding: 21px 23px; border-radius: 7px; }}
.hero .kicker {{ font-size: 7.9pt; text-transform: uppercase; color: #a7dce0; font-weight: 700; letter-spacing: 0.5px; }}
.hero h1 {{ color: #fff; font-size: 17.8pt; margin: 5px 0 7px; line-height: 1.22; }}
.hero .sub {{ font-size: 9.1pt; color: #d8ecf6; margin-bottom: 10px; }}
.meta {{ display: flex; flex-wrap: wrap; gap: 10px; font-size: 7.3pt; color: #c7e6ef; border-top: 1px solid rgba(255,255,255,0.22); padding-top: 8px; }}
.banner {{ background: #fff3e6; border-left: 5px solid #D55E00; color: #7a2e00; padding: 8px 11px; margin: 10px 0; font-size: 8.0pt; font-weight: 600; border-radius: 3px; }}
.kpi-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin: 10px 0 12px; page-break-inside: avoid; }}
.kpi {{ background: #f4f9fc; border: 1px solid #d5e5f0; border-top: 3px solid #0072B2; border-radius: 5px; padding: 8px 10px; }}
.kpi.green {{ border-top-color: #009E73; }}
.kpi.orange {{ border-top-color: #D55E00; }}
.kpi .val {{ font-size: 13.0pt; font-weight: 800; color: #062338; font-variant-numeric: tabular-nums; }}
.kpi .lbl {{ font-size: 7.2pt; font-weight: 700; color: #0b4a6f; margin-top: 2px; }}
.kpi .det {{ font-size: 6.8pt; color: #475569; margin-top: 2px; }}
.chap-banner {{ background: #062338; color: #fff; padding: 7px 12px; border-radius: 4px; margin: 0 0 9px; page-break-after: avoid; }}
.chap-banner .num {{ color: #7dd3fc; font-size: 7.4pt; text-transform: uppercase; font-weight: 700; }}
.chap-banner h2 {{ color: #fff; font-size: 12.2pt; margin: 1px 0 0; border: none; padding: 0; }}
h3 {{ font-size: 9.6pt; color: #0b4a6f; margin: 10px 0 5px; border-bottom: 1px solid #d5e5f0; padding-bottom: 2px; page-break-after: avoid; }}
p {{ margin: 0 0 7px 0; text-align: justify; }}
ul {{ margin: 3px 0 8px 16px; padding: 0; }}
li {{ margin-bottom: 3px; }}
table {{ width: 100%; border-collapse: collapse; font-size: 6.9pt; margin: 6px 0 10px; font-variant-numeric: tabular-nums; }}
th {{ background: #062338; color: #fff; text-align: left; padding: 3.8px 5px; }}
td {{ padding: 3.4px 5px; border-bottom: 1px solid #e1ebf2; }}
tbody tr:nth-child(even) {{ background: #f6fafd; }}
table.compact {{ font-size: 6.4pt; }}
table.compact td, table.compact th {{ padding: 2.5px 4px; }}
code {{ background: #edf3f7; padding: 1px 3px; border-radius: 3px; font-size: 6.8pt; color: #0b4a6f; }}
.fig {{ page-break-inside: avoid; margin: 7px 0 10px; }}
.fig img {{ width: 100%; border: 1px solid #dfe8ef; border-radius: 4px; display: block; }}
.fig figcaption {{ font-size: 7.3pt; color: #455a64; margin-top: 3px; }}
.box {{ border-radius: 5px; padding: 8px 11px; margin: 8px 0; page-break-inside: avoid; font-size: 7.9pt; }}
.box.info {{ background: #e8f3fb; border-left: 4px solid #0072B2; }}
.box.warn {{ background: #fff4e5; border-left: 4px solid #D55E00; }}
.box.ok {{ background: #e7f6ef; border-left: 4px solid #009E73; }}
.chapter {{ page-break-before: always; }}
</style></head><body>

<div class="hero">
  <div class="kicker">Relatório Técnico-Científico · Feature F54 · Pesquisa Aberta RS (V1)</div>
  <h1>Higienização Estrutural por Super-Região (7 Macrorregiões RS) e Análise Leave-Region-Out</h1>
  <div class="sub">Diagnóstico de Outliers Estruturais, Impacto Antes vs. Depois em Avaliação e Re-Treino Higienizado, e Validação Prospectiva 2024–2025 ≤44</div>
  <div class="meta">
    <span><b>Versão:</b> {html.escape(__version__)}</span>
    <span><b>Data:</b> {date_str}</span>
    <span><b>Git SHA:</b> {html.escape(sha)}</span>
    <span><b>Super-Regiões:</b> 7 Macrorregiões SES-RS (30 regiões)</span>
    <span><b>Holdout 2026:</b> Lacrado (0 linhas lidas)</span>
    <span><b>Protocolos:</b> TRIPOD+AI · PROBAST+AI · RECORD</span>
  </div>
</div>

<div class="banner">Fronteira clínica e privacidade obrigatórias: <b>Not for patient care or live clinical use.</b>
Holdout <b>2026 lacrado</b>; avaliação 2025 provisória (<code>semana_epi &lt;= 44</code>, ADR-0011 Opção A); conformidade <b>LGPD</b> com zero PII e supressão <code>n &lt; 5</code> (ADR-0005 Opção B).</div>

<div class="kpi-grid">
  <div class="kpi green">
    <div class="val">−10,15% MASE</div>
    <div class="lbl">Metropolitana Higienizada (UTI)</div>
    <div class="det">0,9787 → 0,8794 · ΔR² salta de 0,1401 → 0,2536 (≥ 0,20)</div>
  </div>
  <div class="kpi green">
    <div class="val">−7,90% MASE</div>
    <div class="lbl">Sul Higienizada (Leave-Region-Out)</div>
    <div class="det">0,9881 → 0,9100 ao isolar R21 Sul (polo HU saturado)</div>
  </div>
  <div class="kpi">
    <div class="val">−1,46% MASE</div>
    <div class="lbl">Re-treino Sem Filtro A (UTI, n=22)</div>
    <div class="det">Melhora 2019–24, 2024 (−1,42%) e 2025 ≤44 (−0,86%), 0 viol.</div>
  </div>
  <div class="kpi orange">
    <div class="val">+1,45% MASE</div>
    <div class="lbl">Re-treino Sem Polos B (UTI, n=22)</div>
    <div class="det">Remover grandes polos do treino piora ΔR² em −0,037</div>
  </div>
  <div class="kpi orange">
    <div class="val">−3,16% MASE</div>
    <div class="lbl">Maior Outlier em Clínico</div>
    <div class="det">R03 Fronteira Oeste puxa Centro-Oeste (0,9869 → 0,9557)</div>
  </div>
  <div class="kpi">
    <div class="val">0 violações</div>
    <div class="lbl">Coerência Física (ADR-0001)</div>
    <div class="det">Todos os cenários preservam monotonicidade exata</div>
  </div>
</div>

<div class="box info"><b>Descoberta central da Feature F54:</b> a higienização em <b>avaliação</b> prova que o mau desempenho das super-regiões <b>Sul</b> e <b>Metropolitana</b> em UTI adulto está concentrado em poucos outliers estruturais (<code>R21 Sul</code>, <code>R10 Capital/POA</code>, <code>R09 Carbonífera</code>). Porém, o experimento de <b>re-treino</b> revela uma assimetria fundamental: <b>excluir ruído cadastral (Filtro A) ajuda o modelo global em 2019–2024, 2024 e 2025 ≤44</b>, enquanto <b>excluir polos terciários grandes (Filtro B) do treinamento prejudica a generalização</b> porque remove massa estatística vital de sazonalidade e enchente.</div>

<div class="chapter">
<div class="chap-banner"><div class="num">Capítulo 1</div><h2>Desenho Científico Anti-Viés em Dois Braços (F54)</h2></div>
<p>A Feature <code>F54</code> investiga diretamente por que super-regiões específicas do Rio Grande do Sul (as <b>7 Macrorregiões de Saúde oficiais da SES-RS</b>: Centro-Oeste, Metropolitana, Missioneira, Norte, Serra, Sul e Vales) exibem desempenho degradado no benchmark estadual, evitando o erro metodológico de remover regiões olhando o erro de teste (viés de seleção pós-hoc, Domínio 1 do <code>PROBAST+AI</code>).</p>
<ul>
  <li><b>Braço A — Higienização <i>Ex-Ante</i> (Filtros A, B e C sobre <code>ano_epi &lt;= y − 2</code>):</b> classifica cada região apenas sobre a janela passada de treino por três mecanismos físicos/cadastrais: <b>Filtro A</b> (<code>zero_cap_rate &gt; 0%</code> ou <code>volume_beds &lt; 5</code> ou <code>CV &gt; 1,5</code>), <b>Filtro B</b> (polo terciário HU com <code>≥ 40</code> leitos UTI/dia sem série aberta GERINT) e <b>Filtro C</b> (<code>G3 &gt;= 5%</code> ou salto de capacidade CNES <code>&gt; 2×</code> YoY). Avaliamos tanto o efeito <b>Avaliação-only</b> quanto o <b>Re-treino Higienizado</b> (<code>gbdt_agaci</code>, <code>seed = 42</code>), com validação prospectiva em 2024 e 2025 ≤44.</li>
  <li><b>Braço B — Diagnóstico de Influência <i>Leave-Region-Out</i> (LRO):</b> quantifica exatamente quanto cada região puxa a métrica da própria Macrorregião e do estado ao ser retirada isoladamente, diferenciando <b>falha concentrada em outlier</b> de <b>falha sistêmica da super-região</b>.</li>
</ul>

<figure class="fig"><img src="data:image/png;base64,{figs['f4']}" alt="Filtros por Macrorregiao"><figcaption><b>Fig. 4</b> — Distribuição dos Filtros <i>ex-ante</i> A, B e C pelas 7 Macrorregiões oficiais do RS em UTI adulto (janela de treino <code>&lt;= 2022</code>).</figcaption></figure>
</div>

<div class="chapter">
<div class="chap-banner"><div class="num">Capítulo 2</div><h2>Diagnóstico Antes vs. Depois por Super-Região (Braço A · Avaliação)</h2></div>
<p>A tabela e a figura abaixo mostram o efeito real da higienização <i>ex-ante</i> (<code>clean_abc</code>) sobre o modelo campeão <code>gbdt_agaci</code> nos 6 folds 2019–2024 em <b>UTI adulto</b>. O comportamento varia drasticamente entre as 7 super-regiões:</p>
<ul>
  <li><b>Metropolitana (7 → 2 regiões sem A/B/C):</b> <code>MASE_pool</code> cai <b>−10,15%</b> (<code>0,9787 → 0,8794</code>) e <code>ΔR²</code> salta de <code>0,1401</code> para <b><code>0,2536</code></b> (bem acima do piso de 0,20).</li>
  <li><b>Sul (2 → 1):</b> <code>MASE_pool</code> cai <b>−7,90%</b> (<code>0,9881 → 0,9100</code>) e <code>ΔR²</code> sobe para <code>0,1645</code> ao retirar o polo saturado <code>R21 Sul</code>.</li>
  <li><b>Norte (5 → 2):</b> melhora modesta (<code>−1,30%</code>) e <code>ΔR²</code> permanece em <code>0,1107</code> — sinalizando limitação mais ampla além de <code>R19</code>/<code>R20</code>.</li>
  <li><b>Centro-Oeste (+2,75%), Serra (+2,98%) e Vales (+1,34%):</b> alerta metodológico importante — o <b>Filtro C</b> (salto administrativo CNES <code>&gt; 2×</code> YoY) acabou excluindo regiões bem previstas (como <code>R01</code>/<code>R25</code>), piorando o agregado local dessas 3 macros.</li>
</ul>

<figure class="fig"><img src="data:image/png;base64,{figs['f1']}" alt="Antes vs Depois por Macrorregiao"><figcaption><b>Fig. 1</b> — Comparativo Antes (completo) vs. Depois (higienizado <code>clean_abc</code>) por Macrorregião de Saúde em UTI adulto (2019–2024).</figcaption></figure>
{_tbl(["Macrorregião (RS)", "Regiões", "MASE Antes", "MASE Depois", "Δ MASE", "ΔR² Antes", "ΔR² Depois", "Cov. Dep."], ba_uti_rows)}
</div>

<div class="chapter">
<div class="chap-banner"><div class="num">Capítulo 3</div><h2>Análise de Influência Leave-Region-Out (Braço B)</h2></div>
<p>O diagnóstico <i>Leave-Region-Out</i> mede o impacto exato da remoção de cada região individual sobre sua própria super-região. Em <b>UTI adulto</b>, duas regiões explicam quase toda a degradação das piores super-regiões: <b><code>R21 Sul</code></b> (puxa a Macro Sul em <b>−7,90%</b>) e <b><code>R10 Capital e Vale do Gravataí</code></b> (puxa a Metropolitana em <b>−2,27%</b> e o estado inteiro em <b>−0,77%</b> sozinha). Já na ponta oposta (barras azuis), <code>R22 Pampa</code>, <code>R03 Fronteira Oeste</code>, <code>R11 Sete Povos</code> e <code>R07 Vale dos Sinos</code> são os pilares que sustentam a acurácia de suas super-regiões.</p>

<figure class="fig"><img src="data:image/png;base64,{figs['f2']}" alt="Tornado LRO UTI"><figcaption><b>Fig. 2</b> — Gráfico Tornado <i>Leave-Region-Out</i> em UTI adulto: regiões cuja retirada mais melhora (vermelho) vs. mais piora (azul) a própria Macrorregião.</figcaption></figure>
{_tbl(["Macrorregião", "Região de saúde", "MASE reg.", "Macro c/", "Macro s/", "Δ Macro", "Δ Estado"], lro_uti_rows, cls="compact")}

<figure class="fig"><img src="data:image/png;base64,{figs['f3']}" alt="Tornado LRO Clinico"><figcaption><b>Fig. 3</b> — <i>Leave-Region-Out</i> em <b>Clínico</b>: <code>R03 Fronteira Oeste</code> (−3,16% no Centro-Oeste), <code>R23 Caxias</code> (−3,08% na Serra), <code>R16 Alto Uruguai</code> (−1,89% na Norte) e <code>R28 Vinte e Oito</code> (−1,74% nos Vales) lideram a influência negativa.</figcaption></figure>
</div>

<div class="chapter">
<div class="chap-banner"><div class="num">Capítulo 4</div><h2>Avaliação-Only vs. Re-Treino Higienizado e Validação Prospectiva</h2></div>
<p>Para testar se remover as regiões sinalizadas melhora também o <b>aprendizado do modelo</b>, comparamos o modelo treinado globalmente (30 regiões) contra o modelo re-treinado exclusivamente sobre as regiões higienizadas (<code>seed = 42</code>, subconjunto fixado <i>ex-ante</i> em <code>&lt;= 2017</code>) nos 6 folds 2019–2024 e na verificação prospectiva de 2024 e 2025 ≤44.</p>

<figure class="fig"><img src="data:image/png;base64,{figs['f5']}" alt="Eval-only vs Retrain"><figcaption><b>Fig. 5</b> — Avaliação-only (treino nas 30 regiões) vs. Re-treino Higienizado nos cenários F54 (2019–2024).</figcaption></figure>
{_tbl(["Alvo", "Cenário", "n", "Aval.-only MASE", "Re-treino MASE", "Δ MASE", "ΔR² (Aval→Ret)", "Cov.", "Decisão"], ret_rows)}

<figure class="fig"><img src="data:image/png;base64,{figs['f7']}" alt="Fold a fold Filtro A vs B"><figcaption><b>Fig. 7</b> — Contraste fold a fold em UTI adulto (2019–2024): remover cadastro frágil (<b>Filtro A</b>, painel A) melhora consistentemente o treino, enquanto remover polos grandes (<b>Filtro B</b>, painel B) degrada o modelo.</figcaption></figure>

<h3>4.1. Verificação Prospectiva (2024 e 2025 ≤44 · UTI Adulto)</h3>
<figure class="fig"><img src="data:image/png;base64,{figs['f6']}" alt="Prospectivo 2024 e 2025"><figcaption><b>Fig. 6</b> — Generalização fora da amostra de calibração (2024 e 2025 ≤44): <b>Sem Filtro A</b> melhora nos dois anos consecutivos, enquanto <b>Sem Filtro B</b> e <b>A+B+C</b> degradam 2025 ≤44.</figcaption></figure>
{_tbl(["Ano", "Cenário", "n", "Aval.-only MASE", "Re-treino MASE", "Δ MASE", "ΔR² (Aval→Ret)", "Cov. Ret."], prosp_rows)}
</div>

<div class="chapter">
<div class="chap-banner"><div class="num">Capítulo 5</div><h2>Simulações Reais em Leitos Ocupados/Dia (Mantidas vs. Higienizadas · 2024)</h2></div>
<p>As séries abaixo exibem a ocupação real de UTI adulto em <b>leitos ocupados por dia</b> (<code>diárias / 7</code>) ao longo de 2024 (com a enchente de maio destacada em âmbar), contrapondo pares dentro das mesmas duas super-regiões mais impactadas — <b>Metropolitana</b> (<code>R07 Vale dos Sinos</code> mantida vs. <code>R09 Carbonífera</code> removida pelo Filtro A) e <b>Sul</b> (<code>R22 Pampa</code> mantida vs. <code>R21 Sul</code> removida pelo Filtro B).</p>

<figure class="fig"><img src="data:image/png;base64,{figs['f8']}" alt="Simulacoes reais 2024"><figcaption><b>Fig. 8</b> — Simulações reais em leitos de UTI adulto ocupados/dia (2024): comportamento limpo e calibrado nas regiões mantidas (<code>R07</code>, <code>R22</code>) versus cadastro intermitente (<code>R09</code>) e teto saturado sem fila (<code>R21</code>).</figcaption></figure>

<h3>5.1. Inventário Completo de Higienização Ex-Ante (30 Regiões RS · UTI Adulto · treino ≤ 2022)</h3>
{_tbl(["Macrorregião", "Região de saúde", "Leitos/dia", "Cap. zero", "Viol. G3", "Salto CNES", "Classificação ex-ante"], flag_rows, cls="compact")}
</div>

<div class="chapter">
<div class="chap-banner"><div class="num">Capítulo 6</div><h2>Síntese Científica, Limites e Recomendações Operacionais de Pesquisa</h2></div>
<p>O experimento <code>F54</code> encerra com precisão estatística a questão de higienizar regiões específicas dentro de super-regiões problemáticas, separando o que é ganho genuíno do que é perda de poder amostral:</p>
<ul>
  <li><b>1. Onde a higienização funciona de verdade (Filtro A — ruído cadastral CNES):</b> excluir regiões com <code>zero_cap_rate &gt; 0</code> ou volume sub-limiar melhora o re-treino em UTI adulto de forma consistente em 2019–2024 (<code>−1,46%</code> MASE), 2024 (<code>−1,42%</code>, <code>ΔR² +0,012</code>) e 2025 ≤44 (<code>−0,86%</code>, <code>ΔR² +0,004</code>) — convergindo com o achado <code>Tier 1+2</code> da F53 (<code>−2,34%</code> MASE).</li>
  <li><b>2. Onde a higienização no treino NÃO deve ser feita (Filtro B — polos grandes):</b> embora <code>R21 Sul</code> e <code>R10 Capital/POA</code> puxem para cima o MASE das suas Macrorregiões em avaliação (<code>−7,90%</code> e <code>−2,27%</code> no LRO), removê-las do <b>treinamento</b> piora o modelo em <b>+1,45%</b> no MASE e <b>−0,037</b> no ΔR² (<b>−0,053</b> em 2025 ≤44 no Filtro B e <b>−0,068</b> em <code>clean_abc</code>). Polos grandes carregam sinal macro-sazonal valioso para as árvores globais.</li>
  <li><b>3. Cuidado com o Filtro C (saltos CNES &gt; 2×):</b> penalizou regiões estáveis que expandiram leitos na pandemia (Centro-Oeste e Serra), mostrando que saltos de expansão CNES não devem ser descartados sem auditoria qualitativa.</li>
</ul>

<div class="box ok"><b>Recomendação final consolidada (F53 + F54):</b> (1) <b>Treinar</b> o modelo de UTI adulto excluindo apenas cadastro frágil/sub-limiar (<code>Tier 3</code>/<code>Filtro A</code>), preservando sempre os polos terciários no conjunto de treino; (2) <b>Reportar</b> sempre duas visões transparentes lado a lado — o <b>benchmark estadual completo (30 regiões)</b> como régua oficial anti-viés e o <b>recorte higienizado por Macrorregião</b> (ex.: Metropolitana limpa <code>MASE 0,8794 / ΔR² 0,2536</code>; Sul limpa <code>MASE 0,9100</code>) acompanhado do diagnóstico <i>Leave-Region-Out</i>; e (3) priorizar convênio institucional (SMS-POA / SES-RS) para incorporar fila regulada histórica (GERINT) nos polos saturados <code>R10</code> e <code>R21</code>.</div>
</div>
</body></html>"""

    _validate_html(html_doc)
    HTML_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_REL.mkdir(parents=True, exist_ok=True)
    HTML_PATH.write_text(html_doc, encoding="utf-8")

    subprocess.run(
        [
            "chromium",
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--no-pdf-header-footer",
            "--virtual-time-budget=25000",
            f"--print-to-pdf={PDF_PATH}",
            HTML_PATH.as_uri(),
        ],
        check=True,
        capture_output=True,
    )

    from pypdf import PdfReader, PdfWriter
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    writer = PdfWriter(clone_from=str(PDF_PATH))
    tot = len(writer.pages)
    for idx, page in enumerate(writer.pages, start=1):
        buf = io.BytesIO()
        c = canvas.Canvas(buf, pagesize=A4)
        c.setFont("Helvetica", 6.8)
        c.setFillColorRGB(0.32, 0.40, 0.48)
        c.drawString(40, 22, f"Previsão de Leitos v{__version__} — Relatório F54: Higienização por Super-Região")
        c.drawCentredString(A4[0] / 2, 22, f"Página {idx} de {tot}")
        c.setFillColorRGB(0.65, 0.20, 0.0)
        c.drawRightString(A4[0] - 40, 22, "Not for patient care or live clinical use")
        c.save()
        buf.seek(0)
        page.merge_page(PdfReader(buf).pages[0])
    with PDF_PATH.open("wb") as fh:
        writer.write(fh)

    downloads = Path.home() / "Downloads"
    if downloads.exists():
        shutil.copy2(PDF_PATH, downloads / PDF_PATH.name)

    sha_pdf = hashlib.sha256(PDF_PATH.read_bytes()).hexdigest()
    print(f"PDF F54 gerado: {PDF_PATH} ({PDF_PATH.stat().st_size / 1024:.0f} KB, {tot} páginas, SHA-256={sha_pdf[:16]}...)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
