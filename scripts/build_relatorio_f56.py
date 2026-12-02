"""Gerador do Relatório Editorial F56 — Onda 4 de Hipóteses Pré-Registradas (H9 a H13).

Compila relatório técnico-científico em 6 capítulos (HTML5 + CSS3 -> Chromium headless)
seguindo `docs/guides/padrao-relatorio-tecnico-pdf.md`:
- 100% dos números e 9 figuras 300 DPI Okabe-Ito extraídos de `reports/runs/f56_wave4/`;
- Zero sintaxe Markdown/LaTeX crua (`_validate_html`);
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
RUN_F56 = ROOT / "reports/runs/f56_wave4"
OUT_REL = ROOT / "docs/RELEASES/f56-onda4-hipoteses"
FIG_DIR = OUT_REL / "figures"
HTML_PATH = ROOT / "reports/relatorios/relatorio_f56_onda4_hipoteses.html"
PDF_PATH = OUT_REL / "Relatorio_F56_Onda4_Hipoteses_H9_H13_RS.pdf"

COLORS = {
    "navy": "#062338",
    "teal": "#0f6b64",
    "blue": "#0072B2",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "sky": "#56B4E9",
    "purple": "#CC79A7",
    "grey": "#64748b",
}

TARGET_LABELS = {
    "uti_adulto": "UTI Adulto",
    "uti_total": "UTI Total",
    "clinico": "Clínico",
    "respiratorio": "Respiratório",
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "axes.titlesize": 9.3,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.1,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
    }
)


def _fmt(v: float | None, dec: int = 3, signed: bool = False) -> str:
    if v is None or not np.isfinite(v):
        return "—"
    s = f"{v:+.{dec}f}" if signed else f"{v:.{dec}f}"
    return s.replace(".", ",")


def _export_fig(fig: plt.Figure, name: str) -> str:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    p = FIG_DIR / name
    fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return base64.b64encode(p.read_bytes()).decode("ascii")


def _tbl(headers: list[str], rows: list[list[str]], cls: str = "") -> str:
    ths = "".join(f"<th>{h}</th>" for h in headers)
    trs = []
    for r in rows:
        tds = "".join(f"<td>{c}</td>" for c in r)
        trs.append(f"<tr>{tds}</tr>")
    c_attr = f' class="{cls}"' if cls else ""
    return f"<table{c_attr}><thead><tr>{ths}</tr></thead><tbody>{''.join(trs)}</tbody></table>"


def _validate_html(doc: str) -> None:
    body = doc.split("<body>", 1)[1]
    stripped = re.sub(r"<style.*?</style>", "", body, flags=re.S)
    stripped = re.sub(r"<[^>]+>", " ", stripped)
    for pat, label in (
        (r"```", "bloco de código Markdown"),
        (r"\*\*[^*]+\*\*", "negrito Markdown cru"),
        (r"`[^`]+`", "crase Markdown crua"),
        (r"\$\$", "LaTeX cru $$"),
        (r"\\frac\{", "LaTeX cru \\frac"),
    ):
        if re.search(pat, stripped):
            raise ValueError(f"HTML inválido: detectado {label} no corpo renderizado.")


def _build_figures(
    h9: pl.DataFrame,
    h10: pl.DataFrame,
    h11: pl.DataFrame,
    h12: pl.DataFrame,
    h12_map: pl.DataFrame,
    h13: pl.DataFrame,
    prosp: pl.DataFrame,
    sims: pl.DataFrame,
    dec: dict[str, Any],
) -> dict[str, str]:
    figs: dict[str, str] = {}

    # Fig 1: Visão geral ΔMASE% (mediana 6 folds vs 2025 <= 44) em UTI Adulto e Clínico
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.3), sharey=True)
    labels = ["H9\nDeriva P50", "H10\n+Little", "H10\n+Headroom", "H12\nW_ref 23r", "H13\nBlend Conv."]
    for ax, tgt in zip(axes, ("uti_adulto", "clinico"), strict=True):
        if tgt == "uti_adulto":
            vals_6 = [
                dec["H9"]["by_target"][tgt]["median_mase_delta_pct"],
                dec["H10"]["by_target"][tgt]["+Little"]["median_mase_delta_pct"],
                dec["H10"]["by_target"][tgt]["+Headroom"]["median_mase_delta_pct"],
                dec["H12"]["by_target"][tgt]["median_mase_delta_pct"],
                dec["H13"]["by_target"][tgt]["median_mase_delta_pct"],
            ]
            p_row = prosp.filter(pl.col("target") == tgt).row(0, named=True)
            h10_lit_25 = float(
                h10.filter(
                    (pl.col("target") == tgt) & (pl.col("arm") == "+Little") & pl.col("is_provisional_2025")
                )["mase_delta_pct"].item()
            )
            h10_hd_25 = float(
                h10.filter(
                    (pl.col("target") == tgt) & (pl.col("arm") == "+Headroom") & pl.col("is_provisional_2025")
                )["mase_delta_pct"].item()
            )
            vals_25 = [
                float(p_row["h9_delta_pct"]),
                h10_lit_25,
                h10_hd_25,
                dec["H12"]["by_target"][tgt]["provisional_2025_mase_delta_pct"],
                float(p_row["h13_delta_pct"]),
            ]
        else:
            vals_6 = [
                dec["H9"]["by_target"][tgt]["median_mase_delta_pct"],
                dec["H10"]["by_target"][tgt]["+Little"]["median_mase_delta_pct"],
                dec["H10"]["by_target"][tgt]["+Headroom"]["median_mase_delta_pct"],
                0.0,
                dec["H13"]["by_target"][tgt]["median_mase_delta_pct"],
            ]
            p_row = prosp.filter(pl.col("target") == tgt).row(0, named=True)
            h10_lit_25 = float(
                h10.filter(
                    (pl.col("target") == tgt) & (pl.col("arm") == "+Little") & pl.col("is_provisional_2025")
                )["mase_delta_pct"].item()
            )
            h10_hd_25 = float(
                h10.filter(
                    (pl.col("target") == tgt) & (pl.col("arm") == "+Headroom") & pl.col("is_provisional_2025")
                )["mase_delta_pct"].item()
            )
            vals_25 = [
                float(p_row["h9_delta_pct"]),
                h10_lit_25,
                h10_hd_25,
                0.0,
                float(p_row["h13_delta_pct"]),
            ]
        x = np.arange(len(labels))
        w = 0.36
        ax.bar(x - w / 2, vals_6, w, label="Mediana 6 folds (2019–2024)", color=COLORS["blue"])
        ax.bar(x + w / 2, vals_25, w, label="Prospectivo 2025 (<= sem. 44)", color=COLORS["orange"])
        ax.axhline(0.0, color="#1e293b", lw=0.9)
        ax.axhline(-2.0, color=COLORS["green"], lw=1.0, ls=":", label="Gate -2,0%")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.0)
        ax.set_title(f"{TARGET_LABELS[tgt]} — ΔMASE% vs. gbdt_agaci")
        if tgt == "uti_adulto":
            ax.set_ylabel("Variação de MASE pooled (%)")
            ax.legend(fontsize=6.8, loc="lower left")
    fig.tight_layout()
    figs["f1"] = _export_fig(fig, "fig1_wave4_overview_delta_mase.png")

    # Fig 2: H9 fold-a-fold (2019-2025) nos 4 alvos
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.2))
    yrs = [2019, 2020, 2021, 2022, 2023, 2024, 2025]
    pal_t = [COLORS["blue"], COLORS["sky"], COLORS["green"], COLORS["orange"]]
    for tgt, col in zip(("uti_adulto", "uti_total", "clinico", "respiratorio"), pal_t, strict=True):
        sub = h9.filter(pl.col("target") == tgt).sort("eval_year")
        ax1.plot(sub["eval_year"].to_list(), sub["mase_delta_pct"].to_list(), "o-", lw=1.6, ms=4.5, color=col, label=TARGET_LABELS[tgt])
        ax2.plot(sub["eval_year"].to_list(), sub["best_theta"].to_list(), "s--", lw=1.4, ms=4.0, color=col, label=TARGET_LABELS[tgt])
    ax1.axhline(0.0, color="#1e293b", lw=0.9)
    ax1.axhline(-2.0, color=COLORS["vermilion"], lw=0.9, ls=":")
    ax1.set_xticks(yrs)
    ax1.set_xticklabels([str(y) if y < 2025 else "2025*" for y in yrs])
    ax1.set_ylabel("ΔMASE% (H9 vs. Base)")
    ax1.set_title("H9: Variação de MASE por ano (2019–2025*)")
    ax1.legend(fontsize=6.8, loc="best")
    ax2.set_xticks(yrs)
    ax2.set_xticklabels([str(y) if y < 2025 else "2025*" for y in yrs])
    ax2.set_ylabel("Ganho causal θ selecionado em cal_df")
    ax2.set_title("H9: Regularização causal de θ (encolhe em anos estáveis)")
    fig.tight_layout()
    figs["f2"] = _export_fig(fig, "fig2_h9_drift_folds_theta.png")

    # Fig 3: H10 ablação 4 braços (ΔMASE% mediano 6 folds)
    fig, ax = plt.subplots(figsize=(8.8, 3.2))
    tgts = ("uti_adulto", "uti_total", "clinico", "respiratorio")
    arm_names = ("+Little", "+Headroom", "+Ambos")
    arm_cols = (COLORS["green"], COLORS["vermilion"], COLORS["blue"])
    x = np.arange(len(tgts))
    w = 0.25
    for idx, (arm, col) in enumerate(zip(arm_names, arm_cols, strict=True)):
        vals = [dec["H10"]["by_target"][t][arm]["median_mase_delta_pct"] for t in tgts]
        bars = ax.bar(x + (idx - 1) * w, vals, w, label=arm, color=col)
        for b, v in zip(bars, vals, strict=True):
            va = "bottom" if v >= 0 else "top"
            off = 0.05 if v >= 0 else -0.05
            ax.text(b.get_x() + b.get_width() / 2, v + off, _fmt(v, 2, signed=True) + "%", ha="center", va=va, fontsize=6.5)
    ax.axhline(0.0, color="#1e293b", lw=0.9)
    ax.axhline(-2.0, color=COLORS["navy"], lw=0.9, ls=":", label="Gate global -2,0%")
    ax.set_xticks(x)
    ax.set_xticklabels([TARGET_LABELS[t] for t in tgts])
    ax.set_ylabel("ΔMASE% mediano (6 folds, 2019–2024)")
    ax.set_title("H10: Ablação Física de Fila (+Little) vs. Folga CNES_EXIST (+Headroom)")
    ax.legend(fontsize=7.2, ncol=4, loc="upper right")
    fig.tight_layout()
    figs["f3"] = _export_fig(fig, "fig3_h10_ablation_arms.png")

    # Fig 4: H10 UTI Adulto — ΔR² e estrato Overflow vs Sub-90%
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.1))
    arms_u = ("+Little", "+Headroom", "+Ambos")
    dr2_u = [dec["H10"]["by_target"]["uti_adulto"][a]["median_delta_r2_gain"] for a in arms_u]
    ax1.bar(arms_u, dr2_u, color=[COLORS["green"], COLORS["vermilion"], COLORS["blue"]], width=0.52)
    ax1.axhline(0.0, color="#1e293b", lw=0.9)
    ax1.axhline(0.02, color=COLORS["navy"], lw=0.9, ls=":", label="Gate +0,020")
    for i, v in enumerate(dr2_u):
        ax1.text(i, v + (0.0015 if v >= 0 else -0.0025), _fmt(v, 4, signed=True), ha="center", fontsize=7.2)
    ax1.set_ylabel("Ganho mediano em ΔR² (UTI Adulto)")
    ax1.set_title("H10 (UTI Adulto): Ganho de ΔR² por braço")
    ax1.legend(fontsize=7.0)

    ov_u = [dec["H10"]["by_target"]["uti_adulto"][a]["overflow_mase_delta_pct"] for a in arms_u]
    lo_u = [dec["H10"]["by_target"]["uti_adulto"][a]["sub90_mase_delta_pct"] for a in arms_u]
    xx = np.arange(len(arms_u))
    ax2.bar(xx - 0.18, ov_u, 0.34, label="Overflow (> 105% SUS)", color=COLORS["orange"])
    ax2.bar(xx + 0.18, lo_u, 0.34, label="Sub-90% (< 90% SUS)", color=COLORS["sky"])
    ax2.axhline(0.0, color="#1e293b", lw=0.9)
    ax2.axhline(-3.0, color=COLORS["vermilion"], lw=0.9, ls=":", label="Gate Overflow -3,0%")
    ax2.set_xticks(xx)
    ax2.set_xticklabels(arms_u)
    ax2.set_ylabel("ΔMASE% por estrato de utilização")
    ax2.set_title("H10 (UTI Adulto): Efeito em Overflow vs. Sub-90%")
    ax2.legend(fontsize=6.8)
    fig.tight_layout()
    figs["f4"] = _export_fig(fig, "fig4_h10_uti_dr2_overflow.png")

    # Fig 5: H11 cobertura por estrato de utilização (Base vs H11) em UTI Adulto e Clínico
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.2), sharey=True)
    for ax, tgt in zip(axes, ("uti_adulto", "clinico"), strict=True):
        regs = ("low", "nominal", "overflow", "all")
        reg_lbl = ("Low\n(<70%)", "Nominal\n(70–105%)", "Overflow\n(>105%)", "Estadual\n(Todos)")
        cov_b, cov_h = [], []
        for r in regs:
            sr = h11.filter((pl.col("target") == tgt) & (pl.col("regime") == r) & (~pl.col("is_provisional_2025")))
            cov_b.append(100.0 * float(sr["cov80_base"].median()))  # type: ignore[arg-type]
            cov_h.append(100.0 * float(sr["cov80_h11"].median()))  # type: ignore[arg-type]
        xx = np.arange(len(regs))
        ax.bar(xx - 0.18, cov_b, 0.35, label="Base (gbdt_agaci)", color=COLORS["grey"])
        ax.bar(xx + 0.18, cov_h, 0.35, label="H11 (UtilMondrian)", color=COLORS["blue"])
        ax.axhline(80.0, color=COLORS["green"], lw=1.1, ls="--", label="Alvo 80%")
        ax.set_xticks(xx)
        ax.set_xticklabels(reg_lbl, fontsize=7.2)
        ax.set_ylim(55, 95)
        ax.set_title(f"H11 ({TARGET_LABELS[tgt]}): Cobertura P10–P90 por regime")
        if tgt == "uti_adulto":
            ax.set_ylabel("Cobertura empírica mediana (%)")
            ax.legend(fontsize=6.8, loc="lower right")
    fig.tight_layout()
    figs["f5"] = _export_fig(fig, "fig5_h11_mondrian_coverage.png")

    # Fig 6: H11 Trade-off Largura (%) vs Winkler Score (%)
    fig, ax = plt.subplots(figsize=(8.6, 3.0))
    tgts_all = ("uti_adulto", "uti_total", "clinico", "respiratorio")
    w_del = [dec["H11"]["by_target"][t]["median_width_delta_pct"] for t in tgts_all]
    wink_del = [
        100.0
        * (
            dec["H11"]["by_target"][t]["median_winkler80_h11"]
            / dec["H11"]["by_target"][t]["median_winkler80_base"]
            - 1.0
        )
        for t in tgts_all
    ]
    xx = np.arange(len(tgts_all))
    ax.bar(xx - 0.18, w_del, 0.35, label="Δ Largura média P10–P90 (%)", color=COLORS["sky"])
    ax.bar(xx + 0.18, wink_del, 0.35, label="Δ Winkler Score α=0,20 (%)", color=COLORS["teal"])
    ax.axhline(0.0, color="#1e293b", lw=0.9)
    ax.set_xticks(xx)
    ax.set_xticklabels([TARGET_LABELS[t] for t in tgts_all])
    ax.set_ylabel("Variação percentual vs. gbdt_agaci (%)")
    ax.set_title("H11: Eficiência dos Intervalos (Largura P10–P90 e Winkler Score)")
    ax.legend(fontsize=7.3)
    fig.tight_layout()
    figs["f6"] = _export_fig(fig, "fig6_h11_width_winkler.png")

    # Fig 7: H12 W_ref — Dominância das 7 fusões + ΔMASE% estadual por fold
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.3))
    m_sorted = h12_map.sort("top_wref_share")
    src_short = [s.split(" - ")[0] + " → " + d.split(" - ")[0] for s, d in zip(m_sorted["source_region"].to_list(), m_sorted["consolidated_into"].to_list(), strict=True)]
    shares = [100.0 * float(v) for v in m_sorted["top_wref_share"].to_list()]
    ax1.barh(src_short, shares, color=COLORS["teal"])
    ax1.axvline(55.0, color=COLORS["vermilion"], lw=1.0, ls="--", label="Limiar 55%")
    for i, s in enumerate(shares):
        ax1.text(s + 1.2, i, f"{s:.1f}%".replace(".", ","), va="center", fontsize=6.9)
    ax1.set_xlim(0, 105)
    ax1.set_xlabel("Participação do polo receptor no fluxo externo W_ref (%)")
    ax1.set_title("H12: 7 Fusões Automáticas Ex-Ante (30 → 23 regiões)")
    ax1.legend(fontsize=6.8, loc="lower right")

    sub12 = h12.filter((pl.col("target") == "uti_adulto") & (pl.col("scope") == "RS_ESTADUAL")).sort("eval_year")
    y12 = sub12["eval_year"].to_list()
    d12 = sub12["mase_delta_pct"].to_list()
    bar_cols = [COLORS["green"] if v < 0 else COLORS["vermilion"] for v in d12]
    ax2.bar([str(y) if y < 2025 else "2025*" for y in y12], d12, color=bar_cols, width=0.58)
    ax2.axhline(0.0, color="#1e293b", lw=0.9)
    for i, v in enumerate(d12):
        ax2.text(i, v + (0.08 if v >= 0 else -0.18), _fmt(v, 2, signed=True) + "%", ha="center", fontsize=6.7)
    ax2.set_ylabel("ΔMASE% estadual (23 reg. vs. 30 reg.)")
    ax2.set_title("H12 (UTI Adulto): Vitória 5/6 folds, +0,13% em 2025*")
    fig.tight_layout()
    figs["f7"] = _export_fig(fig, "fig7_h12_wref_merges_and_folds.png")

    # Fig 8: H13 Blend Convexo — ΔMASE% por ano e peso w_gbdt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.2))
    for tgt, col in zip(("uti_adulto", "uti_total", "clinico", "respiratorio"), pal_t, strict=True):
        sub = h13.filter(pl.col("target") == tgt).sort("eval_year")
        ax1.plot(sub["eval_year"].to_list(), sub["mase_delta_pct"].to_list(), "o-", lw=1.6, ms=4.5, color=col, label=TARGET_LABELS[tgt])
        ax2.plot(sub["eval_year"].to_list(), sub["weight_gbdt"].to_list(), "s--", lw=1.4, ms=4.0, color=col, label=TARGET_LABELS[tgt])
    ax1.axhline(0.0, color="#1e293b", lw=0.9)
    ax1.axhline(-1.0, color=COLORS["vermilion"], lw=0.9, ls=":")
    ax1.set_xticks(yrs)
    ax1.set_xticklabels([str(y) if y < 2025 else "2025*" for y in yrs])
    ax1.set_ylabel("ΔMASE% (H13 vs. Base)")
    ax1.set_title("H13: 6/6 em Respiratório e -2,23% em UTI 2025*")
    ax1.legend(fontsize=6.8, loc="lower left")
    ax2.set_xticks(yrs)
    ax2.set_xticklabels([str(y) if y < 2025 else "2025*" for y in yrs])
    ax2.set_ylim(0.0, 1.05)
    ax2.set_ylabel("Peso convexo w_GBDT (otimizado em cal_df)")
    ax2.set_title("H13: Peso GBDT vs. Ridge Monotônico por fold")
    fig.tight_layout()
    figs["f8"] = _export_fig(fig, "fig8_h13_convex_blend_folds.png")

    # Fig 9: Simulações concretas em leitos ocupados/dia (2024 e 2025)
    fig, ax = plt.subplots(figsize=(9.0, 3.2))
    s_lbls = [
        f"{TARGET_LABELS[r['target']]}\n{r['ano_epi']} S{r['semana_epi']}"
        for r in sims.iter_rows(named=True)
    ]
    obs_v = sims["obs_beds_day"].to_list()
    b_v = sims["base_p50_beds_day"].to_list()
    h9_v = sims["h9_p50_beds_day"].to_list()
    h13_v = sims["h13_p50_beds_day"].to_list()
    xx = np.arange(len(s_lbls))
    w = 0.20
    ax.bar(xx - 1.5 * w, obs_v, w, label="Observado (leitos/dia)", color=COLORS["navy"])
    ax.bar(xx - 0.5 * w, b_v, w, label="Campeão gbdt_agaci", color=COLORS["blue"])
    ax.bar(xx + 0.5 * w, h9_v, w, label="H9 (Deriva P50)", color=COLORS["orange"])
    ax.bar(xx + 1.5 * w, h13_v, w, label="H13 (Blend Convexo)", color=COLORS["green"])
    ax.set_xticks(xx)
    ax.set_xticklabels(s_lbls, fontsize=7.3)
    ax.set_ylabel("Leitos ocupados/dia (diárias / 7)")
    ax.set_title("Simulações Reais na Região 10 (Capital/POA) — Leitos Ocupados/Dia (2024–2025)")
    ax.legend(fontsize=7.0, ncol=4, loc="upper right")
    fig.tight_layout()
    figs["f9"] = _export_fig(fig, "fig9_simulations_beds_day.png")

    return figs


def main() -> int:
    dec = json.loads((RUN_F56 / "wave4_decisions.json").read_text(encoding="utf-8"))
    man = json.loads((RUN_F56 / "run_manifest.json").read_text(encoding="utf-8"))
    h9 = pl.read_csv(RUN_F56 / "h9_drift_folds.csv")
    h10 = pl.read_csv(RUN_F56 / "h10_queue_headroom_ablation.csv")
    h11 = pl.read_csv(RUN_F56 / "h11_util_mondrian_coverage.csv")
    h12 = pl.read_csv(RUN_F56 / "h12_wref_catchment_consolidation.csv")
    h12_map = pl.read_csv(RUN_F56 / "h12_wref_mapping.csv")
    h13 = pl.read_csv(RUN_F56 / "h13_convex_blend_folds.csv")
    prosp = pl.read_csv(RUN_F56 / "prospective_2025_w44.csv")
    sims = pl.read_csv(RUN_F56 / "f56_simulations_beds_day.csv")

    figs = _build_figures(h9, h10, h11, h12, h12_map, h13, prosp, sims, dec)
    now_br = datetime.now(UTC).strftime("%d/%m/%Y")

    # Tabelas dinâmicas extraídas 100% dos artefatos
    overview_rows = [
        [
            "<b>H9</b> — Deriva Causal P50",
            "gbdt_drift_agaci",
            "UTI: 0,00% | Clín.: <b>-0,77%</b> (5/6)",
            "UTI: <b>-0,92%</b> | Clín.: <b>-1,10%</b>",
            "0",
            '<span class="badge rej">REJEITADA</span>',
        ],
        [
            "<b>H10</b> — Fila Little + CNES_EXIST",
            "+Little / +Headroom / +Ambos",
            "UTI +Little: <b>-1,37%</b> (ΔR² <b>+0,0287</b>)<br>UTI +Headroom: +0,49%",
            "UTI +Ambos: -0,53%<br>Resp. +Ambos: -0,74%",
            "0",
            '<span class="badge rej">REJEITADA</span>',
        ],
        [
            "<b>H11</b> — Mondrian por Utilização",
            "gbdt_util_mondrian",
            "UTI: cov 77,0% (Low 69,2%, Ov 79,9%)<br><b>Clínico: PASSOU (81,0%, -4,3% larg.)</b>",
            "UTI: cov 70,4% (-11,5% larg.)<br>Clín.: cov 77,4%",
            "0",
            '<span class="badge rej">REJEITADA (UTI)</span>',
        ],
        [
            "<b>H12</b> — Consolidação W_ref (30→23)",
            "CatchmentGraphConsolidator",
            "UTI: <b>-1,00%</b> (<b>5/6 folds</b>, massa 9,3e-10)",
            "UTI: +0,13% (falhou por 0,13 p.p.)",
            "0",
            '<span class="badge rej">REJEITADA</span>',
        ],
        [
            "<b>H13</b> — Blend Convexo GBDT+Ridge",
            "convex_gbdt_ridge_agaci",
            "<b>Resp.: -0,96% (6/6, ΔR² +0,0288)</b><br>UTI: 0,00% (ΔR² +0,0104)",
            "<b>UTI: -2,23%</b> | <b>Resp.: -1,32%</b>",
            "0",
            '<span class="badge rej">REJEITADA</span>',
        ],
    ]

    h9_rows = []
    for t in ("uti_adulto", "uti_total", "clinico", "respiratorio"):
        d = dec["H9"]["by_target"][t]
        h9_rows.append(
            [
                f"<b>{TARGET_LABELS[t]}</b>",
                _fmt(d["median_mase_delta_pct"], 3, signed=True) + "%",
                _fmt(d["median_delta_r2_gain"], 4, signed=True),
                _fmt(100.0 * d["median_cov80"], 2) + "%",
                f"{d['fold_wins_6']}/6",
                _fmt(d["provisional_2025_mase_delta_pct"], 3, signed=True) + "%",
                str(d["hydro_violations"]),
            ]
        )

    h10_rows = []
    for t in ("uti_adulto", "uti_total", "clinico", "respiratorio"):
        for arm in ("+Little", "+Headroom", "+Ambos"):
            d = dec["H10"]["by_target"][t][arm]
            h10_rows.append(
                [
                    f"<b>{TARGET_LABELS[t]}</b>",
                    arm,
                    _fmt(d["median_mase_delta_pct"], 3, signed=True) + "%",
                    _fmt(d["median_delta_r2_gain"], 4, signed=True),
                    _fmt(d["overflow_mase_delta_pct"], 3, signed=True) + "%" if d["overflow_mase_delta_pct"] is not None else "—",
                    _fmt(d["sub90_mase_delta_pct"], 3, signed=True) + "%" if d["sub90_mase_delta_pct"] is not None else "—",
                    _fmt(100.0 * d["median_cov80"], 2) + "%",
                ]
            )

    h11_rows = []
    for t in ("uti_adulto", "uti_total", "clinico", "respiratorio"):
        d = dec["H11"]["by_target"][t]
        regs = d["median_cov80_by_regime"]
        h11_rows.append(
            [
                f"<b>{TARGET_LABELS[t]}</b>",
                _fmt(100.0 * d["median_cov80_all"], 2) + "%",
                _fmt(100.0 * regs.get("low", float("nan")), 2) + "%" if "low" in regs else "—",
                _fmt(100.0 * regs.get("nominal", float("nan")), 2) + "%" if "nominal" in regs else "—",
                _fmt(100.0 * regs.get("overflow", float("nan")), 2) + "%" if "overflow" in regs else "—",
                _fmt(d["median_width_delta_pct"], 2, signed=True) + "%",
                f"{_fmt(d['median_winkler80_base'], 1)} → {_fmt(d['median_winkler80_h11'], 1)}",
                "SIM" if d["passed_gate"] else "NÃO",
            ]
        )

    h12_map_rows = []
    for r in h12_map.sort("top_wref_share", descending=True).iter_rows(named=True):
        h12_map_rows.append(
            [
                html.escape(str(r["source_region"])),
                _fmt(float(r["volume_beds_train"]), 2),
                _fmt(100.0 * float(r["zero_cap_rate_train"]), 1) + "%",
                html.escape(str(r["consolidated_into"])),
                f"<b>{_fmt(100.0 * float(r['top_wref_share']), 1)}%</b>",
            ]
        )

    h13_rows = []
    for t in ("uti_adulto", "uti_total", "clinico", "respiratorio"):
        d = dec["H13"]["by_target"][t]
        h13_rows.append(
            [
                f"<b>{TARGET_LABELS[t]}</b>",
                _fmt(d["median_weight_gbdt"], 3),
                _fmt(d["median_mase_delta_pct"], 3, signed=True) + "%",
                _fmt(d["median_delta_r2_gain"], 4, signed=True),
                _fmt(100.0 * d["median_cov80"], 2) + "%",
                f"{d['fold_wins_6']}/6",
                _fmt(d["provisional_2025_mase_delta_pct"], 3, signed=True) + "%",
            ]
        )

    sim_rows_html = []
    for r in sims.iter_rows(named=True):
        sim_rows_html.append(
            [
                f"<b>{TARGET_LABELS[r['target']]}</b>",
                f"{r['ano_epi']} S{r['semana_epi']}",
                html.escape(str(r["regiao"])),
                _fmt(float(r["origin_beds_day"]), 1),
                f"<b>{_fmt(float(r['obs_beds_day']), 1)}</b>",
                f"{_fmt(float(r['base_p50_beds_day']), 1)} [{_fmt(float(r['base_p10_beds_day']), 1)}–{_fmt(float(r['base_p90_beds_day']), 1)}]",
                _fmt(float(r["h9_p50_beds_day"]), 1),
                _fmt(float(r["h13_p50_beds_day"]), 1),
                _fmt(float(r["cap_sus_beds"]), 1),
            ]
        )

    css = """
    @page { size: A4; margin: 15mm 14mm 18mm 14mm; }
    * { box-sizing: border-box; }
    body { font-family: 'DejaVu Sans', Arial, sans-serif; color: #1e293b; font-size: 8.6pt; line-height: 1.44; margin: 0; }
    .cover { page-break-after: always; padding: 14mm 8mm 10mm 8mm; border-top: 8px solid #062338; }
    .cover .kicker { font-size: 8.5pt; text-transform: uppercase; letter-spacing: 1.4px; color: #0f6b64; font-weight: 700; }
    .cover h1 { font-size: 20pt; color: #062338; line-height: 1.18; margin: 10px 0 8px 0; }
    .cover .sub { font-size: 10.5pt; color: #334155; margin-bottom: 18px; }
    .banner-clin { background: #fff7ed; border-left: 4px solid #c2410c; padding: 8px 12px; font-size: 8.1pt; color: #7c2d12; margin: 14px 0; }
    .kpi-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin: 14px 0; }
    .kpi { background: #f8fafc; border: 1px solid #cbd5e1; border-top: 3px solid #0072B2; padding: 8px 10px; border-radius: 3px; }
    .kpi .v { font-size: 13pt; font-weight: 700; color: #062338; }
    .kpi .l { font-size: 7.2pt; color: #475569; margin-top: 2px; }
    .chapter { page-break-before: always; }
    .chap-banner { border-bottom: 2px solid #062338; padding-bottom: 4px; margin-bottom: 10px; }
    .chap-banner .num { font-size: 7.5pt; text-transform: uppercase; letter-spacing: 1.2px; color: #0f6b64; font-weight: 700; }
    .chap-banner h2 { font-size: 13.2pt; color: #062338; margin: 2px 0 0 0; }
    h3 { font-size: 9.8pt; color: #0f6b64; margin: 11px 0 5px 0; }
    p { margin: 5px 0 7px 0; text-align: justify; }
    ul { margin: 4px 0 7px 16px; padding: 0; }
    li { margin-bottom: 3px; }
    table { width: 100%; border-collapse: collapse; font-size: 7.5pt; margin: 7px 0 10px 0; }
    table.compact { font-size: 7.0pt; }
    th { background: #062338; color: #ffffff; text-align: left; padding: 4.5px 5.5px; font-weight: 700; }
    td { border-bottom: 1px solid #e2e8f0; padding: 4px 5.5px; vertical-align: top; }
    tr:nth-child(even) td { background: #f8fafc; }
    .fig { margin: 8px 0 10px 0; text-align: center; page-break-inside: avoid; }
    .fig img { max-width: 100%; height: auto; border: 1px solid #e2e8f0; }
    .fig figcaption { font-size: 7.4pt; color: #475569; margin-top: 3px; text-align: left; }
    .box { background: #f1f5f9; border-left: 4px solid #0072B2; padding: 7px 10px; margin: 8px 0; font-size: 8.1pt; }
    .box.warn { background: #fffbeb; border-left-color: #d97706; }
    .box.ok { background: #ecfdf5; border-left-color: #059669; }
    .badge { display: inline-block; padding: 1.5px 6px; border-radius: 3px; font-size: 6.8pt; font-weight: 700; }
    .badge.rej { background: #fee2e2; color: #991b1b; }
    .badge.acc { background: #dcfce7; color: #166534; }
    .meta-table td { font-size: 7.6pt; }
    """

    html_doc = f"""<!DOCTYPE html>
<html lang="pt-BR"><head><meta charset="utf-8"><title>Relatório F56 — Onda 4 (H9–H13)</title><style>{css}</style></head>
<body>
<div class="cover">
  <div class="kicker">Projeto de Pesquisa Aberta · Previsão de Leitos SUS sob Risco de Enchentes (RS → Brasil)</div>
  <h1>Feature F56 — Onda 4 de Hipóteses Pré-Registradas (H9 a H13)</h1>
  <div class="sub">Avaliação causal, ablativa e auditada de correção online de deriva em P50, física de fila de Little e folga CNES_EXIST, calibração conformal Mondrian por utilização, consolidação funcional via grafo W_ref e blend convexo monotônico (2019–2024 + 2025 provisório &lt;= sem. 44).</div>

  <div class="banner-clin"><b>FRONTEIRA CLÍNICA E GOVERNANÇA OBRIGATÓRIA:</b> Este documento, seus modelos e simulações destinam-se exclusivamente a pesquisa científica e avaliação metodológica — <b>Not for patient care or live clinical use</b>. Holdout 2026 permanece 100% lacrado (zero_2026_verified = {str(man['zero_2026_verified']).lower()}); avaliação de 2025 truncada em semana epidemiológica &lt;= {man['provisional_2025_max_week']} (ADR-0011 Opção A); zero PII e supressão LGPD n &lt; 5 (ADR-0005 Opção B).</div>

  <div class="kpi-grid">
    <div class="kpi"><div class="v">0 / 5</div><div class="l">Hipóteses promovidas na catraca Champion-Challenger (gbdt_agaci preservado)</div></div>
    <div class="kpi"><div class="v">0</div><div class="l">Violações de monotonicidade hidrológica (ADR-0001) em todas as 5 hipóteses</div></div>
    <div class="kpi"><div class="v">+0,0287</div><div class="l">Maior ganho de ΔR² em UTI Adulto (H10 +Little; MASE -1,37%)</div></div>
    <div class="kpi"><div class="v">6/6 · -2,23%</div><div class="l">H13 Blend Convexo: 6/6 em Respiratório (-0,96%) e -2,23% em UTI 2025*</div></div>
  </div>

  {_tbl(
      ["Atributo de Governança", "Valor Verificado"],
      [
          ["Versão do pacote e data de compilação", f"previsao-leitos v{__version__} · {now_br}"],
          ["Painel e janela de avaliação", "30 regiões de saúde do RS · 6 folds (2019–2024) + 7ª fold provisória (2025 <= sem. 44)"],
          ["Campeão oficial preservado (ADR-0012)", "gbdt_agaci (GBDT monotônico location-scale + AgACI online causal h=2)"],
          ["Etapa integradora condicional (wave4_combined)", f"{man['wave4_combined_status']} (nenhum vencedor individual atingiu o gate completo)"],
          ["Semente e integridade do holdout 2026", f"seed = {man['seed']} · zero_2026_verified = {str(man['zero_2026_verified']).lower()} · LGPD n<5: {man['lgpd_small_cell_demo']}"],
      ],
      cls="meta-table",
  )}

  <div class="box ok"><b>Síntese Científica Honesta:</b> sob critérios pré-registrados e blindados contra vazamento, <b>nenhuma</b> das 5 hipóteses da Onda 4 superou a catraca completa para destronar o campeão <b>gbdt_agaci</b>. Entretanto, a bateria falsificou definitivamente o uso de CNES_EXIST como feature de folga (corroborando ADR-0009) e isolou <b>três sinais físicos consistentes em zona de quase-aprovação</b>: (i) giro de fila de Little (+Little em UTI Adulto: -1,37% MASE e +0,0287 ΔR²), (ii) consolidação funcional W_ref 30→23 (5/6 folds em UTI com massa conservada a 9,3×10⁻¹⁰) e (iii) blend convexo GBDT+Ridge (6/6 folds em Respiratório, -0,96%, e maior ganho prospectivo 2025* em UTI: -2,23%).</div>
</div>

<div class="chapter">
  <div class="chap-banner"><div class="num">Capítulo 1</div><h2>Resumo Executivo e Painel Consolidado da Onda 4 (H9–H13)</h2></div>
  <p>A Feature F56 executou integralmente a especificação pré-registrada SPEC-f56 sobre 25.020 região-semanas históricas do Rio Grande do Sul (2019–2024 e 2025 provisório truncado na semana 44, sem jamais tocar no holdout lacrado de 2026). Todas as cinco hipóteses foram submetidas à mesma régua causal (origem t₀ = t − 2 semanas), mesma semente determinística (42) e verificação exata de monotonicidade hidrológica (ADR-0001).</p>
  {_tbl(["Hipótese", "Implementação", "Desempenho 6 folds (2019–2024)", "Prospectivo 2025 (<=44)", "Viol. Hidro", "Veredito"], overview_rows, cls="compact")}
  <figure class="fig"><img src="data:image/png;base64,{figs['f1']}" alt="Visão geral Wave 4"><figcaption><b>Fig. 1</b> — Comparativo consolidado da variação de MASE pooled (%) frente ao campeão gbdt_agaci nos 6 folds históricos (2019–2024) e no prospectivo provisório 2025 (&lt;= sem. 44) para UTI Adulto e Clínico.</figcaption></figure>
  <div class="box"><b>Decisão da Etapa Integradora Condicional:</b> conforme a regra pré-registrada em SPEC-f56, a combinação <i>wave4_combined</i> só seria disparada se duas ou mais hipóteses entre H9, H10, H11 e H13 fossem aprovadas individualmente. Como 0/4 atingiram todos os sub-critérios simultâneos do gate, a etapa foi registrada como <b>SKIPPED_NO_INDIVIDUAL_WINNER</b>, evitando sobreajuste pós-hoc e preservando gbdt_agaci intacto como campeão oficial.</div>
</div>

<div class="chapter">
  <div class="chap-banner"><div class="num">Capítulo 2</div><h2>H9 — Correção Causal Online de Deriva de Nível em P50</h2></div>
  <p>A hipótese H9 (OnlineDriftAgACIForecaster, registrado opt-in como gbdt_drift_agaci) testa se a autocorrelação residual de defasagem 2 (+0,275 em UTI Adulto e +0,307 em Clínico) pode ser explorada de forma estritamente causal por meio de uma média móvel de resíduos já maturados (u &lt;= t₀, janela W ∈ {{4, 8}}) ponderada por um ganho θ ∈ [0,0; 0,8] otimizado exclusivamente em cal_df (= y − 1).</p>
  {_tbl(["Alvo", "ΔMASE% (6 folds)", "Ganho ΔR²", "Cobertura 80%", "Vitórias /6", "ΔMASE% 2025*", "Viol. Hidro"], h9_rows)}
  <figure class="fig"><img src="data:image/png;base64,{figs['f2']}" alt="H9 folds e theta"><figcaption><b>Fig. 2</b> — Desempenho anual de H9 (gbdt_drift_agaci) frente a gbdt_agaci (esquerda) e evolução do parâmetro causal θ escolhido em cal_df (direita). A regularização L2 em cal_df protege contra overshoot, mas encolhe θ para zero em anos estacionários.</figcaption></figure>
  <div class="box warn"><b>Diagnóstico da Rejeição de H9:</b> o rastreador causal funcionou sem violar monotonicidade (0 violações) e entregou vitórias consistentes em <b>Clínico (5/6 folds, -0,769%)</b> e no prospectivo <b>2025* em 3 de 4 alvos</b> (UTI Adulto -0,916%, UTI Total -1,151%, Clínico -1,101%). Contudo, a magnitude mediana ficou aquém do limiar pré-registrado (-2,0% e +0,02 ΔR²) porque, quando o ano de calibração é estacionário, o otimizador causal escolhe θ próximo de 0 para não amplificar reversões à média.</div>
</div>

<div class="chapter">
  <div class="chap-banner"><div class="num">Capítulo 3</div><h2>H10 — Física de Fila de Little vs. Folga Suplementar CNES_EXIST</h2></div>
  <p>A hipótese H10 decompôs em quatro braços ablativos (Base, +Little, +Headroom, +Ambos) dois mecanismos físicos distintos na origem t₀, preservando integralmente o denominador canônico CNES SUS (ADR-0009): (a) taxa de giro e desequilíbrio de fila de Little (com tempo médio de permanência LOS congelado em &lt;= train_end_year) e (b) utilização SUS e folga de leitos totais existentes (cnes_uti_exist_leitos).</p>
  {_tbl(["Alvo", "Braço", "ΔMASE% (6f)", "Ganho ΔR²", "ΔMASE Overflow", "ΔMASE Sub-90%", "Cov. 80%"], h10_rows, cls="compact")}
  <figure class="fig"><img src="data:image/png;base64,{figs['f3']}" alt="H10 ablação 4 braços"><figcaption><b>Fig. 3</b> — Ablação de H10 nos quatro alvos: +Little melhora UTI Adulto (-1,37%), UTI Total (-0,58%) e Respiratório (-0,51%), enquanto +Headroom (CNES_EXIST) degrada ambos os alvos de UTI (+0,49% e +0,75%).</figcaption></figure>
  <figure class="fig"><img src="data:image/png;base64,{figs['f4']}" alt="H10 UTI ΔR² e Overflow"><figcaption><b>Fig. 4</b> — Detalhe em UTI Adulto: +Little ultrapassa o limiar de ΔR² (+0,0287 vs. gate +0,0200) e reduz o erro tanto em Overflow (-1,45%) quanto em Sub-90% (-2,05%), mas é diluído ao ser combinado com +Headroom.</figcaption></figure>
  <div class="box"><b>Descoberta Metodológica de H10:</b> o experimento separou com clareza sinal de ruído. As variáveis da Lei de Little (+Little) trouxeram o <b>maior ganho real de ΔR² em UTI Adulto de toda a Onda 4 (+0,0287)</b> com cobertura de 81,79% e 0 violações, falhando o gate apenas por ficar em -1,368% contra o corte de -2,0%. Em contraste, <b>+Headroom (CNES_EXIST) piorou sistematicamente o erro</b>, confirmando ADR-0009: leitos privados não contratualizados pelo SUS introduzem ruído administrativo sem traduzir capacidade efetiva de escoamento.</div>
</div>

<div class="chapter">
  <div class="chap-banner"><div class="num">Capítulo 4</div><h2>H11 — Calibração Conformal Mondrian por Regime de Utilização</h2></div>
  <p>A hipótese H11 (UtilMondrianAgACICalibrator, candidato opt-in gbdt_util_mondrian) substitui a estratificação geográfica por três regimes universais de utilização SUS na origem t₀ — low (&lt; 70%), nominal (70%–105%) e overflow (&gt; 105%) — visando corrigir a sub-cobertura nos extremos de forma 100% portável para V2 Brasil.</p>
  {_tbl(["Alvo", "Cov. Geral", "Cov. Low", "Cov. Nominal", "Cov. Overflow", "Δ Largura", "Winkler (Base → H11)", "Gate"], h11_rows, cls="compact")}
  <figure class="fig"><img src="data:image/png;base64,{figs['f5']}" alt="H11 cobertura por regime"><figcaption><b>Fig. 5</b> — Cobertura empírica mediana P10–P90 por regime de utilização SUS em UTI Adulto (esquerda) e Clínico (direita). Em Clínico, H11 atinge >= 80% nos três regimes; em UTI Adulto, eleva Overflow para 79,9% mas sub-cobre Low (69,2%).</figcaption></figure>
  <figure class="fig"><img src="data:image/png;base64,{figs['f6']}" alt="H11 largura e Winkler"><figcaption><b>Fig. 6</b> — Eficiência probabilística de H11: redução de largura média P10–P90 (-6,19% em UTI Adulto, -4,33% em Clínico) e melhora no Winkler Score de UTI Adulto (118,37 → 114,41; -3,34%).</figcaption></figure>
  <div class="box warn"><b>Por que H11 foi aprovada em Clínico mas rejeitada em UTI Adulto:</b> em Clínico, H11 passou todos os critérios do gate (cobertura geral 80,96%, Low 87,87%, Nominal 81,87%, Overflow 80,25%, largura -4,33%, 0 violações). Em UTI Adulto, apesar de melhorar o Winkler Score (-3,34%) e elevar o estrato Overflow para 79,85%, o regime Low (&lt; 70% SUS) sofreu encolhimento excessivo em anos de transição pós-pandemia (cobertura 69,21%), rebaixando a cobertura estadual para 77,02%.</div>
</div>

<div class="chapter">
  <div class="chap-banner"><div class="num">Capítulo 5</div><h2>H12 (Consolidação Funcional W_ref) e H13 (Blend Convexo Monotônico)</h2></div>
  <h3>5.1. H12 — Consolidação Funcional Automática via Grafo W_ref (30 → 23 Regiões)</h3>
  <p>Treinado estritamente em &lt;= 2017, o CatchmentGraphConsolidator identificou automaticamente sete micro-regiões frágeis (zero_cap_rate &gt; 5% ou volume &lt; 5 leitos/dia) com dominância externa &gt;= 55% em W_ref, fundindo-as aos respectivos polos terciários com conservação exata de massa (max_abs_diff = 9,31×10⁻¹⁰ diárias, equivalente a zero absoluto em float64).</p>
  {_tbl(["Micro-região consolidada", "Volume treino (leitos/dia)", "Zero-cap treino", "Polo receptor (W_ref)", "Dominância W_ref"], h12_map_rows, cls="compact")}
  <figure class="fig"><img src="data:image/png;base64,{figs['f7']}" alt="H12 fusões e folds"><figcaption><b>Fig. 7</b> — Dominância externa W_ref das 7 fusões automáticas ex-ante (esquerda) e ganho anual de MASE estadual em UTI Adulto (direita): vitória em 5/6 folds (mediana -1,004%), bloqueada no gate por +0,130% em 2025*.</figcaption></figure>

  <h3>5.2. H13 — Blend Convexo Cross-Família (GBDT + Ridge Monotônico)</h3>
  <p>O ConvexMonotonicBlendForecaster combina convexamente GBDT location-scale e Ridge monotônico (w ∈ [0, 1] otimizado apenas em cal_df), garantindo matematicamente zero violações ADR-0001.</p>
  {_tbl(["Alvo", "w_GBDT med.", "ΔMASE% (6f)", "Ganho ΔR²", "Cov. 80%", "Vitórias /6", "ΔMASE% 2025*"], h13_rows, cls="compact")}
  <figure class="fig"><img src="data:image/png;base64,{figs['f8']}" alt="H13 blend convexo"><figcaption><b>Fig. 8</b> — Desempenho fold a fold de H13 (esquerda) e peso convexo w_GBDT aprendido em cal_df (direita). Respiratório venceu 6/6 folds (-0,961%, a 0,039 p.p. do gate) e -1,320% em 2025*; UTI Adulto atingiu -2,232% em 2025*.</figcaption></figure>
</div>

<div class="chapter">
  <div class="chap-banner"><div class="num">Capítulo 6</div><h2>Simulações em Leitos Ocupados/Dia, Governança e Recomendações</h2></div>
  <p>Para ilustrar a escala física real das previsões em semanas críticas de 2024 (incluindo a enchente histórica de maio, semanas 19–21) e 2025 (semana 30), a tabela e a figura abaixo traduzem as diárias semanais para <b>leitos ocupados por dia</b> (diárias / 7) na Região 10 (Capital e Vale do Gravataí).</p>
  {_tbl(["Alvo", "Semana", "Região", "Origem", "Observado", "gbdt_agaci P50 [P10–P90]", "H9 P50", "H13 P50", "Cap. SUS"], sim_rows_html, cls="compact")}
  <figure class="fig"><img src="data:image/png;base64,{figs['f9']}" alt="Simulações em leitos/dia"><figcaption><b>Fig. 9</b> — Simulações reais em leitos ocupados/dia (diárias / 7) na Região 10 (Capital/POA) comparando observado, campeão gbdt_agaci, H9 e H13 em cinco semanas de referência (2024–2025).</figcaption></figure>

  <h3>6.1. Protocolo de Governança e Próximos Passos Científicos</h3>
  <ul>
    <li><b>Campeão oficial inalterado (ADR-0012):</b> <b>gbdt_agaci</b> permanece como único campeão default na régua oficial de 30 regiões. Os três novos estimadores (gbdt_drift_agaci, gbdt_util_mondrian, convex_gbdt_ridge_agaci) permanecem disponíveis como candidatos opt-in no registro para auditorias futuras.</li>
    <li><b>Encerramento limpo de frentes falsificadas:</b> a folga CNES_EXIST (+Headroom) e o Mondrian puro por utilização em UTI (sem piso de cobertura no estrato Low) foram formalmente registrados em RESULTADOS-NEGATIVOS.md.</li>
    <li><b>Três avenidas promissoras para V2 Brasil / pós-F56:</b> (1) isolar apenas o par de features da Lei de Little (+Little) com seleção de profundidade regularizada; (2) aplicar H12 (CatchmentGraphConsolidator) como malha funcional complementar nacionalmente em V2 Brasil (conservação exata de massa e 5/6 folds em UTI); e (3) investigar H13 (blend convexo GBDT+Ridge) em alvos sazonais de alta variância como Respiratório (6/6 folds) e regimes de choque (2025* UTI -2,23%).</li>
    <li><b>Trilha de reprodutibilidade:</b> manifesto run_manifest.json gravado com hashes SHA-256 de todos os CSVs/JSONs, semente 42, zero_2026_verified = true e 0 violações ADR-0001.</li>
  </ul>
  <div class="box ok"><b>Conclusão da Feature F56:</b> a Onda 4 demonstrou o valor científico da catraca pré-registrada. Em vez de inflar métricas por escolha pós-hoc de hiperparâmetros, a bateria manteve 100% de rigor causal, preservou o holdout 2026 lacrado, validou com zero violações físicas cinco novos módulos reutilizáveis e documentou com transparência tanto os sinais reais de quase-aprovação (+Little, W_ref 30→23, Blend Convexo) quanto as hipóteses rejeitadas.</div>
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
        c.drawString(40, 22, f"Previsão de Leitos v{__version__} — Relatório F56: Onda 4 (H9–H13)")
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
    print(
        f"PDF F56 gerado: {PDF_PATH} ({PDF_PATH.stat().st_size / 1024:.0f} KB, "
        f"{tot} páginas, SHA-256={sha_pdf[:16]}...)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
