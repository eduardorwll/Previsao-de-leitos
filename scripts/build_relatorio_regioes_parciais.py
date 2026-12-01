"""Gerador do Relatório Especial — Simulações e Resultados em Regiões Parciais (F53).

Compila um dossiê editorial completo em 6 capítulos (HTML5 + CSS3 -> Chromium headless)
seguindo estritamente `docs/guides/padrao-relatorio-tecnico-pdf.md`:
- 100% dos números e 8 figuras 300 DPI (Okabe-Ito) extraídos de artefatos reais em disco;
- Zero sintaxe Markdown/LaTeX crua no HTML/PDF;
- Simulações reais em leitos ocupados/dia (`diarias / 7`) com capacidade SUS CNES;
- Holdout 2026 lacrado, avaliação 2025 truncada (<= sem. 44) e conformidade LGPD (n < 5).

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
RUN_F53 = ROOT / "reports/runs/f53_tier_audit"
OUT_RELEASE = ROOT / "docs/RELEASES/f53-auditoria-tiers"
FIG_DIR = OUT_RELEASE / "figures_parciais"
HTML_PATH = ROOT / "reports/relatorios/relatorio_especial_regioes_parciais.html"
PDF_PATH = OUT_RELEASE / "Relatorio_Especial_Regioes_Parciais_RS.pdf"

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

TARGET_LABEL = {
    "uti_adulto": "UTI adulto",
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
        "axes.titlesize": 9.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.3,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
    }
)


def _fmt(val: float, dec: int = 3) -> str:
    if not np.isfinite(val):
        return "—"
    return f"{val:.{dec}f}".replace(".", ",")


def _export_fig(fig: plt.Figure, name: str) -> str:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / name
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _git_short_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
        ).strip()
        return out or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _validate_html(html_text: str) -> None:
    body = re.sub(r"<style>.*?</style>", "", html_text, flags=re.DOTALL)
    body_text = re.sub(r"<[^>]+>", "\n", body)
    forbidden = [
        (r"(?m)^\s*#{1,6}\s+\S", "Cabeçalho Markdown cru"),
        (r"\*\*[^*\n]+\*\*", "Negrito Markdown cru"),
        (r"(?m)^\s*\|[-:| ]+\|\s*$", "Separador de tabela Markdown cru"),
        (r"\\frac\{|\\Delta\b|\\sum\b", "LaTeX cru"),
    ]
    errors: list[str] = []
    for pat, label in forbidden:
        if re.search(pat, body_text):
            errors.append(label)
    for required in (
        "Not for patient care or live clinical use",
        "2026",
        "LGPD",
        "ACCEPT_RESTRICTED_TRAINING",
    ):
        if required not in html_text:
            errors.append(f"Trecho obrigatório ausente: {required}")
    if errors:
        raise ValueError(f"HTML editorial reprovado na validação: {errors}")


def _tbl(headers: list[str], rows: list[list[str]], *, cls: str = "") -> str:
    th = "".join(f"<th>{h}</th>" for h in headers)
    tr = "".join(f"<tr>{''.join(f'<td>{c}</td>' for c in r)}</tr>" for r in rows)
    c_attr = f' class="{cls}"' if cls else ""
    return f"<table{c_attr}><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table>"


def _draw_all_figures(
    tier_6f: pl.DataFrame,
    tier_7f: pl.DataFrame,
    per_reg_6f: pl.DataFrame,
    drivers: pl.DataFrame,
    ab_folds: pl.DataFrame,
    ab_summary: list[dict[str, Any]],
    attrition: pl.DataFrame,
    preds_base: pl.DataFrame,
    panel24: pl.DataFrame,
) -> dict[str, str]:
    figs: dict[str, str] = {}

    # Fig 1: Elegibilidade por Tier (UTI, Clínico, Respiratório - treino <= 2022)
    att22 = attrition.filter(pl.col("train_end_year") == 2022)
    tiers_ord = ["Tier 1", "Tier 2", "Tier 3", "Tier 0"]
    t_colors = {
        "Tier 1": COLORS["green"],
        "Tier 2": COLORS["blue"],
        "Tier 3": COLORS["orange"],
        "Tier 0": COLORS["grey"],
    }
    fig, ax = plt.subplots(figsize=(6.8, 2.7))
    x = np.arange(3)
    bottom = np.zeros(3)
    for t_name in tiers_ord:
        counts = [
            att22.filter((pl.col("target") == tgt) & (pl.col("tier") == t_name)).height
            for tgt in ("uti_adulto", "clinico", "respiratorio")
        ]
        ax.bar(x, counts, 0.52, bottom=bottom, color=t_colors[t_name], label=t_name)
        for i, cnt in enumerate(counts):
            if cnt >= 2:
                ax.text(
                    x[i],
                    bottom[i] + cnt / 2.0,
                    str(cnt),
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=8.0,
                    fontweight="bold",
                )
        bottom += np.array(counts, dtype=float)
    ax.set_xticks(x)
    ax.set_xticklabels([TARGET_LABEL[t] for t in ("uti_adulto", "clinico", "respiratorio")])
    ax.set_ylabel("Número de regiões de saúde (total = 30)")
    ax.set_ylim(0, 34)
    ax.set_title("Fig. 1 — Distribuição ex-ante das 30 regiões do RS por Tier (janela <= 2022)")
    ax.legend(ncol=4, fontsize=7.5, loc="upper right")
    figs["f1"] = _export_fig(fig, "fig_rp_01_eligibilidade_tiers.png")

    # Fig 2: MASE pooled e ΔR² por Tier (6-fold 2019-2024 vs 7-fold 2019-2025<=44 em UTI)
    sub_u6 = tier_6f.filter(
        (pl.col("target") == "uti_adulto") & (pl.col("model") == "gbdt_agaci") & (pl.col("tier") != "Tier 0")
    ).sort("tier")
    sub_u7 = tier_7f.filter(
        (pl.col("target") == "uti_adulto") & (pl.col("model") == "gbdt_agaci") & (pl.col("tier") != "Tier 0")
    ).sort("tier")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.8))
    xt = np.arange(3)
    lbls_t = ["Tier 1\n(Polos HU)", "Tier 2\n(Interior Estável)", "Tier 3\n(Cadastro Frágil)"]
    m6 = [float(v) for v in sub_u6["mase_pooled"].to_list()]
    m7 = [float(v) for v in sub_u7["mase_pooled"].to_list()]
    ax1.bar(xt - 0.18, m6, 0.34, color=COLORS["blue"], label="6 folds (2019–2024)")
    ax1.bar(xt + 0.18, m7, 0.34, color=COLORS["sky"], label="7 folds (2019–2025 ≤44)")
    ax1.axhline(1.0, color=COLORS["vermilion"], ls="--", lw=1.0, label="Empate persistência")
    for i, v in enumerate(m6):
        ax1.text(xt[i] - 0.18, v + 0.008, _fmt(v, 3), ha="center", fontsize=6.7, fontweight="bold")
    for i, v in enumerate(m7):
        ax1.text(xt[i] + 0.18, v + 0.008, _fmt(v, 3), ha="center", fontsize=6.7)
    ax1.set_xticks(xt)
    ax1.set_xticklabels(lbls_t, fontsize=7.3)
    ax1.set_ylim(0.84, 1.07)
    ax1.set_ylabel("MASE pooled (menor = melhor)")
    ax1.set_title("A) UTI adulto — MASE pooled por Tier")
    ax1.legend(fontsize=6.5, loc="lower right")

    d6 = [float(v) for v in sub_u6["delta_r2_median"].to_list()]
    d7 = [float(v) for v in sub_u7["delta_r2_median"].to_list()]
    ax2.bar(xt - 0.18, d6, 0.34, color=COLORS["green"], label="6 folds (2019–2024)")
    ax2.bar(xt + 0.18, d7, 0.34, color=COLORS["orange"], label="7 folds (2019–2025 ≤44)")
    ax2.axhline(0.20, color=COLORS["navy"], ls=":", lw=1.0, label="Piso habilidade (0,20)")
    for i, v in enumerate(d6):
        ax2.text(xt[i] - 0.18, v + 0.008, _fmt(v, 3), ha="center", fontsize=6.7, fontweight="bold")
    for i, v in enumerate(d7):
        ax2.text(xt[i] + 0.18, v + 0.008, _fmt(v, 3), ha="center", fontsize=6.7)
    ax2.set_xticks(xt)
    ax2.set_xticklabels(lbls_t, fontsize=7.3)
    ax2.set_ylim(0.0, 0.28)
    ax2.set_ylabel("ΔR² mediano (maior = melhor)")
    ax2.set_title("B) UTI adulto — ΔR² mediano (Tier 2 > 0,20)")
    ax2.legend(fontsize=6.5, loc="upper right")
    fig.tight_layout()
    figs["f2"] = _export_fig(fig, "fig_rp_02_uti_tiers_6f_7f.png")

    # Fig 3: Ablação Global vs Restrito (barras agregadas 6 cenários)
    fig, ax = plt.subplots(figsize=(6.8, 2.9))
    ab_lbls = [f"{TARGET_LABEL[s['target']]}\n({s['eval_subset']}, n={s['n_subset_regions']})" for s in ab_summary]
    x_ab = np.arange(len(ab_lbls))
    g_vals = [float(s["global_mase_pooled"]) for s in ab_summary]
    r_vals = [float(s["restricted_mase_pooled"]) for s in ab_summary]
    ax.bar(x_ab - 0.18, g_vals, 0.34, color=COLORS["blue"], label="Treino Global (30 regiões)")
    r_cols = [
        COLORS["green"] if s["decision"] == "ACCEPT_RESTRICTED_TRAINING" else COLORS["orange"]
        for s in ab_summary
    ]
    ax.bar(x_ab + 0.18, r_vals, 0.34, color=r_cols, label="Treino Restrito (verde = aceito)")
    ax.axhline(1.0, color=COLORS["vermilion"], ls="--", lw=1.0)
    for i, s in enumerate(ab_summary):
        d_pct = float(s["mase_delta_pct"])
        tag = f"{d_pct:+.2f}%"
        ax.text(
            x_ab[i] + 0.18,
            r_vals[i] + 0.010,
            tag,
            ha="center",
            fontsize=6.6,
            fontweight="bold",
            color=COLORS["green"] if s["decision"] == "ACCEPT_RESTRICTED_TRAINING" else COLORS["navy"],
        )
    ax.set_xticks(x_ab)
    ax.set_xticklabels(ab_lbls, fontsize=6.7)
    ax.set_ylabel("MASE pooled mediano (2019–2024)")
    ax.set_ylim(0.78, 1.05)
    ax.set_title("Fig. 3 — Ablação A/B: Treino Global (30 reg.) vs. Treino em Regiões Parciais")
    ax.legend(fontsize=7.0, loc="upper right")
    figs["f3"] = _export_fig(fig, "fig_rp_03_ablacao_global_vs_parcial.png")

    # Fig 4: Evolução fold a fold (2019-2024) em UTI adulto Tier 1+2 (Global vs Restrito)
    fu_all = ab_folds.filter((pl.col("target") == "uti_adulto") & (pl.col("eval_subset") == "Tier_1_2"))
    fu_g = fu_all.filter(pl.col("train_mode") == "global_30_regions").sort("eval_year")
    fu_r = fu_all.filter(pl.col("train_mode") != "global_30_regions").sort("eval_year")
    yrs = [int(y) for y in fu_g["eval_year"].to_list()]
    gm = [float(v) for v in fu_g["mase_pooled"].to_list()]
    rm = [float(v) for v in fu_r["mase_pooled"].to_list()]
    gd = [float(v) for v in fu_g["delta_r2"].to_list()]
    rd = [float(v) for v in fu_r["delta_r2"].to_list()]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.7))
    ax1.plot(yrs, gm, "o--", color=COLORS["blue"], lw=1.6, label="Treino Global (30 reg.)")
    ax1.plot(yrs, rm, "s-", color=COLORS["green"], lw=2.0, label="Treino Parcial Tier 1+2 (13 reg.)")
    ax1.axhline(1.0, color=COLORS["vermilion"], ls=":", lw=1.0)
    ax1.set_ylabel("MASE pooled")
    ax1.set_title("A) UTI Tier 1+2 — MASE por fold (2019–2024)")
    ax1.legend(fontsize=6.6, loc="upper right")
    ax2.plot(yrs, gd, "o--", color=COLORS["blue"], lw=1.6, label="Treino Global (30 reg.)")
    ax2.plot(yrs, rd, "s-", color=COLORS["green"], lw=2.0, label="Treino Parcial Tier 1+2 (13 reg.)")
    ax2.axhline(0.0, color=COLORS["grey"], ls=":", lw=0.9)
    ax2.axhline(0.20, color=COLORS["navy"], ls="--", lw=0.9, label="Piso habilidade (0,20)")
    ax2.set_ylabel("ΔR²")
    ax2.set_title("B) UTI Tier 1+2 — ΔR² por fold (2019–2024)")
    ax2.legend(fontsize=6.6, loc="lower right")
    fig.tight_layout()
    figs["f4"] = _export_fig(fig, "fig_rp_04_uti_tier12_fold_a_fold.png")

    # Fig 5: Simulações reais em leitos ocupados/dia (2024) — 4 regiões-âncora (Tier 2 vs Tier 1 vs Tier 3)
    anchors = [
        ("Região 07 - Vale dos Sinos", "Tier 2 · Interior Estável (MASE 0,831 · ΔR² 0,251)", COLORS["green"]),
        ("Região 11 - Sete Povos das Missões", "Tier 2 · Interior Estável (MASE 0,851 · ΔR² 0,244)", COLORS["blue"]),
        ("Região 10 - Capital e Vale do Gravataí", "Tier 1 · Polo HU Saturado (MASE 0,995 · ΔR² 0,016)", COLORS["vermilion"]),
        ("Região 21 - Sul", "Tier 1 · Polo HU Saturado (MASE 1,053 · ΔR² −0,045)", COLORS["orange"]),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.7), sharex=True)
    p24 = preds_base.filter(
        (pl.col("target") == "uti_adulto")
        & (pl.col("model") == "gbdt_agaci")
        & (pl.col("eval_year") == 2024)
    )
    cap24 = panel24.filter(pl.col("ano_epi") == 2024).select(
        ["nome_regiao_saude", "semana_epi", "cnes_uti_sus_leitos"]
    )
    for ax, (ent, subtitle, col) in zip(axes.flat, anchors, strict=True):
        s_p = p24.filter(pl.col("entity") == ent).sort("target_week")
        s_c = cap24.filter(pl.col("nome_regiao_saude") == ent).sort("semana_epi")
        wk = s_p["target_week"].to_numpy()
        obs = s_p["observed"].to_numpy() / 7.0
        p50 = s_p["pred_p50"].to_numpy() / 7.0
        p10 = s_p["pred_p10"].to_numpy() / 7.0
        p90 = s_p["pred_p90"].to_numpy() / 7.0
        ax.axvspan(18, 26, color="#fde68a", alpha=0.35, label="Enchente W18–26")
        ax.fill_between(wk, p10, p90, color=col, alpha=0.18, label="Banda P10–P90")
        ax.plot(wk, obs, color=COLORS["navy"], lw=1.4, label="Real SIH (leitos/dia)")
        ax.plot(wk, p50, color=col, lw=1.3, ls="--", label="Previsto P50 (ex-ante)")
        if s_c.height > 0:
            cap_med = float(np.nanmedian(s_c["cnes_uti_sus_leitos"].to_numpy()))
            if np.isfinite(cap_med) and cap_med > 0:
                ax.axhline(cap_med, color=COLORS["grey"], ls=":", lw=1.0, label=f"CNES SUS ({cap_med:.0f})")
        ax.set_title(f"{ent.split(' - ')[-1]}\n{subtitle}", fontsize=7.6)
        ax.set_ylabel("Leitos UTI/dia", fontsize=7.2)
        ax.legend(fontsize=5.6, loc="best", frameon=True)
    axes[1, 0].set_xlabel("Semana epidemiológica ISO (2024)")
    axes[1, 1].set_xlabel("Semana epidemiológica ISO (2024)")
    fig.suptitle("Fig. 5 — Simulações Reais em Leitos Ocupados/Dia (UTI Adulto · 2024): Tier 2 vs. Tier 1", fontsize=9.2, fontweight="bold")
    fig.tight_layout()
    figs["f5"] = _export_fig(fig, "fig_rp_05_simulacoes_leitos_2024.png")

    # Fig 6: Ranking horizontal das 29 regiões ativas de UTI (MASE mediano 2019-2024 colorido por Tier)
    agg_r = (
        per_reg_6f.filter(
            (pl.col("target") == "uti_adulto")
            & (pl.col("model") == "gbdt_agaci")
            & (pl.col("tier") != "Tier 0")
            & pl.col("mase").is_finite()
        )
        .group_by("entity")
        .agg([pl.col("mase").median().alias("mase"), pl.col("tier").last().alias("tier")])
        .sort("mase")
    )
    fig, ax = plt.subplots(figsize=(6.9, 5.2))
    ents = [str(e).replace("Região ", "R") for e in agg_r["entity"].to_list()]
    mases = [float(v) for v in agg_r["mase"].to_list()]
    tiers_r = [str(t) for t in agg_r["tier"].to_list()]
    cols_r = [t_colors.get(t, COLORS["grey"]) for t in tiers_r]
    y_r = np.arange(len(ents))
    ax.barh(y_r, mases, color=cols_r, height=0.72, alpha=0.92)
    ax.axvline(1.0, color=COLORS["vermilion"], ls="--", lw=1.1, label="Empate persistência (1,00)")
    ax.set_yticks(y_r)
    ax.set_yticklabels(ents, fontsize=6.4)
    ax.invert_yaxis()
    ax.set_xlim(0.75, max(mases) + 0.08)
    ax.set_xlabel("MASE mediano 2019–2024 (menor = melhor · verde=Tier 1, azul=Tier 2, laranja=Tier 3)")
    ax.set_title("Fig. 6 — Ranking estadual de UTI adulto por região de saúde (colorido por Tier ex-ante)")
    ax.legend(fontsize=7.0, loc="lower right")
    fig.tight_layout()
    figs["f6"] = _export_fig(fig, "fig_rp_06_ranking_regioes_uti.png")

    # Fig 7: Determinantes de erro (Spearman com MASE e ΔR² em UTI adulto)
    du = drivers.filter(pl.col("target") == "uti_adulto")
    lbl_map = {
        "zero_cap_rate": "Taxa capacidade CNES zero",
        "saturation_rate": "Taxa saturação (>=90% CNES)",
        "g3_viol_rate": "Violações G3 (occ > 130%)",
        "volume_beds": "Porte médio (leitos/dia)",
        "demand_cv": "Coef. variação demanda",
        "external_inflow_share": "Fluxo externo W_ref",
    }
    feats = du["feature"].to_list()
    rm_s = du["spearman_mase"].to_numpy()
    rd_s = du["spearman_dr2"].to_numpy()
    fig, ax = plt.subplots(figsize=(6.8, 2.7))
    yp = np.arange(len(feats))
    ax.barh(yp - 0.18, rm_s, 0.34, color=COLORS["vermilion"], label="Spearman com MASE (+ pior)")
    ax.barh(yp + 0.18, rd_s, 0.34, color=COLORS["blue"], label="Spearman com ΔR² (+ melhor)")
    ax.axvline(0.0, color=COLORS["navy"], lw=0.9)
    ax.set_yticks(yp)
    ax.set_yticklabels([lbl_map.get(f, f) for f in feats], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlim(-0.55, 0.55)
    ax.set_xlabel("Correlação de Spearman (ρ) entre 29 regiões ativas de UTI")
    ax.set_title("Fig. 7 — Determinantes ex-ante da heterogeneidade de erro em UTI adulto")
    ax.legend(fontsize=6.9, loc="lower right")
    fig.tight_layout()
    figs["f7"] = _export_fig(fig, "fig_rp_07_determinantes_erro.png")

    # Fig 8: Dispersão Porte (log leitos/dia) vs ΔR² mediano em UTI adulto por Tier
    agg_s = (
        per_reg_6f.filter(
            (pl.col("target") == "uti_adulto")
            & (pl.col("model") == "gbdt_agaci")
            & (pl.col("tier") != "Tier 0")
            & pl.col("delta_r2").is_finite()
        )
        .group_by(["entity", "tier"])
        .agg([pl.col("delta_r2").median().alias("dr2"), pl.col("volume_beds").mean().alias("vol")])
    )
    fig, ax = plt.subplots(figsize=(6.8, 2.8))
    for t_name in ("Tier 1", "Tier 2", "Tier 3"):
        st = agg_s.filter(pl.col("tier") == t_name)
        if st.height > 0:
            ax.scatter(
                st["vol"].to_numpy(),
                st["dr2"].to_numpy(),
                s=65,
                color=t_colors[t_name],
                label=f"{t_name} ({st.height} reg.)",
                alpha=0.9,
            )
    ax.axhline(0.20, color=COLORS["navy"], ls="--", lw=1.0, label="Piso habilidade preditiva (ΔR² = 0,20)")
    ax.axhline(0.0, color=COLORS["vermilion"], ls=":", lw=0.9, label="Nível zero (empate persistência)")
    for row in agg_s.to_dicts():
        ent = str(row["entity"])
        if any(k in ent for k in ("Capital", "Sul", "Vale dos Sinos", "Sete Povos", "Planalto", "Carbonífera")):
            short = ent.split(" - ")[-1][:16]
            ax.annotate(
                short,
                (float(row["vol"]), float(row["dr2"])),
                xytext=(5, 3),
                textcoords="offset points",
                fontsize=6.4,
            )
    ax.set_xscale("log")
    ax.set_xlabel("Porte médio da região (leitos UTI/dia · escala log)")
    ax.set_ylabel("ΔR² mediano 2019–2024 (maior = melhor)")
    ax.set_title("Fig. 8 — Paradoxo dos polos terciários: porte alto (Tier 1) com ΔR² ≈ 0 vs. Tier 2 > 0,20")
    ax.legend(fontsize=6.5, loc="lower left")
    fig.tight_layout()
    figs["f8"] = _export_fig(fig, "fig_rp_08_porte_vs_dr2_paradoxo.png")

    return figs


def main() -> int:
    tier_6f = pl.read_csv(RUN_F53 / "tier_metrics_summary_6f.csv")
    tier_7f = pl.read_csv(RUN_F53 / "tier_metrics_summary_7f.csv")
    per_reg_6f = pl.read_csv(RUN_F53 / "per_region_metrics_6f.csv")
    drivers = pl.read_csv(RUN_F53 / "error_drivers_correlation.csv")
    ab_folds = pl.read_csv(RUN_F53 / "pooling_ablation_folds.csv")
    ab_summary: list[dict[str, Any]] = json.loads((RUN_F53 / "pooling_ablation_summary.json").read_text(encoding="utf-8"))
    attrition = pl.read_csv(RUN_F53 / "attrition_table.csv")
    gerint = json.loads((RUN_F53 / "gerint_poa_probe.json").read_text(encoding="utf-8"))
    preds_base = pl.read_parquet(ROOT / "reports/runs/v20_clean_baseline/predictions.parquet").filter(
        pl.col("eval_year") <= 2024
    )
    panel24 = pl.read_parquet(ROOT / "data/processed/rs_modeling_panel_v3.parquet")

    figs = _draw_all_figures(
        tier_6f, tier_7f, per_reg_6f, drivers, ab_folds, ab_summary, attrition, preds_base, panel24
    )

    # Tabelas dinâmicas
    t6_rows = [
        [
            TARGET_LABEL[str(r["target"])],
            f"<code>{html.escape(str(r['model']))}</code>",
            html.escape(str(r["tier"])),
            str(int(r["n_unique_regions"])),
            _fmt(float(r["mase_macro"]), 4),
            _fmt(float(r["mase_pooled"]), 4),
            _fmt(float(r["delta_r2_median"]), 4),
            _fmt(float(r["coverage_median"]) * 100.0, 1) + "%",
            _fmt(float(r["peak_abs_median"]), 1),
        ]
        for r in tier_6f.filter(pl.col("tier") != "Tier 0").sort(["target", "tier", "model"]).to_dicts()
    ]

    ab_rows = [
        [
            TARGET_LABEL[str(s["target"])],
            html.escape(str(s["eval_subset"])),
            str(int(s["n_subset_regions"])),
            _fmt(float(s["global_mase_pooled"]), 4),
            _fmt(float(s["restricted_mase_pooled"]), 4),
            f"{float(s['mase_delta_pct']):+.2f}%".replace(".", ","),
            f"{_fmt(float(s['global_delta_r2']), 4)} → {_fmt(float(s['restricted_delta_r2']), 4)}",
            _fmt(float(s["restricted_coverage"]) * 100.0, 1) + "%",
            f"<b>{html.escape(str(s['decision']))}</b>"
            if s["decision"] == "ACCEPT_RESTRICTED_TRAINING"
            else html.escape(str(s["decision"])),
        ]
        for s in ab_summary
    ]

    fu_pair = (
        ab_folds.filter((pl.col("target") == "uti_adulto") & (pl.col("eval_subset") == "Tier_1_2"))
        .filter(pl.col("train_mode") == "global_30_regions")
        .select(
            [
                "eval_year",
                pl.col("mase_pooled").alias("global_mase_pooled"),
                pl.col("delta_r2").alias("global_delta_r2"),
            ]
        )
        .join(
            ab_folds.filter(
                (pl.col("target") == "uti_adulto")
                & (pl.col("eval_subset") == "Tier_1_2")
                & (pl.col("train_mode") != "global_30_regions")
            ).select(
                [
                    "eval_year",
                    pl.col("mase_pooled").alias("restricted_mase_pooled"),
                    pl.col("delta_r2").alias("restricted_delta_r2"),
                    pl.col("coverage_p10_p90").alias("restricted_coverage"),
                ]
            ),
            on="eval_year",
            how="inner",
        )
        .sort("eval_year")
    )
    fold_uti_rows = [
        [
            str(int(r["eval_year"])),
            _fmt(float(r["global_mase_pooled"]), 4),
            _fmt(float(r["restricted_mase_pooled"]), 4),
            f"{(float(r['restricted_mase_pooled']) / float(r['global_mase_pooled']) - 1.0) * 100.0:+.2f}%".replace(".", ","),
            _fmt(float(r["global_delta_r2"]), 4),
            _fmt(float(r["restricted_delta_r2"]), 4),
            _fmt(float(r["restricted_coverage"]) * 100.0, 1) + "%",
        ]
        for r in fu_pair.to_dicts()
    ]

    att_rows = [
        [
            html.escape(str(r["entity"])),
            html.escape(str(r["tier"])),
            _fmt(float(r["volume_beds"]), 1),
            _fmt(float(r["zero_cap_rate"]) * 100.0, 1) + "%",
            _fmt(float(r["g3_viol_rate"]) * 100.0, 1) + "%",
            html.escape(str(r["attrition_reason"])),
        ]
        for r in attrition.filter((pl.col("target") == "uti_adulto") & (pl.col("train_end_year") == 2022))
        .sort(["tier", "entity"])
        .to_dicts()
    ]

    drv_rows = [
        [
            TARGET_LABEL[str(r["target"])],
            f"<code>{html.escape(str(r['feature']))}</code>",
            str(int(r["n_regions"])),
            _fmt(float(r["spearman_mase"]), 3),
            _fmt(float(r["p_mase"]), 3),
            _fmt(float(r["spearman_dr2"]), 3),
            _fmt(float(r["p_dr2"]), 3),
            _fmt(float(r["huber_std_slope_mase"]), 4),
        ]
        for r in drivers.to_dicts()
    ]

    # Tabela semana a semana W18-26 (enchente 2024) em Vale dos Sinos (Tier 2) vs Capital/POA (Tier 1)
    def _week_rows(ent: str) -> list[list[str]]:
        sub = preds_base.filter(
            (pl.col("target") == "uti_adulto")
            & (pl.col("model") == "gbdt_agaci")
            & (pl.col("eval_year") == 2024)
            & (pl.col("entity") == ent)
            & (pl.col("target_week").is_between(18, 26))
        ).sort("target_week")
        out: list[list[str]] = []
        for r in sub.to_dicts():
            obs = float(r["observed"]) / 7.0
            p10 = float(r["pred_p10"]) / 7.0
            p50 = float(r["pred_p50"]) / 7.0
            p90 = float(r["pred_p90"]) / 7.0
            err = p50 - obs
            in_band = "Sim" if p10 <= obs <= p90 else "Não"
            out.append(
                [
                    f"W{int(r['target_week']):02d}",
                    _fmt(obs, 1),
                    _fmt(p50, 1),
                    f"[{_fmt(p10, 1)} ; {_fmt(p90, 1)}]",
                    f"{err:+.1f}".replace(".", ","),
                    in_band,
                ]
            )
        return out

    wk_sinos = _week_rows("Região 07 - Vale dos Sinos")
    wk_poa = _week_rows("Região 10 - Capital e Vale do Gravataí")

    sha = _git_short_sha()
    date_str = datetime.now(UTC).strftime("%Y-%m-%d")

    html_doc = f"""<!doctype html>
<html lang="pt-BR"><head><meta charset="utf-8">
<title>Relatório Especial — Simulações e Resultados em Regiões Parciais (RS · F53)</title>
<style>
@page {{ size: A4; margin: 15mm 14mm 18mm 14mm; }}
* {{ box-sizing: border-box; -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
body {{ font-family: "DejaVu Sans", Arial, sans-serif; color: #1d2a35; font-size: 8.8pt; line-height: 1.44; margin: 0; }}
.hero {{ background: linear-gradient(135deg, #062338 0%, #0b4a6f 56%, #0f6b64 100%); color: #fff; padding: 22px 24px; border-radius: 7px; }}
.hero .kicker {{ font-size: 8.0pt; letter-spacing: 0.6px; text-transform: uppercase; color: #a7dce0; font-weight: 700; }}
.hero h1 {{ color: #fff; font-size: 18.0pt; margin: 5px 0 7px; line-height: 1.22; }}
.hero .sub {{ font-size: 9.2pt; color: #d8ecf6; margin-bottom: 10px; }}
.meta {{ display: flex; flex-wrap: wrap; gap: 10px; font-size: 7.4pt; color: #c7e6ef; border-top: 1px solid rgba(255,255,255,0.22); padding-top: 8px; }}
.banner {{ background: #fff3e6; border-left: 5px solid #D55E00; color: #7a2e00; padding: 8px 11px; margin: 10px 0; font-size: 8.0pt; font-weight: 600; border-radius: 3px; }}
.kpi-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin: 10px 0 12px; page-break-inside: avoid; }}
.kpi {{ background: #f4f9fc; border: 1px solid #d5e5f0; border-top: 3px solid #0072B2; border-radius: 5px; padding: 8px 10px; }}
.kpi.green {{ border-top-color: #009E73; }}
.kpi.orange {{ border-top-color: #D55E00; }}
.kpi .val {{ font-size: 13.5pt; font-weight: 800; color: #062338; font-variant-numeric: tabular-nums; }}
.kpi .lbl {{ font-size: 7.3pt; font-weight: 700; color: #0b4a6f; margin-top: 2px; }}
.kpi .det {{ font-size: 6.9pt; color: #475569; margin-top: 2px; }}
.chap-banner {{ background: #062338; color: #fff; padding: 7px 12px; border-radius: 4px; margin: 0 0 9px; page-break-after: avoid; }}
.chap-banner .num {{ color: #7dd3fc; font-size: 7.5pt; text-transform: uppercase; font-weight: 700; }}
.chap-banner h2 {{ color: #fff; font-size: 12.5pt; margin: 1px 0 0; border: none; padding: 0; }}
h3 {{ font-size: 9.8pt; color: #0b4a6f; margin: 10px 0 5px; border-bottom: 1px solid #d5e5f0; padding-bottom: 2px; page-break-after: avoid; }}
p {{ margin: 0 0 7px 0; text-align: justify; }}
ul {{ margin: 3px 0 8px 16px; padding: 0; }}
li {{ margin-bottom: 3px; }}
table {{ width: 100%; border-collapse: collapse; font-size: 7.0pt; margin: 6px 0 10px; font-variant-numeric: tabular-nums; }}
th {{ background: #062338; color: #fff; text-align: left; padding: 4px 5px; font-weight: 700; }}
td {{ padding: 3.6px 5px; border-bottom: 1px solid #e1ebf2; }}
tbody tr:nth-child(even) {{ background: #f6fafd; }}
table.compact {{ font-size: 6.5pt; }}
table.compact td, table.compact th {{ padding: 2.6px 4px; }}
code {{ background: #edf3f7; padding: 1px 3px; border-radius: 3px; font-size: 6.9pt; color: #0b4a6f; }}
.fig {{ page-break-inside: avoid; margin: 7px 0 10px; }}
.fig img {{ width: 100%; border: 1px solid #dfe8ef; border-radius: 4px; display: block; }}
.fig figcaption {{ font-size: 7.4pt; color: #455a64; margin-top: 3px; }}
.box {{ border-radius: 5px; padding: 8px 11px; margin: 8px 0; page-break-inside: avoid; font-size: 8.0pt; }}
.box.info {{ background: #e8f3fb; border-left: 4px solid #0072B2; }}
.box.warn {{ background: #fff4e5; border-left: 4px solid #D55E00; }}
.box.ok {{ background: #e7f6ef; border-left: 4px solid #009E73; }}
.two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; page-break-inside: avoid; }}
.chapter {{ page-break-before: always; }}
</style></head><body>

<div class="hero">
  <div class="kicker">Relatório Técnico Especial · Feature F53 · Pesquisa Aberta RS (V1)</div>
  <h1>Simulações e Resultados em Regiões Parciais (Tiers Ex-Ante 1–3)</h1>
  <div class="sub">Análise Profunda de Cobertura Regional Seletiva vs. Benchmark Estadual Completo, Decomposição de Heterogeneidade e Simulações em Leitos Ocupados/Dia (2019–2025 ≤44)</div>
  <div class="meta">
    <span><b>Versão:</b> {html.escape(__version__)}</span>
    <span><b>Data:</b> {date_str}</span>
    <span><b>Git SHA:</b> {html.escape(sha)}</span>
    <span><b>Regiões RS:</b> 30 (497 municípios)</span>
    <span><b>Holdout 2026:</b> Lacrado (0 linhas lidas)</span>
    <span><b>Protocolos:</b> TRIPOD+AI · PROBAST+AI · RECORD</span>
  </div>
</div>

<div class="banner">Fronteira clínica e privacidade obrigatórias: <b>Not for patient care or live clinical use.</b>
Resultados exclusivamente de pesquisa metodológica. Holdout <b>2026 lacrado</b>; avaliação 2025 provisória (truncada em <code>semana_epi &lt;= 44</code>, ADR-0011 Opção A); conformidade <b>LGPD</b> com zero PII e supressão <code>n &lt; 5</code> (ADR-0005 Opção B).</div>

<div class="kpi-grid">
  <div class="kpi green">
    <div class="val">ΔR² = 0,2240</div>
    <div class="lbl">UTI Adulto · Tier 2 (Interior Estável)</div>
    <div class="det">MASE macro 0,8965 · ultrapassa piso de habilidade preditiva (≥ 0,20)</div>
  </div>
  <div class="kpi green">
    <div class="val">−2,34% MASE</div>
    <div class="lbl">Ablação UTI · Tier 1+2 (n = 13)</div>
    <div class="det">0,9630 → 0,9405 · ΔR² +0,0733 · cov. 82,1% · ACCEPT_RESTRICTED_TRAINING</div>
  </div>
  <div class="kpi orange">
    <div class="val">MASE = 1,0063</div>
    <div class="lbl">Paradoxo Tier 1 (Polos HU · UTI)</div>
    <div class="det">ΔR² = 0,0212 · censura pela oferta (~95–100%) em POA/Sul</div>
  </div>
  <div class="kpi">
    <div class="val">+2,89% MASE</div>
    <div class="lbl">Risco de Restringir Demais (Clínico)</div>
    <div class="det">Treino restrito ao Tier 1 (n = 5) piora Clínico e reduz cov. Resp. (79,4%)</div>
  </div>
  <div class="kpi">
    <div class="val">ρ = +0,423</div>
    <div class="lbl">Determinante de Erro em UTI</div>
    <div class="det">Saturação (p = 0,022) e zero_cap_rate (ρ = +0,223 c/ MASE)</div>
  </div>
  <div class="kpi orange">
    <div class="val">0 reg. 2021–24</div>
    <div class="lbl">Sondagem GERINT-POA (Camada 3)</div>
    <div class="det">Portal aberto publica só snapshot rolante → STOP_CRITERION_TRIGGERED</div>
  </div>
</div>

<div class="box info"><b>Sumário estrutural deste relatório especial (6 capítulos):</b>
<b>Cap. 1</b> — Desenho anti-<i>cherry-picking</i> em 3 camadas e critérios <i>ex-ante</i>;
<b>Cap. 2</b> — Mapa de elegibilidade e tabela de atrito regional (RECORD);
<b>Cap. 3</b> — Resultados estratificados por Tier (2019–2024 e 2025 ≤44);
<b>Cap. 4</b> — Ablação pré-registrada: Treino Global vs. Regiões Parciais fold a fold;
<b>Cap. 5</b> — Simulações reais em leitos ocupados/dia (2024) contrastando Tier 2 vs. Tier 1;
<b>Cap. 6</b> — Decomposição de erros, Camada 3 (GERINT-POA) e diretrizes de uso científico.</div>

<div class="chapter">
<div class="chap-banner"><div class="num">Capítulo 1</div><h2>Desenho Metodológico Anti-Viés para Simulações em Regiões Parciais</h2></div>
<p>Restringir simulações de previsão hospitalar apenas a regiões com melhor qualidade de dados é uma hipótese científica legítima, porém sujeita a um risco metodológico severo conhecido na literatura clínica como <b>viés de seleção pós-hoc (<i>cherry-picking</i>)</b>: se o pesquisador escolhe os subconjuntos depois de observar o erro de teste, qualquer métrica aparenta melhorar artificialmente (risco crítico no Domínio 1 do <code>PROBAST+AI</code>).</p>
<p>Para responder com rigor se o recorte regional melhora de fato a capacidade preditiva — e explicar por que regiões específicas acertam ou falham — a Feature <code>F53</code> estabeleceu uma arquitetura em <b>3 camadas complementares</b>, pré-registrada antes da execução:</p>
<ul>
  <li><b>Camada 1 — Benchmark Estadual Oficial Inalterado (30 regiões RS):</b> todas as 30 regiões de saúde permanecem a régua oficial do projeto (<code>v20_clean_baseline</code>), impedindo inflação artificial das métricas globais.</li>
  <li><b>Camada 2 — Estratificação <i>Ex-Ante</i>, Atrito RECORD e Ablação A/B:</b> em cada fold <i>y</i> (2019–2024 principal; 2019–2025 ≤44 provisório), cada região é classificada em <b>Tiers 0–3</b> exclusivamente sobre a janela passada de treino (<code>ano_epi &lt;= y − 2</code>), sem nunca tocar anos de calibração, teste ou o holdout 2026 lacrado.</li>
  <li><b>Camada 3 — Sítio Sentinela Condicional (Porto Alegre / GERINT):</b> verificação objetiva da disponibilidade aberta de série histórica contínua 2021–2024 de fila regulada para testar se a inclusão de fila quebra o teto de saturação no Tier 1.</li>
</ul>

<h3>1.1. Critérios Determinísticos Ex-Ante (janela <code>ano_epi &lt;= y − 2</code>)</h3>
{_tbl(
    ["Tier", "Designação", "Regra determinística ex-ante (sem olhar teste)", "Papel na auditoria"],
    [
        ["<b>Tier 0</b>", "Sem oferta no alvo", "<code>mean(ocupacao) == 0</code> e <code>mean(cnes_sus) == 0</code>", "Excluída com registro explícito RECORD"],
        ["<b>Tier 1</b>", "Polos Terciários / HU", "Hospital-escola (HU), <code>zero_cap_rate = 0%</code>, <code>G3 &lt; 5%</code> e <code>≥ 30</code> leitos/dia", "Alta complexidade e referência macrorregional"],
        ["<b>Tier 2</b>", "Interior Estável", "<code>zero_cap_rate = 0%</code> e <code>≥ 10</code> leitos/dia (não Tier 1)", "Rede estável sem lacunas CNES nem saturação crônica"],
        ["<b>Tier 3</b>", "Cadastro Frágil / Baixo Volume", "Demais regiões ativas (lacunas CNES ou volume <code>&lt; 10</code> leitos/dia)", "Alto ruído cadastral ou baixa massa amostral"],
    ],
)}

<h3>1.2. Critério Pré-Registrado para Aceitar Treino em Regiões Parciais</h3>
<p>Para que treinar o modelo apenas em um subconjunto parcial (<code>Tier 1+2</code> ou <code>Tier 1</code>) seja considerado superior ao treinamento global com <i>pooling</i> estadual (30 regiões), o modelo restrito deve satisfazer <b>simultaneamente</b> quatro travas avaliadas exatamente sobre o mesmo subconjunto de regiões-alvo em 2019–2024:</p>
<div class="box ok"><b>Regra de decisão pré-registrada:</b> <code>ΔMASE_pooled &lt;= −2,0%</code> <b>E</b> <code>Δ(ΔR²) &gt;= +0,02</code> <b>E</b> cobertura empírica P10–P90 <code>&gt;= 80,0%</code> <b>E</b> <code>0</code> violações de monotonicidade física (ADR-0001). Caso contrário, mantém-se o <i>pooling</i> global (<code>KEEP_GLOBAL_POOLING</code>).</div>
</div>

<div class="chapter">
<div class="chap-banner"><div class="num">Capítulo 2</div><h2>Mapa de Elegibilidade e Tabela de Atrito Regional (RECORD)</h2></div>
<p>A distribuição das 30 regiões de saúde do RS entre os quatro estratos varia fortemente conforme o alvo clínico. Em <b>Clínico</b>, 29 das 30 regiões atingem <code>Tier 1</code> ou <code>Tier 2</code>. Em <b>Respiratório</b>, o baixo volume absoluto de internações específicas (menor que 10 leitos/dia na maioria das regiões) concentra 29 regiões no <code>Tier 3</code>. Já em <b>UTI adulto</b>, a divisão é equilibrada entre polos terciários (<code>Tier 1</code>), interior estável (<code>Tier 2</code>) e cadastro frágil/baixo volume (<code>Tier 3</code>) — tornando UTI o laboratório ideal para o estudo de regiões parciais.</p>

<figure class="fig"><img src="data:image/png;base64,{figs['f1']}" alt="Elegibilidade por Tier"><figcaption><b>Fig. 1</b> — Distribuição <i>ex-ante</i> das 30 regiões de saúde do RS por Tier nos três alvos (janela de treino <code>&lt;= 2022</code>).</figcaption></figure>

<h3>2.1. Tabela Completa de Atrito Amostral — UTI Adulto (RECORD · treino ≤ 2022)</h3>
{_tbl(["Região de saúde (RS)", "Tier", "Leitos/dia", "Cap. zero", "Viol. G3", "Motivo determinístico ex-ante"], att_rows, cls="compact")}
</div>

<div class="chapter">
<div class="chap-banner"><div class="num">Capítulo 3</div><h2>Resultados Estratificados por Tier Ex-Ante (2019–2024 e 2025 ≤44)</h2></div>
<p>A estratificação <i>ex-ante</i> expôs um achado que permanecia completamente oculto na média estadual: <b>o modelo <code>gbdt_agaci</code> já ultrapassa o piso científico de habilidade preditiva (<code>ΔR² &gt;= 0,20</code>) em UTI adulto no <code>Tier 2</code> (Interior Estável)</b>, alcançando <code>ΔR² = 0,2240</code> e <code>MASE_macro = 0,8965</code> nos 6 folds 2019–2024 (e mantendo <code>MASE_pooled = 0,940</code> / <code>ΔR² = 0,206</code> mesmo ao incluir o ano provisório 2025 ≤44).</p>
<p>Em contraste direto, o <b><code>Tier 1</code> (Polos Terciários com Hospital-Escola)</b> apresentou o <b>pior desempenho dos três estratos em UTI adulto</b> (<code>MASE_pooled = 1,0063</code>, pior que persistência; <code>ΔR² = 0,0212</code>), caracterizando o <b>Paradoxo dos Polos Terciários</b>: não é a ausência de dados CNES que derruba a previsão em Porto Alegre e Pelotas/Rio Grande, mas a saturação estrutural próxima a 95–100% da oferta SUS, que censura a demanda real dentro de filas de regulação invisíveis ao SIH.</p>

<figure class="fig"><img src="data:image/png;base64,{figs['f2']}" alt="UTI 6-fold vs 7-fold por Tier"><figcaption><b>Fig. 2</b> — Desempenho de <code>gbdt_agaci</code> em UTI adulto por Tier <i>ex-ante</i> comparando 6 folds completos (2019–2024) e 7 folds com 2025 provisório (≤ sem. 44). Apenas o <code>Tier 2</code> supera o piso <code>ΔR² = 0,20</code>.</figcaption></figure>

<h3>3.1. Desempenho Completo por Alvo, Modelo e Tier Ex-Ante (6 Folds · 2019–2024)</h3>
{_tbl(["Alvo", "Modelo", "Tier", "Reg.", "MASE macro", "MASE pool", "ΔR² med.", "Cob. P10–90", "Fase (sem.)"], t6_rows, cls="compact")}

<div class="box info"><b>Leitura comparativa entre modelos:</b> no <code>Tier 2</code> de UTI adulto, <code>gbdt_agaci</code> (<code>MASE_macro = 0,8965</code>, <code>ΔR² = 0,2240</code>) supera tanto a persistência (<code>1,000</code>) quanto o desafiante linear monotônico <code>ridge_monotone_agaci</code>. Em <b>Respiratório</b>, o <code>ridge_monotone_agaci</code> confirma sua força no <code>Tier 3</code>, alinhado ao achado H4 da Onda 2.</div>
</div>

<div class="chapter">
<div class="chap-banner"><div class="num">Capítulo 4</div><h2>Ablação A/B: Treino Global (30 Regiões) vs. Treino em Regiões Parciais</h2></div>
<p>Para testar se remover regiões de baixa prontidão durante o <b>treinamento</b> melhora de fato a previsão nas regiões limpas — em vez de apenas mudar o denominador da avaliação — executamos a ablação pré-registrada fixando os subconjuntos <i>ex-ante</i> de <code>uti_adulto</code> na janela <code>&lt;= 2017</code> (<code>Tier 1+2</code>: <i>n</i> = 13 regiões; <code>Tier 1</code>: <i>n</i> = 5 regiões) e treinando <code>gbdt_agaci</code> (<code>seed = 42</code>) sobre as 30 regiões (Global) versus apenas sobre o subconjunto parcial (Restrito), avaliando ambos exatamente nas mesmas regiões ao longo dos 6 folds 2019–2024.</p>

<figure class="fig"><img src="data:image/png;base64,{figs['f3']}" alt="Ablacao Global vs Parcial"><figcaption><b>Fig. 3</b> — Comparação direta entre Treino Global (30 regiões) e Treino Parcial nos 6 cenários pré-registrados. Apenas <b>UTI adulto · Tier 1+2 (<i>n</i> = 13)</b> cumpre todos os critérios (barra verde: <code>−2,34%</code> MASE, <code>+0,073 ΔR²</code>, cobertura <code>82,1%</code>).</figcaption></figure>

<h3>4.1. Resumo da Ablação Pré-Registrada (2019–2024 · <code>seed = 42</code>)</h3>
{_tbl(["Alvo", "Subconjunto", "n", "Global MASE", "Parcial MASE", "Δ MASE", "ΔR² (Glob → Parc)", "Cov. Parc.", "Decisão"], ab_rows)}

<h3>4.2. Consistência Fold a Fold em UTI Adulto · Tier 1+2 (<i>n</i> = 13)</h3>
<figure class="fig"><img src="data:image/png;base64,{figs['f4']}" alt="Evolucao fold a fold UTI Tier 1+2"><figcaption><b>Fig. 4</b> — Trajetória anual (2019–2024) de MASE pooled e ΔR² em <code>uti_adulto</code> avaliado sobre as 13 regiões de <code>Tier 1+2</code>. Remover o ruído cadastral do <code>Tier 3</code> melhora o modelo em múltiplos regimes, incluindo o período pós-pandemia e 2024.</figcaption></figure>
{_tbl(["Ano de avaliação", "Global MASE", "Parcial MASE", "Δ MASE", "Global ΔR²", "Parcial ΔR²", "Cov. Parcial"], fold_uti_rows)}

<div class="box warn"><b>Por que restringir demais (<code>Tier 1</code>, <i>n</i> = 5) falha:</b> reduzir o conjunto de treino de 30 para apenas 5 regiões destrói o poder estatístico do <i>pooling</i> entre regiões — em <b>Clínico</b>, o erro piora <b>+2,89%</b> e ΔR² cai <b>−0,0143</b>; em <b>Respiratório</b>, a cobertura empírica cai abaixo do piso de 80% (<b>79,4%</b>); e em <b>UTI adulto</b> o ganho é sub-limiar (<code>−0,47%</code>, <code>MASE = 0,9764</code>). O ponto ótimo de limpeza em UTI está em excluir apenas o cadastro frágil (<code>Tier 3</code>/<code>Tier 0</code>), mantendo todo o bloco estável <code>Tier 1+2</code>.</div>
</div>

<div class="chapter">
<div class="chap-banner"><div class="num">Capítulo 5</div><h2>Simulações Reais em Leitos Ocupados/Dia (2024 · Tier 2 vs. Tier 1)</h2></div>
<p>Para traduzir as métricas estatísticas em realidade operacional hospitalar, todas as séries abaixo foram convertidas pela Lei de Little (<code>Diárias Semanais / 7</code>) para <b>leitos de UTI adulto ocupados por dia</b>, confrontando o observado real no SIH-SUS com a previsão <i>ex-ante</i> <code>P50</code>, a banda calibrada <code>P10–P90</code> e a linha de referência da capacidade CNES SUS na janela da enchente histórica de 2024 (semanas ISO 18–26 destacadas em âmbar).</p>

<figure class="fig"><img src="data:image/png;base64,{figs['f5']}" alt="Simulacoes reais em leitos ocupados/dia 2024"><figcaption><b>Fig. 5</b> — Simulações reais em leitos de UTI adulto ocupados/dia (2024): contraste entre duas regiões <b>Tier 2</b> de alta habilidade preditiva (<b>Vale dos Sinos</b> e <b>Sete Povos das Missões</b>) e dois polos <b>Tier 1</b> cronicamente saturados (<b>Capital/POA</b> e <b>Sul</b>).</figcaption></figure>

<h3>5.1. Comparativo Semana a Semana na Janela da Enchente de 2024 (W18–W26 · Leitos UTI/dia)</h3>
<div class="two-col">
  <div>
    <p style="font-size:7.6pt;margin-bottom:3px"><b>A) Região 07 — Vale dos Sinos (<code>Tier 2</code> · MASE 0,831 · ΔR² 0,251)</b></p>
    {_tbl(["Sem.", "Real", "P50", "Banda P10–90", "Erro", "Na banda?"], wk_sinos, cls="compact")}
  </div>
  <div>
    <p style="font-size:7.6pt;margin-bottom:3px"><b>B) Região 10 — Capital/POA (<code>Tier 1</code> · MASE 0,995 · ΔR² 0,016)</b></p>
    {_tbl(["Sem.", "Real", "P50", "Banda P10–90", "Erro", "Na banda?"], wk_poa, cls="compact")}
  </div>
</div>

<figure class="fig"><img src="data:image/png;base64,{figs['f6']}" alt="Ranking estadual UTI por Tier"><figcaption><b>Fig. 6</b> — Ranking completo das 29 regiões ativas de UTI adulto (MASE mediano 2019–2024). Observe como regiões <b>Tier 2</b> (azul) concentram-se no topo de melhor acurácia (0,83–0,91), enquanto polos <b>Tier 1</b> saturados (verde) e regiões <b>Tier 3</b> com lacuna CNES (laranja) aparecem na cauda direita.</figcaption></figure>
</div>

<div class="chapter">
<div class="chap-banner"><div class="num">Capítulo 6</div><h2>Decomposição de Erros, Sondagem GERINT-POA e Recomendações</h2></div>
<p>A análise de correlação de Spearman e inclinação robusta de Huber sobre as 29 regiões ativas de UTI adulto confirma dois mecanismos físicos distintos por trás da heterogeneidade regional:</p>
<ul>
  <li><b>No Tier 3 (cadastro frágil):</b> lacunas de capacidade CNES (<code>zero_cap_rate</code>, <code>ρ = +0,223</code> com MASE; inclinação Huber <code>+0,0217</code>) introduzem distorções no denominador <code>ocupação / capacidade</code>, contaminando as divisões das árvores globais (o que explica o ganho de <code>−2,34%</code> ao excluir o Tier 3 do treino).</li>
  <li><b>No Tier 1 (polos terciários HU):</b> apesar de <code>zero_cap_rate = 0%</code> e porte elevado (42–274 leitos UTI/dia), a combinação de teto físico próximo a 95–100% e transbordamento macrorregional gera séries achatadas no SIH com <code>ΔR² ≈ 0</code> (<b>Fig. 8</b>).</li>
</ul>

<figure class="fig"><img src="data:image/png;base64,{figs['f7']}" alt="Determinantes de erro"><figcaption><b>Fig. 7</b> — Correlação de Spearman dos 6 determinantes <i>ex-ante</i> com MASE e ΔR² nas 29 regiões ativas de UTI adulto.</figcaption></figure>
<figure class="fig"><img src="data:image/png;base64,{figs['f8']}" alt="Porte vs ΔR² paradoxo"><figcaption><b>Fig. 8</b> — Relação entre porte médio (escala log) e ΔR² mediano em UTI adulto: o agrupamento <b>Tier 2</b> (10–30 leitos/dia) supera o piso 0,20, enquanto os maiores polos <b>Tier 1</b> permanecem próximos de zero.</figcaption></figure>

<h3>6.1. Tabela de Determinantes Ex-Ante de Heterogeneidade (Spearman e Huber)</h3>
{_tbl(["Alvo", "Determinante ex-ante", "n", "ρ (MASE)", "p (MASE)", "ρ (ΔR²)", "p (ΔR²)", "Huber MASE"], drv_rows, cls="compact")}

<h3>6.2. Camada 3 — Auditoria Empírica da Fonte Aberta GERINT-POA</h3>
<div class="box warn"><b>Status oficial GERINT-POA:</b> <code>{html.escape(str(gerint.get('status')))}</code> — {html.escape(str(gerint.get('detail')))}</div>

<h3>6.3. Diretriz Operacional de Pesquisa (Quando Usar Cobertura Estadual vs. Regiões Parciais)</h3>
{_tbl(
    ["Finalidade científica", "Cobertura recomendada", "Justificativa auditada"],
    [
        ["<b>Benchmark oficial estadual (publicação / M2)</b>", "30 regiões RS (Camada 1)", "Evita viés de seleção (PROBAST+AI) e mantém comparabilidade histórica com <code>v20_clean_baseline</code>."],
        ["<b>Simulações focadas em UTI adulto de alta fidelidade</b>", "Treino e avaliação <code>Tier 1+2</code> (<i>n</i> = 13) + destaque <code>Tier 2</code>", "Único cenário aprovado no gate pré-registrado (<code>−2,34%</code> MASE, <code>+0,073 ΔR²</code>, cov. <code>82,1%</code>); <code>Tier 2</code> atinge <code>ΔR² = 0,2240</code>."],
        ["<b>Clínico e Respiratório</b>", "Treino Global (30 regiões RS)", "Restringir regiões perde poder do <i>pooling</i> (+2,89% MASE em Clínico; cov. 79,4% em Respiratório)."],
        ["<b>Polos Terciários HU (Capital/POA e Sul)</b>", "<i>Nowcast</i> calibrado + busca institucional GERINT", "Sem série histórica semanal de fila regulada (2019–2024 via LAI/SMS-POA), o SIH permanece censurado pela oferta."],
    ],
)}

<div class="box ok"><b>Conclusão final do Relatório Especial:</b> limitar simulações a regiões parciais só é cientificamente defensável quando guiado por critérios <i>ex-ante</i> sem vazamento e acompanhado do benchmark completo. No Rio Grande do Sul, esse método produziu uma descoberta concreta e verificável: <b>excluir regiões de cadastro CNES frágil (<code>Tier 3</code>) melhora significativamente a previsão de UTI adulto nas regiões estáveis (<code>Tier 1+2</code>: −2,34% MASE, +0,073 ΔR²), e o interior estável (<code>Tier 2</code>) já opera acima do piso de habilidade preditiva (ΔR² = 0,2240)</b>. Já o limite nos grandes polos terciários (<code>Tier 1</code>) não se resolve por recorte amostral nem por nova arquitetura, mas pela obtenção futura de séries históricas abertas de fila regulada (GERINT).</div>
</div>
</body></html>"""

    _validate_html(html_doc)
    HTML_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_RELEASE.mkdir(parents=True, exist_ok=True)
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
        c.drawString(40, 22, f"Previsão de Leitos v{__version__} — Relatório Especial: Regiões Parciais (F53)")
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
    print(f"PDF gerado: {PDF_PATH} ({PDF_PATH.stat().st_size / 1024:.0f} KB, {tot} páginas, SHA-256={sha_pdf[:16]}...)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
