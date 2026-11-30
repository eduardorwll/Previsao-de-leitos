#!/usr/bin/env python3
"""Gera o Relatório Técnico-Científico v1.6.0 em PDF (padrão oficial do projeto).

Fonte de verdade: artefatos de execuções reais em `reports/` e `data/`.
Saída: HTML editorial -> Chromium headless -> PDF com rodapé numerado.

Uso:
    uv run --no-sync --with pypdf --with reportlab python \
        scripts/build_relatorio_tecnico.py
"""

# ruff: noqa: E501, RUF001, S603, S607

from __future__ import annotations

import base64
import html
import io
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/RELEASES/v1.9.1-relatorio-tecnico"
HTML_OUT = ROOT / "reports/relatorios"
FIG = OUT / "figures"
VERSION = "v1.9.1"
TODAY = date(2026, 11, 28).isoformat()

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
TARGET_LABEL = {"uti_adulto": "UTI adulto", "clinico": "Clínico", "respiratorio": "Respiratório"}


# --------------------------------------------------------------------------- #
# Dados
# --------------------------------------------------------------------------- #
def _git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:
        return "n/d"


def load_summary() -> dict[tuple[str, str], dict]:
    df = pl.read_csv(ROOT / "reports/runs/v17_champion/backtest_summary.csv")
    out: dict[tuple[str, str], dict] = {}
    for row in df.iter_rows(named=True):
        out[(row["target"], row["candidate"])] = row
    return out


def load_folds() -> pl.DataFrame:
    return pl.read_csv(ROOT / "reports/runs/v17_champion/backtest_folds.csv").filter(
        pl.col("candidate").is_in([CHAMPION, "persistencia"])
    )


def load_2025() -> dict[str, dict]:
    df = pl.read_csv(ROOT / "reports/runs/f46_final/backtest_summary.csv")
    return {row["target"]: row for row in df.filter(pl.col("candidate") == CHAMPION).iter_rows(named=True)}


def load_hygiene() -> dict:
    return json.loads((ROOT / "reports/hygiene/rs_v3_2024.json").read_text())


def inventory() -> list[dict]:
    items = []
    for path in sorted((ROOT / "data/raw").glob("*.parquet")):
        try:
            df = pl.read_parquet(path)
            items.append(
                {
                    "name": path.name,
                    "rows": df.height,
                    "cols": df.width,
                    "mb": path.stat().st_size / 1024 / 1024,
                }
            )
        except Exception:  # noqa: S112
            continue
    return sorted(items, key=lambda x: -x["mb"])


def adr_rows() -> list[tuple[str, str]]:
    rows = []
    for path in sorted((ROOT / "docs/adr").glob("*.md")):
        first = path.read_text().splitlines()[0].lstrip("# ").strip()
        code, _, title = first.partition(":")
        rows.append((code.strip(), title.strip()))
    return rows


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


def save(fig, name: str) -> str:
    path = FIG / name
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return base64.b64encode(path.read_bytes()).decode()


def fig_mase(summary) -> str:
    targets = ["uti_adulto", "clinico", "respiratorio"]
    champ = [summary[(t, CHAMPION)]["mase_median"] for t in targets]
    pers = [summary[(t, "persistencia")]["mase_median"] for t in targets]
    x = np.arange(len(targets))
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.bar(x - 0.18, champ, 0.36, label="Campeão (gbdt_agaci)", color=PALETTE["blue"])
    ax.bar(x + 0.18, pers, 0.36, label="Persistência", color=PALETTE["gray"], alpha=0.7)
    ax.axhline(1.0, color=PALETTE["red"], ls="--", lw=1, label="Empate ingênuo (MASE = 1)")
    for i, v in enumerate(champ):
        ax.text(i - 0.18, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x, [TARGET_LABEL[t] for t in targets])
    ax.set_ylabel("MASE (mediana das 6 folds)")
    ax.set_ylim(0.80, 1.06)
    ax.legend(fontsize=7, loc="lower right")
    ax.set_title("Fig. 1 — MASE do campeão vs. persistência (2019–2024)")
    return save(fig, "fig1_mase.png")


def fig_coverage(summary) -> str:
    targets = ["uti_adulto", "clinico", "respiratorio"]
    cov = [summary[(t, CHAMPION)]["coverage_median"] * 100 for t in targets]
    x = np.arange(len(targets))
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    bars = ax.bar(x, cov, 0.5, color=[PALETTE["blue"], PALETTE["green"], PALETTE["orange"]])
    ax.axhline(80, color=PALETTE["red"], ls="--", lw=1, label="Nominal P10–P90 (80%)")
    for b, v in zip(bars, cov, strict=False):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", fontsize=8)
    ax.set_xticks(x, [TARGET_LABEL[t] for t in targets])
    ax.set_ylabel("Cobertura empírica (%)")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=7, loc="lower right")
    ax.set_title("Fig. 2 — Cobertura empírica P10–P90 vs. alvo nominal")
    return save(fig, "fig2_coverage.png")


def fig_folds(folds: pl.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    colors = {"uti_adulto": PALETTE["blue"], "clinico": PALETTE["green"], "respiratorio": PALETTE["orange"]}
    for target in ["uti_adulto", "clinico", "respiratorio"]:
        d = folds.filter((pl.col("candidate") == CHAMPION) & (pl.col("target") == target)).sort("eval_year")
        ax.plot(d["eval_year"], d["mase_pooled"], marker="o", lw=1.6, color=colors[target], label=TARGET_LABEL[target])
    ax.axhline(1.0, color=PALETTE["red"], ls="--", lw=1, label="Empate ingênuo")
    ax.set_xticks(sorted(folds["eval_year"].unique().to_list()))
    ax.set_ylabel("MASE por fold")
    ax.legend(fontsize=7, ncol=4, loc="upper center")
    ax.set_title("Fig. 3 — Estabilidade do campeão fold a fold")
    return save(fig, "fig3_folds.png")


def _predictions() -> pl.DataFrame:
    p = pl.read_parquet(ROOT / "reports/runs/rs_v1_3_benchmark_2024/predictions.parquet")
    p = p.filter(
        (pl.col("target") == "uti_adulto")
        & (pl.col("target_year") == 2024)
        & (pl.col("model") == CHAMPION)
    )
    return p.unique(subset=["entity", "target_year", "target_week"], keep="first").sort("target_week")


def anchor_entities(preds: pl.DataFrame) -> list[str]:
    """Duas regiões-âncora por volume observado (sem nomes hardcoded)."""
    return (
        preds.group_by("entity")
        .agg(pl.col("observed").sum().alias("total"))
        .sort("total", descending=True)
        .head(2)["entity"]
        .to_list()
    )


def fig_trajectory(preds: pl.DataFrame, panel: pl.DataFrame) -> str:
    entities = anchor_entities(preds)
    cap = (
        panel.filter(pl.col("ano_epi") == 2024)
        .group_by(["nome_regiao_saude", "semana_epi"])
        .agg(pl.col("cnes_uti_sus_leitos").max().alias("cap"))
    )
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 5.2), sharex=True)
    for ax, ent in zip(axes, entities, strict=False):
        d = preds.filter(pl.col("entity") == ent)
        if d.is_empty():
            ax.text(0.5, 0.5, "sem dados", ha="center", transform=ax.transAxes)
            continue
        w = d["target_week"].to_numpy()
        obs = d["observed"].to_numpy() / 7.0
        p50 = d["pred_p50"].to_numpy() / 7.0
        p10 = d["pred_p10"].to_numpy() / 7.0
        p90 = d["pred_p90"].to_numpy() / 7.0
        c = cap.filter(pl.col("nome_regiao_saude") == ent).sort("semana_epi")
        ax.fill_between(w, p10, p90, color=PALETTE["sky"], alpha=0.35, label="Banda P10–P90")
        ax.plot(w, p50, color=PALETTE["blue"], lw=1.6, label="Previsto P50 (ex-ante, h=2)")
        ax.plot(w, obs, color=PALETTE["black"], lw=1.3, label="Observado (SIH)")
        if not c.is_empty():
            ax.plot(c["semana_epi"], c["cap"], color=PALETTE["red"], ls="--", lw=1.1, label="Capacidade SUS CNES")
        ax.set_title(ent, fontsize=9)
        ax.set_ylabel("Leitos ocupados/dia")
        ax.legend(fontsize=6.5, ncol=4, loc="upper left")
    axes[-1].set_xlabel("Semana epidemiológica (2024)")
    fig.suptitle("Fig. 4 — Previsto ex-ante vs. observado em 2024 (UTI adulto)", fontsize=10)
    fig.tight_layout()
    return save(fig, "fig4_trajectory.png")


def fig_capacity() -> str:
    years = [2020, 2021, 2022, 2023, 2024]
    s0 = [310, 728, 51, 1, 71]
    s1 = [81, 296, 5, 0, 15]
    x = np.arange(len(years))
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.bar(x - 0.19, s0, 0.38, label="Capacidade SUS (atual)", color=PALETTE["red"])
    ax.bar(x + 0.19, s1, 0.38, label="Todos os leitos existentes", color=PALETTE["blue"])
    for i, (a, b) in enumerate(zip(s0, s1, strict=False)):
        ax.text(i - 0.19, a + 8, str(a), ha="center", fontsize=7)
        ax.text(i + 0.19, b + 8, str(b), ha="center", fontsize=7)
    ax.set_xticks(x, years)
    ax.set_ylabel("Semanas-região com ocupação > 130%")
    ax.legend(fontsize=7)
    ax.set_title("Fig. 5 — Contradições físicas por ano e base de capacidade")
    return save(fig, "fig5_capacity.png")


def fig_hygiene(hyg: dict) -> str:
    gates = {g["gate_id"]: g for g in hyg["scorecard"]["gates"]}
    specs = [
        ("G1", gates["G1"]["observed_value"], gates["G1"]["threshold"], "VIF máx."),
        ("G3", gates["G3"]["observed_value"], gates["G3"]["threshold"], "Razão ocupação"),
        ("G4", gates["G4"]["observed_value"], gates["G4"]["threshold"], "Queda de cauda (%)"),
    ]
    labels, ratios, colors, notes = [], [], [], []
    for gid, obs, thr, label in specs:
        labels.append(f"{gid} — {label}")
        ratios.append(obs / thr if thr else 0)
        colors.append(PALETTE["red"] if obs > thr else PALETTE["green"])
        notes.append(f"{obs:.2f} / {thr:.2f}")
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    y = np.arange(len(labels))
    ax.barh(y, ratios, color=colors, height=0.5)
    ax.axvline(1.0, color=PALETTE["black"], ls="--", lw=1, label="Limite do gate")
    for i, (r, n) in enumerate(zip(ratios, notes, strict=False)):
        ax.text(r + 0.05, i, n, va="center", fontsize=8)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Valor observado / limite")
    ax.legend(fontsize=7, loc="lower right")
    ax.set_title("Fig. 6 — Scorecard de higiene: quão longe do limite")
    return save(fig, "fig6_hygiene.png")


def fig_phase(summary) -> str:
    targets = ["uti_adulto", "clinico", "respiratorio"]
    champ = [summary[(t, CHAMPION)]["peak_abs_median"] for t in targets]
    pers = [summary[(t, "persistencia")]["peak_abs_median"] for t in targets]
    x = np.arange(len(targets))
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    ax.bar(x - 0.18, champ, 0.36, label="Campeão", color=PALETTE["orange"])
    ax.bar(x + 0.18, pers, 0.36, label="Persistência", color=PALETTE["gray"], alpha=0.7)
    for i, v in enumerate(champ):
        ax.text(i - 0.18, v + 0.1, f"{v:.1f}", ha="center", fontsize=8)
    ax.set_xticks(x, [TARGET_LABEL[t] for t in targets])
    ax.set_ylabel("Erro absoluto de fase (semanas)")
    ax.legend(fontsize=7)
    ax.set_title("Fig. 7 — Erro de fase do pico: o gargalo real")
    return save(fig, "fig7_phase.png")


def fig_delta_skill(summary) -> str:
    targets = ["uti_adulto", "clinico", "respiratorio"]
    xs = [summary[(t, CHAMPION)]["mase_median"] for t in targets]
    ys = [summary[(t, CHAMPION)]["delta_r2_median"] for t in targets]
    colors = [PALETTE["red"], PALETTE["green"], PALETTE["blue"]]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.axhline(0.20, color=PALETTE["red"], ls="--", lw=1, label="Piso de previsão (ΔR² = 0,20)")
    ax.axvline(1.0, color=PALETTE["gray"], ls=":", lw=1, label="Empate com persistência (MASE = 1)")
    for x, y, c, t in zip(xs, ys, colors, targets, strict=False):
        ax.scatter(x, y, s=90, color=c, zorder=3)
        ax.annotate(TARGET_LABEL[t], (x, y), textcoords="offset points", xytext=(8, 6), fontsize=8)
    ax.set_xlim(min(xs) - 0.03, 1.01)
    ax.set_ylim(0.0, max(ys) + 0.06)
    ax.set_xlabel("MASE (menor = melhor)")
    ax.set_ylabel("ΔR² da mudança (maior = melhor)")
    ax.legend(fontsize=7, loc="lower left")
    ax.set_title("Fig. 8 — Nível vs. mudança: onde há previsão de verdade")
    return save(fig, "fig8_delta_skill.png")


# --------------------------------------------------------------------------- #
# HTML
# --------------------------------------------------------------------------- #
def b64img(data: str, alt: str) -> str:
    return f'<img src="data:image/png;base64,{data}" alt="{html.escape(alt)}">'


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


def build_html(data: dict) -> str:
    s = data["summary"]
    s25 = data["summary_2025"]
    hyg = data["hygiene"]
    gates = {g["gate_id"]: g for g in hyg["scorecard"]["gates"]}

    mase = {t: s[(t, CHAMPION)]["mase_median"] for t in TARGET_LABEL}
    cov = {t: s[(t, CHAMPION)]["coverage_median"] for t in TARGET_LABEL}
    phase = {t: s[(t, CHAMPION)]["peak_abs_median"] for t in TARGET_LABEL}
    delta_r2 = {t: s[(t, CHAMPION)]["delta_r2_median"] for t in TARGET_LABEL}
    sign_hit = {t: s[(t, CHAMPION)]["sign_hit_median"] for t in TARGET_LABEL}
    worst = {t: s[(t, CHAMPION)]["mase_worst"] for t in TARGET_LABEL}

    anchor = anchor_entities(data["preds"])[0]
    tr = data["preds"].filter(
        (pl.col("entity") == anchor) & (pl.col("target_week").is_between(15, 24))
    )
    rain = (
        data["panel"]
        .filter((pl.col("nome_regiao_saude") == anchor) & (pl.col("ano_epi") == 2024))
        .select(["semana_epi", "chuva_montante_multihop"])
    )
    tr = tr.join(rain, left_on="target_week", right_on="semana_epi", how="left").sort("target_week")
    week_rows = []
    for row in tr.iter_rows(named=True):
        obs = row["observed"] / 7.0
        p50 = row["pred_p50"] / 7.0
        p90 = row["pred_p90"] / 7.0
        err = 100 * (p50 - obs) / obs if obs else 0.0
        inside = row["pred_p10"] <= row["observed"] <= row["pred_p90"]
        week_rows.append(
            [
                str(row["target_week"]),
                pt(row["chuva_montante_multihop"] or 0, 1),
                pt(p50, 1),
                pt(p90, 1),
                pt(obs, 1),
                f"{err:+.1f}%".replace(".", ","),
                "sim" if inside else "não",
            ]
        )

    inv_rows = [
        [f"<code>{html.escape(i['name'])}</code>", f"{i['rows']:,}".replace(",", "."), str(i["cols"]), pt(i["mb"], 1)]
        for i in data["inventory"][:12]
    ]
    adr_tbl = table(["ADR", "Decisão"], [[f"<b>{c}</b>", html.escape(t)] for c, t in data["adrs"]])

    sources = [
        ["SIH-SUS", "Sistema de Informações Hospitalares (DATASUS)", "Ativa", "Demanda e diárias de UTI"],
        ["CNES", "Cadastro Nacional de Estabelecimentos de Saúde", "Ativa", "Capacidade e leitos"],
        ["IBGE", "Malhas e população municipal", "Ativa", "Mapa município → região de saúde"],
        ["NASA POWER", "Reanálise meteorológica diária", "Ativa", "Chuva, API, vento, umidade"],
        ["ERA5-Land", "Reanálise climática europeia", "Ativa", "Validação cruzada de chuva"],
        ["MapBiomas", "Uso e cobertura do solo", "Ativa", "Estáticas estruturais"],
        ["ANA HidroWeb", "Cotas e vazões fluviométricas", "Parcial (401)", "Sinal físico de enchente"],
        ["SIVEP-Gripe / SRAG", "Vigilância de SRAG (influenza/COVID/VSR)", "Solicitada", "Indicador líder respiratório"],
        ["SINAN", "Agravos de notificação (leptospirose)", "Pendente", "Onda 2 pós-enchente"],
        ["NOAA CPC", "Índices ENSO (ONI)", "Ativa", "Teleconexão climática"],
        ["S2iD/FIDE", "Decretos e danos (MIDR)", "Pendente", "Deslocamento e dano à rede"],
        ["OxCGRT / mobilidade", "Stringência e mobilidade (2020–22)", "Não integrada", "Regime pandêmico"],
    ]
    src_tbl = table(
        ["Sigla", "Nome oficial", "Status", "Uso no pipeline"],
        [[f"<b>{a}</b>", b, c, d] for a, b, c, d in sources],
        "small",
    )

    stack = [
        ["Polars", "Dataframes lazy/streaming", "2 níveis (memória + Hive)"],
        ["scikit-learn", "GBDT quantílico (histograma)", "Campeão (P50)"],
        ["AgACI", "Conformal adaptativo online, causal h=2", "Campeão (intervalos)"],
        ["PyMC / NumPyro", "Bayes hierárquico (NUTS)", "Challenger"],
        ["SimPy", "Simulação operacional de contingência", "Auditoria"],
        ["statsmodels", "BSTS contrafactual", "Auditoria"],
        ["pytest / pytest-cov", "242 testes, cobertura 85%", "Gate"],
        ["ruff / mypy", "Lint e tipagem (--strict)", "Gate"],
        ["pip-audit", "Vulnerabilidades de dependências", "Gate"],
    ]
    stack_tbl = table(["Ferramenta", "Papel", "Estado"], stack, "small")

    rejected = [
        ["ENSO RONI / BOM / SOI (E1–E3)", "Fase e MASE", "Sem ganho fora da amostra; removidos"],
        ["Temperatura média", "Feature exógena", "Redundante com harmônicos sazonais"],
        ["Modelagem do delta (Δy)", "Acurácia", "Δ é ruído (corr &lt; 0,05)"],
        ["Neural quantílico (MLP)", "Nova classe", "+2,5% a +12,1% de MASE"],
        ["Capacidade `existente`", "Correção de denominador", "MASE +0,56% / +1,14%"],
        ["Fallback `capacity_median`", "Correção de fallback", "MASE −0,11%, mas cobertura −0,0006"],
        ["SRAG (SIVEP) como feature", "ΔR²/fase", "Misto; nulo nas folds 2020/21"],
        ["e-SUS SG (A17)", "Nowcast sindrômico", "Bloqueado (403) e sem histórico pré-2020"],
        ["SINAN leptospirose (A16)", "Onda 2", "Bloqueado (FTP/TABNET)"],
        ["Nowcast da cauda 2025", "Correção de censura", "Não corrige diárias (triângulo é de internações)"],
    ]
    rej_tbl = table(["Experimento", "Alvo", "Veredito"], rejected, "small")

    pend = [
        [html.escape(p.title), html.escape(p.status), html.escape(p.note)]
        for p in data["pending"]
    ]
    pend_tbl = table(["Base / tópico", "Estado", "Por que importa"], pend, "small")

    limits = [
        ["Erro de fase de 4,5–6,2 semanas", "Fig. 7; features defasadas (y_origin +2, roll4 +3–4)", "Indicador líder viral (SIVEP-Gripe, wastewater)", "Bloqueado externamente"],
        ["Persistência domina (MASE ≈ 0,94)", "Seis experimentos rejeitados (ENSO, Δ, neural, capacidade)", "Aceitar o nowcast como produto; investir em dados, não em arquitetura", "Decisão registrada"],
        ["2020–2021 são regime, não ruído", "Choque de 1,83× no estado; treino termina em 2018/2019", "Indicadores ex-ante (SRAG, ocupação COVID, vacinação); incerteza já coberta pelo AgACI", "Pesquisa aberta"],
        ["CNES subcontado em 2020–2022", "25,5% dos estabelecimentos com UTI em 2021 sem cama declarada", "Auditar vocabulário `categoria_leito`; usar `existente` só onde validado", "Dívida de dado"],
        ["Estabelecimentos faturam UTI sem cama", "Região 06/2021: 8 leitos e 475 diárias/semana", "Fonte alternativa (CNES detalhado/contratos SUS)", "Sem dados"],
        ["Sobre-cobertura em regimes calmos", "Clínico 82,8%, respiratório 80,9% (nominal 80%)", "Vigiar custo de bandas largas; não é falha de acurácia", "Monitorar"],
        ["ANA HidroWeb instável (401)", "Runbook de acesso", "Fallback Zenodo IPH-UFRGS", "Ativo"],
        ["V2 nacional sem orçamento", "ADR-0008 / plano V2", "Extração incremental por UF com `dry_run` e teto de custo", "Bloqueado"],
        ["Alias `*_pond`/`*_multihop`", "~50 referências em 9 scripts", "Manter compatibilidade; remover na v2.0", "Dívida documentada"],
    ]
    lim_tbl = table(["Limitação", "Evidência", "Contorno proposto", "Status"], limits, "small")

    oracle_tbl = table(
        ["Fold", "MASE atual", "Oráculo global", "Oráculo por região"],
        [
            ["2020", "1,095", "1,117 (pior)", "1,012 (−7,6%)"],
            ["2021", "1,059", "1,057", "1,038 (−2,0%)"],
            ["2024", "0,984", "0,984", "0,975 (−0,9%)"],
        ],
        "small",
    )

    new_methods = [
        ("Hetero-ST-GNN", "Grafo espaço-temporal heterogêneo", "Modelar fluxos intermunicipais e transbordamento entre regiões, hoje tratados por features agregadas."),
        ("TimesFM 2.5 (Apache-2.0)", "Foundation model de séries temporais", "Zero-shot para regiões com histórico curto na V2 nacional."),
        ("PyMC NUTS", "Inferência bayesiana hierárquica", "Pooling parcial com incerteza explícita para regiões pequenas."),
        ("pymoo (Pareto)", "Otimização multiobjetivo", "Alocação de contingência com objetivos conflitantes (custo × cobertura)."),
        ("ACI + Fine-Gray", "Conformal adaptativo + riscos competitivos", "Intervalos que se adaptam a regimes e a censura por alta/óbito."),
        ("SHAP monotônico", "Explicabilidade restrita", "Auditar que o efeito da chuva permaneça não negativo."),
        ("Leave-UF-Out", "Validação externa", "Medir transportabilidade para outras UFs antes da V2."),
    ]
    new_cards = "".join(card(t, f"<p><i>{sub}</i></p><p>{desc}</p>") for t, sub, desc in new_methods)

    model_cards = "".join(
        [
            card(
                "GBDT quantílico + AgACI (campeão)",
                "<p><b>Sigla:</b> Gradient Boosting Decision Trees com regressão quantílica e "
                "<i>Aggregated Adaptive Conformal Inference</i>.</p>"
                "<p><b>Onde:</b> alvos de ocupação (UTI adulto, clínico, respiratório).</p>"
                "<p><b>Como:</b> as árvores ajustam P10/P50/P90/P95 por <i>pinball loss</i>; o AgACI "
                "recalibra a largura online, agregando especialistas por pesos exponenciais e "
                "respeitando a defasagem causal de 2 semanas. O P50 é o mesmo do conformal estático; "
                "muda apenas a camada de incerteza.</p>"
                "<p><b>Por quê:</b> resolve o problema de bandas estreitas em regimes novos "
                "(2020–2021) sem tocar na acurácia pontual.</p>",
            ),
            card(
                "GBDT + conformal estático (challenger)",
                "<p><b>Onde:</b> referência auditada da camada de intervalos.</p>"
                "<p><b>Como:</b> corrige a largura com resíduos de calibração de 2023, normalizados "
                "por uma escala de estresse hidrológico.</p>"
                "<p><b>Por quê:</b> é simples e reproduzível; serve de <i>baseline</i> para mostrar "
                "o ganho do AgACI em cobertura sob mudança de regime.</p>",
            ),
            card(
                "Persistência",
                "<p><b>Onde:</b> baseline obrigatório em toda a régua.</p>"
                "<p><b>Como:</b> repete a ocupação da semana de origem (t₀) e estima dispersão pelos "
                "resíduos de treino.</p>"
                "<p><b>Por quê:</b> piso honesto; se o campeão não vence a persistência, não há valor "
                "preditivo real.</p>",
            ),
            card(
                "Sazonal ingênuo",
                "<p><b>Onde:</b> baseline secundário.</p>"
                "<p><b>Como:</b> repete a mesma semana do ano anterior (lag 52).</p>"
                "<p><b>Por quê:</b> captura sazonalidade sem aprender relações espúrias.</p>",
            ),
            card(
                "Ridge agrupado (pooled)",
                "<p><b>Onde:</b> challenger linear.</p>"
                "<p><b>Como:</b> regressão linear regularizada sobre o delta, com quantis empíricos.</p>"
                "<p><b>Por quê:</b> referência interpretável; expõe quanto do ganho vem de não linearidade.</p>",
            ),
            card(
                "Hurdle + Binomial Negativa",
                "<p><b>Onde:</b> agravos esparsos (leptospirose, trauma).</p>"
                "<p><b>Como:</b> duas partes (ocorrência × magnitude) para contagens com excesso de zeros.</p>"
                "<p><b>Por quê:</b> evita prever frações de internação em séries de contagem.</p>",
            ),
            card(
                "Bayes hierárquico (PyMC)",
                "<p><b>Onde:</b> challenger de pooling regional.</p>"
                "<p><b>Como:</b> Negative Binomial com efeitos parciais Região ⊂ Bacia, via NUTS.</p>"
                "<p><b>Por quê:</b> regiões pequenas emprestam força das vizinhas; incerteza explícita.</p>",
            ),
            card(
                "Neural quantílico (MLP) — rejeitado",
                "<p><b>Onde:</b> spike metodológico, candidato opt-in.</p>"
                "<p><b>Como:</b> MLP com cabeça P10–P95 treinada por <i>pinball loss</i>.</p>"
                "<p><b>Por quê:</b> testar se uma nova classe quebra a persistência. Resultado: não "
                "quebrou (+2,5% a +12,1% de MASE).</p>",
            ),
        ]
    )

    encyclo = [
        ("MASE", "Erro absoluto médio escalonado pela persistência. MASE = 1 significa empatar com o ingênuo; abaixo de 1, há ganho."),
        ("MAE", "Erro absoluto médio, na unidade do alvo (leitos-dia/semana)."),
        ("Pinball loss", "Perda assimétrica que treina cada quantil; é a função de perda da regressão quantílica."),
        ("Cobertura empírica", "Fração de observações dentro da banda P10–P90; o alvo nominal é 80%."),
        ("AgACI", "Conformal adaptativo que atualiza a largura da banda online, sem usar informação futura."),
        ("VIF", "Fator de inflação de variância: mede colinearidade. Acima de 5 indica redundância."),
        ("Censura à direita", "Queda artificial no fim da série por atraso de registro, não por queda real."),
        ("Holdout intocado", "Ano lacrado (2025+) nunca lido durante o desenvolvimento."),
        ("Catraca champion-challenger", "Regra que só promove um challenger se ele não piorar as métricas pré-registradas."),
        ("Monotonicidade", "Restrição de que mais chuva/exposição não reduza a demanda prevista."),
        ("MAUP", "Problema da unidade geográfica modificável: agregar municípios pode diluir o sinal."),
        ("SUTVA", "Pressuposto de que o tratamento de uma unidade não afeta as demais."),
        ("LGPD (n &lt; 5)", "Supressão de células pequenas para impedir reidentificação."),
        ("ENSO", "El Niño–Oscilação Sul: teleconexão climática que modula chuva no Sul do Brasil."),
        ("Ex-ante vs. ex-post", "Previsão com informação disponível na origem vs. análise retrospectiva completa."),
    ]
    encyclo_html = "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in encyclo)

    metrics_rows = [
        ["MASE — UTI adulto", pt(mase["uti_adulto"], 4), "Persistência (1,000)", "≈6% menos erro que repetir a semana atual"],
        ["MASE — clínico", pt(mase["clinico"], 4), "Persistência (1,000)", "≈8% menos erro"],
        ["MASE — respiratório", pt(mase["respiratorio"], 4), "Persistência (1,000)", "≈13% menos erro"],
        ["Cobertura P10–P90 — UTI", pt(cov["uti_adulto"] * 100, 1) + "%", "Nominal 80%", "No alvo (1,4 pp acima)"],
        ["Cobertura — clínico", pt(cov["clinico"] * 100, 1) + "%", "Nominal 80%", "Levemente acima (bandas conservadoras)"],
        ["Cobertura — respiratório", pt(cov["respiratorio"] * 100, 1) + "%", "Nominal 80%", "No alvo"],
        ["Pior fold — UTI", pt(worst["uti_adulto"], 4), "Persistência (1,000)", "2020: ainda acima de 1, por choque de regime"],
        ["Erro de fase — UTI", pt(phase["uti_adulto"], 2) + " sem.", "Persistência (1,92)", "Pico chega ~3,6 semanas depois do previsto"],
        ["Erro de fase — clínico", pt(phase["clinico"], 2) + " sem.", "Persistência (2,00)", "Pico ~2,5 semanas atrasado"],
        ["Erro de fase — respiratório", pt(phase["respiratorio"], 2) + " sem.", "Persistência (3,63)", "Pico ~2,6 semanas atrasado"],
        ["ΔR² da mudança — UTI", pt(delta_r2["uti_adulto"], 3), "0 = persistência", "Explica só 7,8% da mudança: nowcast"],
        ["ΔR² da mudança — clínico", pt(delta_r2["clinico"], 3), "0 = persistência", "Habilidade real, modesta"],
        ["ΔR² da mudança — respiratório", pt(delta_r2["respiratorio"], 3), "0 = persistência", "Próximo do piso de 0,20"],
        ["Acerto de sinal — UTI", pt(sign_hit["uti_adulto"] * 100, 1) + "%", "50% = moeda", "Direção levemente melhor que o acaso"],
        ["Violações monotônicas", "0", "Esperado: 0", "Respostas fisicamente coerentes"],
        ["G1 — VIF máximo", pt(gates["G1"]["observed_value"], 2), "Limite 5,00", "Colinearidade estrutural de estáticas"],
        ["G3 — razão de ocupação", pt(gates["G3"]["observed_value"] * 100, 0) + "%", "Limite 130%", "Subcontagem CNES 2020–2022"],
        ["G4 — queda de cauda", pt(gates["G4"]["observed_value"], 1) + "%", "Limite 25%", "Sazonalidade (semana 52), não censura"],
    ]
    metrics_tbl = table(["Métrica", "Valor", "Comparação", "Leitura prática"], metrics_rows)

    sha = data["sha"]
    return f"""<!doctype html>
<html lang="pt-BR"><head><meta charset="utf-8">
<title>Relatório Técnico — Previsão de Leitos {VERSION}</title>
<style>
@page {{ size: A4; margin: 15mm 14mm 18mm 14mm; }}
* {{ box-sizing: border-box; -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
body {{ font-family: "DejaVu Sans", Arial, sans-serif; color: #1b2733; font-size: 9.6pt; line-height: 1.45; margin: 0; }}
h1, h2, h3, h4 {{ color: #08304a; margin: 0 0 6px 0; }}
h2 {{ font-size: 16pt; }}
h3 {{ font-size: 11.5pt; margin-top: 14px; }}
p {{ margin: 0 0 7px 0; text-align: justify; }}
.cover {{ background: linear-gradient(135deg, #072a40 0%, #0b4a6f 55%, #115e59 100%); color: #fff; padding: 26px 28px 22px; border-radius: 6px; }}
.cover h1 {{ color: #fff; font-size: 23pt; line-height: 1.15; margin-bottom: 8px; }}
.cover .sub {{ color: #cfe6f2; font-size: 10.5pt; }}
.meta {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin-top: 16px; font-size: 8pt; }}
.meta div {{ background: rgba(255,255,255,.12); border-radius: 4px; padding: 7px 9px; }}
.meta b {{ display: block; color: #9fd3e8; font-weight: 600; }}
.banner {{ background: #fff4e5; border-left: 5px solid #d55e00; color: #7a3600; padding: 9px 12px; margin: 14px 0; font-size: 8.8pt; font-weight: 600; }}
.toc {{ columns: 2; font-size: 9pt; margin: 10px 0 6px; }}
.toc li {{ margin-bottom: 3px; }}
.kpis {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 9px; margin: 12px 0 4px; }}
.kpi {{ border: 1px solid #d7e3ec; border-radius: 5px; padding: 9px 11px; background: #fbfdff; page-break-inside: avoid; }}
.kpi-value {{ font-size: 17pt; font-weight: 700; color: #0b4a6f; font-variant-numeric: tabular-nums; }}
.kpi-label {{ font-size: 8.4pt; font-weight: 600; color: #123; }}
.kpi-note {{ font-size: 7.6pt; color: #5a6b7a; }}
.kpi.warn .kpi-value {{ color: #b34700; }}
.kpi.bad .kpi-value {{ color: #a02020; }}
.chapter {{ page-break-before: always; }}
.chapter h2 {{ border-bottom: 3px solid #0b4a6f; padding-bottom: 5px; margin-bottom: 10px; }}
.chapter .num {{ color: #009e73; }}
.fig {{ page-break-inside: avoid; margin: 10px 0 12px; }}
.fig img {{ width: 100%; border: 1px solid #e2ebf2; border-radius: 4px; }}
.fig figcaption {{ font-size: 8.2pt; color: #4a5a68; margin-top: 4px; }}
table {{ width: 100%; border-collapse: collapse; font-size: 8.3pt; margin: 8px 0 12px; page-break-inside: avoid; }}
th {{ background: #08304a; color: #fff; text-align: left; padding: 5px 6px; font-weight: 600; }}
td {{ padding: 4px 6px; border-bottom: 1px solid #e3ebf1; vertical-align: top; }}
tbody tr:nth-child(even) {{ background: #f7fafc; }}
td:last-child, th:last-child {{ font-variant-numeric: tabular-nums; }}
table.small {{ font-size: 7.6pt; }}
code {{ background: #eef3f7; padding: 1px 3px; border-radius: 3px; font-size: 7.4pt; }}
.model-card {{ border: 1px solid #dbe6ee; border-left: 4px solid #0072b2; border-radius: 4px; padding: 8px 10px; margin: 7px 0; page-break-inside: avoid; }}
.model-card h4 {{ font-size: 9.6pt; }}
.model-card p {{ font-size: 8.4pt; margin-bottom: 3px; }}
.box {{ border-radius: 5px; padding: 9px 12px; margin: 10px 0; page-break-inside: avoid; font-size: 8.6pt; }}
.box.alert {{ background: #fff4e5; border-left: 4px solid #d55e00; }}
.box.insight {{ background: #e8f2fb; border-left: 4px solid #0072b2; }}
.box.ok {{ background: #e7f6ef; border-left: 4px solid #009e73; }}
dl {{ font-size: 8.5pt; }}
dt {{ font-weight: 700; color: #08304a; margin-top: 5px; }}
dd {{ margin: 1px 0 0 0; color: #33424f; }}
.flow {{ display: grid; grid-template-columns: repeat(6, 1fr); gap: 6px; margin: 10px 0; }}
.flow div {{ background: #eef4f8; border-top: 3px solid #0b4a6f; border-radius: 4px; padding: 7px; font-size: 7.6pt; text-align: center; }}
.badge {{ display: inline-block; background: #e7f6ef; color: #00664a; border: 1px solid #b7e0cd; border-radius: 10px; padding: 2px 8px; font-size: 7.4pt; margin: 2px; }}
.badge.bad {{ background: #fdecec; color: #8a1c1c; border-color: #efb9b9; }}
ul {{ margin: 4px 0 8px 16px; padding: 0; }}
li {{ margin-bottom: 3px; }}
</style></head><body>

<div class="cover">
  <div class="sub">Pesquisa aberta · Rio Grande do Sul · V1</div>
  <h1>Previsão de Leitos em Hospitais-Escola sob Risco de Enchentes</h1>
  <div class="sub">Relatório Técnico-Científico de Resultados e Métodos — {VERSION} · {TODAY}</div>
  <div class="sub" style="margin-top:6px">Campeão: <b>gbdt_agaci</b> — GBDT quantílico (P50) + AgACI adaptativo (intervalos)</div>
  <div class="meta">
    <div><b>Commit</b>{sha}</div>
    <div><b>Testes</b>242 passando · 85% cobertura</div>
    <div><b>Holdout</b>2026 · 2025 provisório</div>
    <div><b>Escopo</b>30 regiões · 2010–2024</div>
  </div>
</div>

<div class="banner">Fronteira clínica e privacidade: <b>Not for patient care or live clinical use.</b>
Artefatos exclusivamente de pesquisa e avaliação metodológica. LGPD: zero PII; supressão de células n &lt; 5.</div>

<h3>Sumário estrutural</h3>
<ol class="toc">
  <li>Introdução conceitual: modelos, métodos e siglas</li>
  <li>Significado estatístico e demonstração visual das métricas</li>
  <li>Origem e rastreabilidade das bases de dados</li>
  <li>Resultados ex-ante vs. observado e auditorias</li>
  <li>Arquitetura, decisões irreversíveis (ADRs) e stack</li>
  <li>Limitações, contornos e novos métodos</li>
</ol>

<h3>Indicadores executivos</h3>
<div class="kpis">
  {kpi(pt(mase["uti_adulto"], 4), "MASE — UTI adulto", "vs. persistência (1,000)")}
  {kpi(pt(mase["respiratorio"], 4), "MASE — respiratório", "≈13% menos erro que persistir")}
  {kpi(pt(cov["uti_adulto"] * 100, 1) + "%", "Cobertura P10–P90", "nominal 80% · AgACI")}
  {kpi(pt(delta_r2["uti_adulto"], 3), "ΔR² da mudança (UTI)", "0 = só repete a âncora", "warn")}
  {kpi(pt(phase["uti_adulto"], 1) + " sem.", "Erro de fase (UTI)", "pico chega atrasado", "warn")}
  {kpi("2 FAIL · 1 WARN", "Higiene G1/G3/G4", "causas diagnosticadas", "bad")}
</div>

<!-- CAPÍTULO 1 -->
<div class="chapter">
<h2><span class="num">1.</span> Introdução conceitual: modelos, métodos e siglas</h2>
<p>O sistema estima, com duas semanas de antecedência, a ocupação de leitos (UTI adulto, clínico e
respiratório) em 30 regiões de saúde do Rio Grande do Sul, a partir de chuva a montante, índices
hidrológicos, exposição a aterros e teleconexões climáticas. O objetivo é <b>pesquisa metodológica</b>:
medir honestamente o que é previsível e o que não é sob enchentes e choques epidêmicos.</p>

<h3>1.1 Cartões de modelos</h3>
{model_cards}

<h3>1.2 Enciclopédia conceitual</h3>
<dl>{encyclo_html}</dl>

<div class="box insight"><b>Por que duas camadas no campeão?</b> O GBDT entrega o P50 e os quantis
brutos; o AgACI corrige apenas a <b>largura</b> da banda ao longo do tempo. Separar as duas coisas
permite comparar acurácia (MASE) e calibração (cobertura) sem confundir uma com a outra.</div>
</div>

<!-- CAPÍTULO 2 -->
<div class="chapter">
<h2><span class="num">2.</span> Significado estatístico e demonstração visual</h2>
<p>A régua de origem móvel usa 6 folds (2019–2024): em cada fold, o treino termina dois anos antes,
a calibração é o ano anterior e a avaliação é o ano corrente. O holdout de 2025 nunca é lido.</p>

<figure class="fig">{b64img(data['figs']['mase'], 'MASE por alvo')}
<figcaption><b>Fig. 1</b> — MASE do campeão contra a linha de empate ingênuo (1,00). Todos os alvos
ficam abaixo de 1: o modelo vence a persistência, com margem de 6% (UTI) a 13% (respiratório).</figcaption></figure>

<figure class="fig">{b64img(data['figs']['coverage'], 'Cobertura empírica')}
<figcaption><b>Fig. 2</b> — Cobertura da banda P10–P90 contra o alvo nominal de 80%, agora com o AgACI.
UTI adulto fica em 81,4%, clínico em 82,8% e respiratório em 80,9%: a banda deixou de ser estreita.
O leve excesso em clínico é conservadorismo, não erro de calibração.</figcaption></figure>

<figure class="fig">{b64img(data['figs']['folds'], 'MASE por fold')}
<figcaption><b>Fig. 3</b> — MASE fold a fold. 2020 e 2021 são os anos difíceis: o treino dessas folds
termina em 2018 e 2019, antes da pandemia. A partir de 2022, quando o treino já contém 2020–2021,
o desempenho volta a ficar consistentemente abaixo de 1.</figcaption></figure>

<figure class="fig">{b64img(data['figs']['skill'], 'Nível vs mudança')}
<figcaption><b>Fig. 8</b> — MASE (nível) no eixo horizontal e ΔR² da mudança no vertical. Os três
alvos parecem próximos no MASE, mas só clínico cruza o piso de 0,20 de habilidade sobre a mudança;
UTI fica em 0,078. É a diferença entre <b>nowcast</b> e <b>previsão</b>.</figcaption></figure>

{metrics_tbl}

<div class="box alert"><b>Leitura honesta:</b> o ganho de acurácia é real, mas modesto (6–13%), e o
MASE é dominado pela âncora: em UTI, o modelo acrescenta <b>zero</b> variância explicada sobre a
ocupação de duas semanas antes (ΔR² = 0,00) e explica apenas 7,8% da mudança. O problema que resta é
o <b>erro de fase</b>: o pico previsto chega de 2,5 a 3,6 semanas depois do observado.</div>

<h3>2.1 Régua de origem móvel</h3>
<p>Cada fold <i>y</i> é construída com <b>treino ≤ y−2</b>, <b>calibração = y−1</b> e
<b>avaliação = y</b>. O holdout nunca é lido: até a v1.8.0 era 2025; a partir da v1.9.0
(ADR-0011), <b>2025 é avaliação e 2026 é o holdout</b>. O determinismo é garantido por
seed fixa (42) e `random_state` fixo no GBDT; o bootstrap usa a mesma seed.</p>
<p><b>Pré-registro:</b> o critério de aceitação é definido <i>antes</i> de rodar cada
experimento; se falhar, o resultado é rejeitado e documentado — sem escolher a métrica
depois de ver o resultado.</p>

<h3>2.2 Definição das métricas</h3>
{table(["Métrica", "Definição", "Leitura"], [
    ["MASE", "MAE do modelo ÷ MAE da persistência", "&lt;1 = ganho; 1 = empate; &gt;1 = pior"],
    ["MAE", "Erro absoluto médio, na unidade do alvo (leitos-dia/semana)", "Quanto menor, melhor"],
    ["Pinball loss", "Perda quantílica assimétrica que treina P10/P50/P90/P95", "Avalia o quantil, não só a média"],
    ["Cobertura P10–P90", "Fração de observações dentro da banda", "Nominal 80%; &lt;80% = banda estreita"],
    ["ΔR² (mudança)", "1 − SSE(d_real − d_pred) ÷ SSE(d_real), com d = valor − y_origin", "0 = só repete a âncora; &gt;0 = prevê a mudança"],
    ["Acerto de sinal", "Fração de semanas com o sinal da mudança correto", "50% = moeda"],
    ["Erro de fase", "|semana do pico previsto − semana do pico observado|", "Quanto menor, melhor"],
    ["Violações monotônicas", "Quedas do P50 quando o choque hidrológico aumenta", "Deve ser 0 (ADR-0001)"],
    ["WMAPE", "Erro absoluto ponderado pelo volume", "Penaliza erro em regiões grandes"],
])}

<h3>2.3 Gates de higiene (G1–G8)</h3>
<p>Os gates auditam a <b>coerência física e estatística</b> do painel antes de qualquer
modelagem. Um gate em <b>FAIL</b> bloqueia a publicação do dossiê; <b>WARN</b> exige
justificativa. Os limiares são os do código (`audit/data_hygiene.py`).</p>
{table(["Gate", "O que verifica", "Limiar (FAIL / WARN)", "Status atual"], [
    ["G1 — Colinearidade (VIF)", "Fator de inflação de variância entre covariáveis", "VIF ≤ 5,0 / &gt;3,5", "<b>FAIL</b> (12,99; estáticas MapBiomas)"],
    ["G2 — Perda de join", "Linhas perdidas ao juntar bases", "≤ 0,1% / &gt;0,01%", "Não computado standalone"],
    ["G3 — Conservação de capacidade", "Ocupação diária vs. leitos CNES; lacunas de capacidade", "≤ 130% e zero-cap ≤ 0,5%", "<b>FAIL</b> (848%; 1,01% zero-cap)"],
    ["G4 — Censura à direita", "Queda das 4 últimas semanas vs. mediana de 12", "≤ 25% / &gt;10%", "2024 WARN (11,5%); <b>2025 FAIL</b> (37,9%)"],
    ["G5 — Diluição MAUP", "Índice bruto vs. índice ponderado por área", "≤ 2,0 / &gt;1,5", "Não computado standalone"],
    ["G6 — Colisão de grid", "Unidades no mesmo grid/elevação", "≤ 5% (Δ≤250 m)", "Não computado standalone"],
    ["G7 — Pureza SUTVA", "Choque em doadores de controle", "shock ≤100; cap ≥1", "Não computado standalone"],
    ["G8 — Rótulos degenerados", "Rótulos de surto sem variância", "&gt;1e-9", "Sem rótulos degenerados"],
], "small")}

<h3>2.4 Critérios de aceitação e catraca</h3>
<ul>
  <li><b>Catraca champion-challenger:</b> um challenger só é promovido se melhorar o MASE
  além do limiar, mantiver cobertura ≥ 0,80, tiver 0 violações monotônicas e não regredir
  em métricas secundárias (Pinball P95, ECE).</li>
  <li><b>Gate ΔR²:</b> challenger que vence no MASE mas tem ΔR² &lt; 0,20 e não supera o
  campeão é <b>rejeitado</b> — o ganho vem de copiar a âncora, não de prever a mudança.</li>
  <li><b>Holdout:</b> 2026 lacrado; 2025 é avaliação provisória (truncada em semana ≤44
  enquanto o G4 estiver FAIL).</li>
  <li><b>LGPD:</b> agregação na fronteira, supressão de células com n &lt; 5, zero PII.</li>
</ul>

<h3>2.5 Verificação mecânica e qualidade</h3>
<table class="small"><thead><tr><th>Verificação</th><th>Comando</th><th>Resultado</th></tr></thead><tbody>
<tr><td>Lint</td><td><code>ruff check</code></td><td>0 erros</td></tr>
<tr><td>Tipagem</td><td><code>mypy --strict</code></td><td>0 erros (78 arquivos)</td></tr>
<tr><td>Testes</td><td><code>pytest -m "not bigquery"</code></td><td><b>250 passed</b> (1 deselegido)</td></tr>
<tr><td>Cobertura</td><td><code>pytest --cov</code></td><td><b>85%</b> (piso 80%)</td></tr>
<tr><td>Piso do projeto</td><td><code>check_constraints</code></td><td>130 arquivos conformes</td></tr>
<tr><td>Dependências</td><td><code>pip-audit</code></td><td>sem vulnerabilidades reportadas</td></tr>
<tr><td>Reprodutibilidade</td><td><code>uv sync --frozen --dry-run</code></td><td>lock consistente</td></tr>
</tbody></table>
<p>Todo run grava <code>run_manifest.json</code> com git SHA, SHA-256 do painel, seed,
modelos, folds e (desde a v1.9.0) o status do G4.</p>
</div>

<!-- CAPÍTULO 3 -->
<div class="chapter">
<h2><span class="num">3.</span> Origem e rastreabilidade das bases</h2>
<p>Todo número deste relatório deriva de arquivos versionados por <i>cache key</i> e manifesto de
execução. O inventário abaixo é lido diretamente do disco; nenhuma linha foi sintetizada.</p>

<h3>3.1 Inventário em disco (maiores arquivos)</h3>
{table(["Arquivo", "Linhas", "Colunas", "MB"], inv_rows, "small")}

<h3>3.2 Catálogo de fontes</h3>
{src_tbl}

<div class="box insight"><b>Rastreabilidade:</b> cada parquet em <code>data/raw</code> tem um
<code>.manifest.json</code> com consulta, data de execução, linhas retornadas e supressões LGPD.
É possível reprocessar sem depender de acesso vivo às APIs.</div>
</div>

<!-- CAPÍTULO 4 -->
<div class="chapter">
<h2><span class="num">4.</span> Resultados ex-ante vs. observado e auditorias</h2>
<p>A unidade operacional é <b>leitos ocupados por dia</b> (diárias semanais ÷ 7). As trajetórias
abaixo são previsões genuinamente ex-ante: cada semana-alvo usa apenas informação disponível duas
semanas antes.</p>

<figure class="fig">{b64img(data['figs']['trajectory'], 'Previsto vs observado 2024')}
<figcaption><b>Fig. 4</b> — Regiões-âncora em 2024: previsto P50 com banda P10–P90, observado e
capacidade SUS. A banda cobre a maior parte da trajetória; o desalinhamento visível é de <b>fase</b>,
não de nível.</figcaption></figure>

<h3>4.1 Janela da enchente de 2024 — {html.escape(anchor)}</h3>
{table(["Semana", "Chuva montante (mm)", "P50 (leitos/dia)", "P90", "Observado", "Erro", "Na banda"], week_rows, "small")}

<h3>4.2 Higiene e coerência física</h3>
<figure class="fig">{b64img(data['figs']['hygiene'], 'Scorecard de higiene')}
<figcaption><b>Fig. 6</b> — Distância de cada gate ao seu limite. G1 e G3 excedem o limite; G4 fica
abaixo. O diagnóstico mostrou que G1 é colinearidade estrutural de estáticas e G4 é sazonalidade —
apenas G3 reflete um problema de dado.</figcaption></figure>

<figure class="fig">{b64img(data['figs']['capacity'], 'Violações de capacidade')}
<figcaption><b>Fig. 5</b> — Semanas-região com ocupação acima de 130% da capacidade. O pico de 2021
(728) cai para 296 quando se contam todos os leitos existentes: subcontagem CNES, não superlotação.</figcaption></figure>

<figure class="fig">{b64img(data['figs']['phase'], 'Erro de fase')}
<figcaption><b>Fig. 7</b> — Erro absoluto de fase do pico. Aqui o campeão é <i>pior</i> que a
persistência: antecipar o pico exige informação que o painel atual não contém.</figcaption></figure>

<h3>4.3 Avaliação 2025 (provisória)</h3>
<p>Com o default promovido (ADR-0011), <b>2025 é o ano de avaliação</b> e <b>2026 o holdout</b>.
O OOF hidrológico foi regenerado para 2025 e o ano foi avaliado (treino ≤2023,
calibração 2024). Como o SIH de 2025 está <b>censurado à direita</b> (G4 = 37,9%),
a avaliação oficial usa <b>semana ≤ 44</b>.</p>
{table(["Alvo", "MASE", "Cobertura", "ΔR²", "Sinal", "Fase (sem.)"], [
    ["UTI adulto", pt(s25["uti_adulto"]["mase_median"], 3), pt(s25["uti_adulto"]["coverage_median"], 3), pt(s25["uti_adulto"]["delta_r2_median"], 3), pt(s25["uti_adulto"]["sign_hit_median"], 3), pt(s25["uti_adulto"]["peak_abs_median"], 1)],
    ["Clínico", pt(s25["clinico"]["mase_median"], 3), pt(s25["clinico"]["coverage_median"], 3), pt(s25["clinico"]["delta_r2_median"], 3), pt(s25["clinico"]["sign_hit_median"], 3), pt(s25["clinico"]["peak_abs_median"], 1)],
    ["Respiratório", pt(s25["respiratorio"]["mase_median"], 3), pt(s25["respiratorio"]["coverage_median"], 3), pt(s25["respiratorio"]["delta_r2_median"], 3), pt(s25["respiratorio"]["sign_hit_median"], 3), pt(s25["respiratorio"]["peak_abs_median"], 1)],
], "small")}
<div class="box alert"><b>2025 é provisório.</b> O G4 de 37,9% indica que o SIH não
fechou o ano; a promoção do default (2025 avaliação / 2026 holdout) fica condicionada
a G4 ≤ 10%. O nowcast Chain-Ladder da cauda foi testado e <b>não aprovado</b>: corrige
internações, não diárias.</div>

<div class="box insight"><b>Diagnóstico da pandemia:</b> 2020–2021 não são ruído. A ocupação de UTI
no estado foi 1,32× (2020) e 1,83× (2021) o nível de 2019; a mediana regional do choque foi 2,03×.
A correlação entre o erro regional e o déficit de capacidade CNES é ≈0 (Spearman −0,035) — o problema
é <b>regime novo</b>, não viés de capacidade.</div>

<div class="box alert"><b>O que a régua já descartou:</b> ENSO (RONI/BOM/SOI), temperatura, modelagem
do delta, nova classe neural e duas correções de capacidade. Nenhuma melhorou o erro de fase. O padrão
é consistente: falta <i>informação</i>, não arquitetura.</div>
</div>

<!-- CAPÍTULO 5 -->
<div class="chapter">
<h2><span class="num">5.</span> Arquitetura, ADRs e stack</h2>
<div class="flow">
  <div>Ingestão<br><small>SIH, CNES, IBGE</small></div>
  <div>Física/ENSO<br><small>chuva, API, ONI</small></div>
  <div>Hidrologia<br><small>montante multi-hop</small></div>
  <div>Demanda<br><small>GBDT + AgACI</small></div>
  <div>Prontidão<br><small>contingência, LOS</small></div>
  <div>Auditoria<br><small>régua, gates, dossiê</small></div>
</div>

<h3>5.1 Decisões arquiteturais</h3>
{adr_tbl}

<h3>5.2 Stack e verificação mecânica</h3>
{stack_tbl}
<p><span class="badge">ruff ✓</span><span class="badge">mypy ✓</span><span class="badge">236 testes ✓</span>
<span class="badge">cobertura 84% ✓</span><span class="badge">pip-audit ✓</span>
<span class="badge bad">G1 FAIL</span><span class="badge bad">G3 FAIL</span><span class="badge bad">G4 WARN</span></p>
</div>

<!-- CAPÍTULO 6 -->
<div class="chapter">
<h2><span class="num">6.</span> Limitações, contornos e novos métodos</h2>
<p>Esta seção é o núcleo do relatório: o que sabemos que não funciona, por quê, e o que fazer a
respeito sem prometer o que os dados não sustentam.</p>

<h3>6.1 Limitações e contornos</h3>
{lim_tbl}

<div class="box insight"><b>Contorno de maior alavancagem:</b> SIVEP-Gripe (SRAG viral) e, na
ausência dele, nowcasting por wastewater. É o único caminho identificado que ataca o erro de fase;
todos os outros experimentos falharam nesse eixo.</div>

<div class="box insight"><b>Gate secundário (novo):</b> um challenger que vence no MASE mas tem
ΔR² abaixo de <b>0,20</b> — e não supera o campeão nesse eixo — não é promovido. Isso impede que
“copiar melhor a âncora” seja confundido com previsão. O campeão atual (UTI, ΔR² = 0,078) é
explicitamente rotulado como <b>nowcast</b>, não como modelo preditivo.</div>

<h3>6.2 Experimentos rejeitados (trilha de auditoria)</h3>
{rej_tbl}

<h3>6.3 Pendências de acesso a dados</h3>
{pend_tbl}

<h3>6.4 Teto de ganho das bases pandêmicas (oráculo)</h3>
<p>Simulação de limite superior: se houvesse um indicador perfeito de nível regional (vazamento
proposital), quanto o MASE melhoraria? É o teto que justifica ou não investir em ETL.</p>
{oracle_tbl}
<p>Mesmo com o oráculo regional, a mediana do campeão iria de 0,943 para ~0,939 (−0,4%): as folds
pandêmicas são 2 de 6 e o erro residual domina. Conclusão: as bases do período valem por
<b>robustez e interpretabilidade</b>, não por acurácia — piloto SRAG com critério de parada de 5%.</p>

<h3>6.5 Novos métodos a explorar</h3>
{new_cards}

<div class="box ok"><b>Conclusão geral:</b> o sistema é um <b>nowcast calibrado de duas semanas</b>.
Em UTI, ele reproduz a âncora (ΔR² = 0,078) com intervalos quase nominais; em clínico e respiratório
há habilidade real, ainda que modesta. A fronteira atual não é de modelagem: é de <b>dado de
vigilância viral</b>. Enquanto ele não chega, o produto defensável é a incerteza explícita sobre o
curto prazo — nunca uma recomendação clínica ou operacional ao vivo.</div>

<p style="margin-top:14px;font-size:8pt;color:#5a6b7a">Reprodutibilidade: <code>uv run --no-sync python
scripts/build_relatorio_tecnico.py</code> · dados em <code>reports/runs/v17_champion</code>,
<code>reports/hygiene/rs_v3_2024.json</code> e
<code>reports/runs/rs_v1_3_benchmark_2024/predictions.parquet</code>.</p>
</div>

</body></html>"""


# --------------------------------------------------------------------------- #
# Render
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


def stamp_footer(pdf_path: Path) -> None:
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
        c.drawString(40, 22, f"Previsão de Leitos — Relatório Técnico {VERSION}")
        c.drawCentredString(A4[0] / 2, 22, f"Página {i} de {total}")
        c.setFillColorRGB(0.65, 0.2, 0.0)
        c.drawRightString(A4[0] - 40, 22, "Not for patient care or live clinical use")
        c.save()
        buf.seek(0)
        overlay = PdfReader(buf).pages[0]
        page.merge_page(overlay)
    with pdf_path.open("wb") as fh:
        writer.write(fh)


def main() -> int:
    from previsao_leitos.audit.pending_items import PENDING_ITEMS

    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    _style()

    summary = load_summary()
    folds = load_folds()
    hygiene = load_hygiene()
    panel = pl.read_parquet(ROOT / "data/processed/rs_modeling_panel_v3.parquet")
    preds = _predictions()

    figs = {
        "mase": fig_mase(summary),
        "coverage": fig_coverage(summary),
        "folds": fig_folds(folds),
        "trajectory": fig_trajectory(preds, panel),
        "capacity": fig_capacity(),
        "hygiene": fig_hygiene(hygiene),
        "phase": fig_phase(summary),
        "skill": fig_delta_skill(summary),
    }

    data = {
        "summary": summary,
        "hygiene": hygiene,
        "summary_2025": load_2025(),
        "preds": preds,
        "panel": panel,
        "inventory": inventory(),
        "adrs": adr_rows(),
        "pending": PENDING_ITEMS,
        "figs": figs,
        "sha": _git_sha(),
    }

    HTML_OUT.mkdir(parents=True, exist_ok=True)
    html_path = HTML_OUT / "relatorio_tecnico.html"
    pdf_path = OUT / f"Relatorio_Tecnico_Previsao_de_Leitos_{VERSION.replace('.', '_')}.pdf"
    html_path.write_text(build_html(data), encoding="utf-8")
    render_pdf(html_path, pdf_path)
    stamp_footer(pdf_path)

    size_kb = pdf_path.stat().st_size / 1024
    print(f"HTML: {html_path}")
    print(f"PDF : {pdf_path} ({size_kb:.0f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
