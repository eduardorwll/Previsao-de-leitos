"""Auditoria de Higienização Estrutural por Macrorregião de Saúde (Feature F54).

Implementa dois braços metodológicos complementares (TRIPOD+AI / PROBAST+AI / RECORD):
1. Braço A — Higienização *ex-ante* (Filtros A, B e C computados estritamente sobre
   `ano_epi <= train_end_year`, bloqueando `holdout_year=2026`), permitindo comparar
   *Antes vs. Depois* por Macrorregião nos modos Avaliação-only e Re-treino Higienizado.
2. Braço B — Diagnóstico de influência *Leave-Region-Out* por Macrorregião e estado,
   distinguindo falhas concentradas em 1-2 outliers estruturais de falhas sistêmicas.

Fronteira obrigatória: Not for patient care or live clinical use.
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass
from typing import Literal

import numpy as np
import polars as pl

from previsao_leitos.audit.tier_analysis import (
    TARGET_COL_MAP,
    _nanmedian,
    evaluate_pooling_ablation_decision,
)
from previsao_leitos.domain import DataContractError, SplitPolicy

#: Mapa oficial das 30 Regiões de Saúde do RS para as 7 Macrorregiões SES-RS (CIB/RS 555/2012).
RS_MACROREGION_MAP: dict[str, str] = {
    "01": "Centro-Oeste",
    "02": "Centro-Oeste",
    "03": "Centro-Oeste",
    "04": "Metropolitana",
    "05": "Metropolitana",
    "06": "Metropolitana",
    "07": "Metropolitana",
    "08": "Metropolitana",
    "09": "Metropolitana",
    "10": "Metropolitana",
    "11": "Missioneira",
    "12": "Missioneira",
    "13": "Missioneira",
    "14": "Missioneira",
    "15": "Norte",
    "16": "Norte",
    "17": "Norte",
    "18": "Norte",
    "19": "Norte",
    "20": "Norte",
    "21": "Sul",
    "22": "Sul",
    "23": "Serra",
    "24": "Serra",
    "25": "Serra",
    "26": "Serra",
    "27": "Vales",
    "28": "Vales",
    "29": "Vales",
    "30": "Vales",
}

HygieneScenario = Literal["complete", "no_filter_a", "no_filter_b", "clean_abc"]

_REGION_CODE_RE = re.compile(r"Regi[ãa]o\s+(\d{2})")


def resolve_macroregion(entity: str) -> str:
    """Resolve o nome da Macrorregião de Saúde SES-RS a partir do nome da região (`Região XX`)."""
    match = _REGION_CODE_RE.search(entity)
    if match is None:
        raise DataContractError(f"Não foi possível extrair código de região RS de: {entity!r}")
    code = match.group(1)
    if code not in RS_MACROREGION_MAP:
        raise DataContractError(f"Código de região RS desconhecido: {code!r} ({entity!r})")
    return RS_MACROREGION_MAP[code]


@dataclass(frozen=True)
class HygieneCriteria:
    """Critérios determinísticos *ex-ante* dos Filtros A, B e C (Feature F54)."""

    min_volume_beds_a: float = 5.0
    max_demand_cv_a: float = 1.5
    max_zero_cap_rate_a: float = 0.0
    min_hub_volume_beds_b: float = 40.0
    max_g3_viol_rate_c: float = 0.05
    max_cnes_yoy_jump_c: float = 2.0
    g3_ratio_threshold: float = 1.30
    holdout_year: int = SplitPolicy().holdout_year


def _compute_cnes_yoy_jump(sub: pl.DataFrame, cap_col: str) -> float:
    """Calcula a maior razão anual consecutiva de capacidade CNES média (max/min YoY)."""
    yr_cap = (
        sub.group_by("ano_epi")
        .agg(pl.col(cap_col).cast(pl.Float64).mean().alias("cap_mean"))
        .sort("ano_epi")
    )
    vals = [float(v) for v in yr_cap["cap_mean"].to_list() if v is not None and np.isfinite(v)]
    max_jump = 1.0
    for prev, curr in itertools.pairwise(vals):
        if prev > 0.0 and curr > 0.0:
            ratio = max(curr / prev, prev / curr)
            if ratio > max_jump:
                max_jump = ratio
    return float(max_jump)


def classify_hygiene_flags(
    panel_df: pl.DataFrame,
    *,
    train_end_year: int,
    target: str,
    criteria: HygieneCriteria | None = None,
) -> pl.DataFrame:
    """Classifica flags *ex-ante* (Filtros A, B, C) apenas sobre `ano_epi <= train_end_year`.

    Bloqueia explicitamente qualquer uso do `holdout_year` (2026).
    """
    crit = criteria or HygieneCriteria()
    if train_end_year >= crit.holdout_year:
        raise DataContractError(
            f"Holdout {crit.holdout_year} lacrado: train_end_year={train_end_year} proibido."
        )
    if target not in TARGET_COL_MAP:
        raise DataContractError(f"Alvo desconhecido em classify_hygiene_flags: {target!r}")
    if int(panel_df["ano_epi"].max()) >= crit.holdout_year:  # type: ignore[arg-type]
        raise DataContractError(
            f"Painel contém ano >= holdout_year ({crit.holdout_year}); acesso bloqueado."
        )

    occ_col, cap_col = TARGET_COL_MAP[target]
    train = panel_df.filter(pl.col("ano_epi") <= train_end_year)
    if train.is_empty():
        raise DataContractError(f"Janela de treino vazia para train_end_year={train_end_year}.")

    has_hu_col = "hu_uti_adulto_diarias" in train.columns
    rows: list[dict[str, object]] = []

    for ent in sorted(train["nome_regiao_saude"].unique().to_list()):
        ent_s = str(ent)
        sub = train.filter(pl.col("nome_regiao_saude") == ent_s)
        occ = sub[occ_col].cast(pl.Float64).fill_null(0.0).to_numpy()
        cap = sub[cap_col].cast(pl.Float64).fill_null(0.0).to_numpy()

        beds_daily = occ / 7.0
        vol_beds = float(np.mean(beds_daily))
        cap_mean = float(np.mean(cap))
        zero_cap_rate = float(np.mean(cap <= 0.0))

        pos_mask = cap > 0.0
        if np.any(pos_mask):
            ratios = beds_daily[pos_mask] / cap[pos_mask]
            g3_viol_rate = float(np.mean(ratios > crit.g3_ratio_threshold))
        else:
            g3_viol_rate = 0.0

        demand_cv = float(np.std(beds_daily) / vol_beds) if vol_beds > 1e-9 else float("nan")
        has_hu = (
            bool(float(sub["hu_uti_adulto_diarias"].cast(pl.Float64).fill_null(0.0).sum()) > 0.0)
            if has_hu_col
            else False
        )
        cnes_jump = _compute_cnes_yoy_jump(sub, cap_col)

        is_tier0 = vol_beds <= 1e-9 and cap_mean <= 1e-9
        flag_a = is_tier0 or (
            zero_cap_rate > crit.max_zero_cap_rate_a
            or vol_beds < crit.min_volume_beds_a
            or (np.isfinite(demand_cv) and demand_cv > crit.max_demand_cv_a)
        )
        # Filtro B aplica-se a polos terciários HU saturados em UTI adulto (sem GERINT aberto)
        flag_b = bool(target == "uti_adulto" and has_hu and vol_beds >= crit.min_hub_volume_beds_b)
        flag_c = bool(
            g3_viol_rate >= crit.max_g3_viol_rate_c or cnes_jump > crit.max_cnes_yoy_jump_c
        )

        reasons: list[str] = []
        if is_tier0:
            reasons.append("Sem oferta no alvo (Tier 0)")
        else:
            if flag_a:
                sub_r: list[str] = []
                if zero_cap_rate > crit.max_zero_cap_rate_a:
                    sub_r.append(f"zcap={zero_cap_rate * 100:.1f}%")
                if vol_beds < crit.min_volume_beds_a:
                    sub_r.append(f"vol={vol_beds:.1f}<{crit.min_volume_beds_a:.0f}")
                if np.isfinite(demand_cv) and demand_cv > crit.max_demand_cv_a:
                    sub_r.append(f"CV={demand_cv:.2f}>{crit.max_demand_cv_a:.1f}")
                reasons.append(f"Filtro A ({', '.join(sub_r)})")
            if flag_b:
                reasons.append(f"Filtro B (Polo HU vol={vol_beds:.1f} s/ GERINT)")
            if flag_c:
                sub_c: list[str] = []
                if g3_viol_rate >= crit.max_g3_viol_rate_c:
                    sub_c.append(f"G3={g3_viol_rate * 100:.1f}%")
                if cnes_jump > crit.max_cnes_yoy_jump_c:
                    sub_c.append(f"salto_CNES={cnes_jump:.2f}x")
                reasons.append(f"Filtro C ({', '.join(sub_c)})")

        rows.append(
            {
                "target": target,
                "train_end_year": int(train_end_year),
                "entity": ent_s,
                "macroregion": resolve_macroregion(ent_s),
                "volume_beds": vol_beds,
                "zero_cap_rate": zero_cap_rate,
                "g3_viol_rate": g3_viol_rate,
                "demand_cv": demand_cv,
                "cnes_yoy_jump": cnes_jump,
                "has_hu": has_hu,
                "is_tier0": is_tier0,
                "flag_a_cnes_fragile": flag_a,
                "flag_b_saturated_hub": flag_b,
                "flag_c_structural_break": flag_c,
                "keep_complete": not is_tier0,
                "keep_no_filter_a": not flag_a,
                "keep_no_filter_b": (not is_tier0) and (not flag_b),
                "keep_clean_abc": (not flag_a) and (not flag_b) and (not flag_c),
                "hygiene_reason": "; ".join(reasons) if reasons else "Elegível (sem anomalia)",
            }
        )

    return pl.DataFrame(rows).sort(["macroregion", "entity"])


def _pooled_mase(df: pl.DataFrame) -> float:
    denom = float(df["mae_pers"].fill_nan(0.0).sum())
    if denom <= 1e-12:
        return float("nan")
    return float(df["mae_model"].fill_nan(0.0).sum()) / denom


def compute_leave_region_out_influence(
    per_region_df: pl.DataFrame,
    *,
    target: str,
    model: str = "gbdt_agaci",
) -> pl.DataFrame:
    """Braço B: impacto *Leave-Region-Out* de cada região na sua Macrorregião e no estado."""
    sub = per_region_df.filter(
        (pl.col("target") == target) & (pl.col("model") == model) & (pl.col("tier") != "Tier 0")
    )
    if "macroregion" not in sub.columns:
        sub = sub.with_columns(
            pl.col("entity")
            .map_elements(resolve_macroregion, return_dtype=pl.String)
            .alias("macroregion")
        )
    state_mase_all = _pooled_mase(sub)
    state_dr2_all = _nanmedian(sub["delta_r2"])

    rows: list[dict[str, object]] = []
    for ent in sorted(sub["entity"].unique().to_list()):
        ent_s = str(ent)
        macro = resolve_macroregion(ent_s)
        macro_df = sub.filter(pl.col("macroregion") == macro)
        macro_wo = macro_df.filter(pl.col("entity") != ent_s)
        state_wo = sub.filter(pl.col("entity") != ent_s)
        ent_df = macro_df.filter(pl.col("entity") == ent_s)

        m_all = _pooled_mase(macro_df)
        d_all = _nanmedian(macro_df["delta_r2"])
        m_wo = _pooled_mase(macro_wo) if macro_wo.height > 0 else float("nan")
        d_wo = _nanmedian(macro_wo["delta_r2"]) if macro_wo.height > 0 else float("nan")
        s_wo = _pooled_mase(state_wo)
        sd_wo = _nanmedian(state_wo["delta_r2"])

        delta_macro_pct = (
            ((m_wo - m_all) / m_all) * 100.0
            if np.isfinite(m_wo) and np.isfinite(m_all) and m_all > 1e-12
            else float("nan")
        )
        delta_state_pct = (
            ((s_wo - state_mase_all) / state_mase_all) * 100.0
            if np.isfinite(s_wo) and np.isfinite(state_mase_all) and state_mase_all > 1e-12
            else float("nan")
        )

        rows.append(
            {
                "target": target,
                "model": model,
                "macroregion": macro,
                "entity": ent_s,
                "region_mase_median": _nanmedian(ent_df["mase"]),
                "region_dr2_median": _nanmedian(ent_df["delta_r2"]),
                "macro_mase_with": m_all,
                "macro_mase_without": m_wo,
                "macro_mase_delta_pct": delta_macro_pct,
                "macro_dr2_with": d_all,
                "macro_dr2_without": d_wo,
                "macro_dr2_delta": (d_wo - d_all)
                if np.isfinite(d_wo) and np.isfinite(d_all)
                else float("nan"),
                "state_mase_delta_pct": delta_state_pct,
                "state_dr2_delta": (sd_wo - state_dr2_all)
                if np.isfinite(sd_wo) and np.isfinite(state_dr2_all)
                else float("nan"),
            }
        )

    return pl.DataFrame(rows).sort("macro_mase_delta_pct")


def summarize_macroregion_before_after(
    per_region_df: pl.DataFrame,
    flags_df: pl.DataFrame,
    *,
    target: str,
    model: str = "gbdt_agaci",
    scenario: HygieneScenario = "clean_abc",
) -> pl.DataFrame:
    """Compara cada Macrorregião (e total RS) *Antes vs. Depois* de um cenário *ex-ante*."""
    keep_col = f"keep_{scenario}"
    if keep_col not in flags_df.columns:
        raise DataContractError(f"Cenário inválido: {scenario!r}")

    sub = per_region_df.filter(
        (pl.col("target") == target) & (pl.col("model") == model) & (pl.col("tier") != "Tier 0")
    )
    if "macroregion" not in sub.columns:
        sub = sub.with_columns(
            pl.col("entity")
            .map_elements(resolve_macroregion, return_dtype=pl.String)
            .alias("macroregion")
        )

    keep_map = flags_df.filter(pl.col("target") == target).select(
        ["entity", "train_end_year", pl.col(keep_col).alias("_keep")]
    )
    if "eval_year" in sub.columns:
        joined = sub.with_columns((pl.col("eval_year") - 2).alias("train_end_year")).join(
            keep_map, on=["entity", "train_end_year"], how="left"
        )
    else:
        latest = keep_map.group_by("entity").agg(pl.col("_keep").last())
        joined = sub.join(latest, on="entity", how="left")
    joined = joined.with_columns(pl.col("_keep").fill_null(False))

    rows: list[dict[str, object]] = []
    groups: list[tuple[str, pl.DataFrame]] = [
        (m, joined.filter(pl.col("macroregion") == m))
        for m in sorted(joined["macroregion"].unique().to_list())
    ]
    groups.append(("RS (Total Estadual)", joined))

    for grp_name, gdf in groups:
        after = gdf.filter(pl.col("_keep"))
        m_before = _pooled_mase(gdf)
        d_before = _nanmedian(gdf["delta_r2"])
        c_before = _nanmedian(gdf["coverage_p10_p90"])
        m_after = _pooled_mase(after) if after.height > 0 else float("nan")
        d_after = _nanmedian(after["delta_r2"]) if after.height > 0 else float("nan")
        c_after = _nanmedian(after["coverage_p10_p90"]) if after.height > 0 else float("nan")
        delta_pct = (
            ((m_after - m_before) / m_before) * 100.0
            if np.isfinite(m_after) and np.isfinite(m_before) and m_before > 1e-12
            else float("nan")
        )
        rows.append(
            {
                "target": target,
                "model": model,
                "scenario": scenario,
                "macroregion": grp_name,
                "n_regions_before": int(gdf["entity"].n_unique()),
                "n_regions_after": int(after["entity"].n_unique()),
                "mase_pool_before": m_before,
                "mase_pool_after": m_after,
                "mase_delta_pct": delta_pct,
                "dr2_before": d_before,
                "dr2_after": d_after,
                "cov_before": c_before,
                "cov_after": c_after,
            }
        )

    return pl.DataFrame(rows)


__all__ = [
    "RS_MACROREGION_MAP",
    "HygieneCriteria",
    "HygieneScenario",
    "classify_hygiene_flags",
    "compute_leave_region_out_influence",
    "evaluate_pooling_ablation_decision",
    "resolve_macroregion",
    "summarize_macroregion_before_after",
]
