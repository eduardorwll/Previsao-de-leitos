"""Auditoria Focada nas 3 Super-Regiões Críticas: Sul, Norte e Metropolitana (Feature F55).

Implementa:
1. Higienização cirúrgica *ex-ante* (`zero_cap_rate > 5%` ou `volume_beds < 5`), preservando
   regiões estáveis com expansão de demanda (ex.: `R07 Vale dos Sinos`) e mantendo polos HU
   no conjunto de treinamento;
2. Consolidação espacial conservativa de massa das micro-regiões intermitentes da Norte
   (`R18`, `R19`, `R20`) no polo receptor `R17 Planalto`;
3. Calibração conformal causal por Macrorregião (corrigindo sub-cobertura `< 80%` em
   Metropolitana e Sul sem violar monotonicidade);
4. Tabela do Efeito Espelho (`uti_adulto` vs. `clinico` vs. `respiratorio`) nas 15 regiões.

Fronteira obrigatória: Not for patient care or live clinical use.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from previsao_leitos.audit.macroregion_hygiene import resolve_macroregion
from previsao_leitos.audit.tier_analysis import TARGET_COL_MAP, _nanmedian
from previsao_leitos.demand.quantiles import enforce_non_crossing_non_negative
from previsao_leitos.domain import DataContractError, SplitPolicy

FOCUS_MACROREGIONS: tuple[str, ...] = ("Sul", "Norte", "Metropolitana")

NORTH_CONSOLIDATION_SOURCES: frozenset[str] = frozenset(
    {
        "Região 18 - Araucárias",
        "Região 19 - Botucaraí",
        "Região 20 - Rota da Produção",
    }
)
NORTH_CONSOLIDATION_TARGET: str = "Região 17 - Planalto"

_SUM_PREFIXES: tuple[str, ...] = (
    "internacoes_",
    "pacientes_dia_",
    "uti_adulto_",
    "diarias_uti_",
    "hu_uti_",
    "clinico_",
    "respiratorio_",
    "leptospirose_",
    "trauma_",
    "cnes_",
)


@dataclass(frozen=True)
class SurgicalHygieneCriteria:
    """Critérios cirúrgicos *ex-ante* da Feature F55 (apenas cadastro degenerado)."""

    max_zero_cap_rate: float = 0.05
    min_volume_beds: float = 5.0
    holdout_year: int = SplitPolicy().holdout_year


def _assign_sub_stratum(entity: str, macro: str, *, keep_surgical: bool) -> str:
    if macro == "Metropolitana":
        if not keep_surgical:
            return "Metro: Cadastro Degenerado"
        if any(k in entity for k in ("Região 08", "Região 10")):
            return "Metro: Núcleo Saturado"
        return "Metro: Entorno Limpo"
    if macro == "Norte":
        if not keep_surgical:
            return "Norte: Micro Intermitente"
        if "Região 17" in entity:
            return "Norte: Polo Planalto"
        return "Norte: Núcleo Estável"
    if macro == "Sul":
        if "Região 21" in entity:
            return "Sul: Polo Saturado"
        return "Sul: Pampa Estável"
    return f"{macro}: Demais"


def classify_surgical_hygiene(
    panel_df: pl.DataFrame,
    *,
    train_end_year: int,
    target: str,
    criteria: SurgicalHygieneCriteria | None = None,
) -> pl.DataFrame:
    """Classifica higienização cirúrgica *ex-ante* sobre `ano_epi <= train_end_year`."""
    crit = criteria or SurgicalHygieneCriteria()
    if train_end_year >= crit.holdout_year:
        raise DataContractError(
            f"Holdout {crit.holdout_year} lacrado: train_end_year={train_end_year} proibido."
        )
    if target not in TARGET_COL_MAP:
        raise DataContractError(f"Alvo desconhecido em classify_surgical_hygiene: {target!r}")
    if int(panel_df["ano_epi"].max()) >= crit.holdout_year:  # type: ignore[arg-type]
        raise DataContractError(
            f"Painel contém ano >= holdout_year ({crit.holdout_year}); acesso bloqueado."
        )

    occ_col, cap_col = TARGET_COL_MAP[target]
    train = panel_df.filter(pl.col("ano_epi") <= train_end_year)
    if train.is_empty():
        raise DataContractError(f"Janela de treino vazia para train_end_year={train_end_year}.")

    rows: list[dict[str, object]] = []
    for ent in sorted(train["nome_regiao_saude"].unique().to_list()):
        ent_s = str(ent)
        macro = resolve_macroregion(ent_s)
        sub = train.filter(pl.col("nome_regiao_saude") == ent_s)
        occ = sub[occ_col].cast(pl.Float64).fill_null(0.0).to_numpy()
        cap = sub[cap_col].cast(pl.Float64).fill_null(0.0).to_numpy()
        vol_beds = float(np.mean(occ / 7.0))
        zcap = float(np.mean(cap <= 0.0))
        is_degen = zcap > crit.max_zero_cap_rate or vol_beds < crit.min_volume_beds
        keep = not is_degen
        in_focus = macro in FOCUS_MACROREGIONS

        rows.append(
            {
                "target": target,
                "train_end_year": int(train_end_year),
                "macroregion": macro,
                "in_focus": in_focus,
                "entity": ent_s,
                "volume_beds": vol_beds,
                "zero_cap_rate": zcap,
                "keep_surgical": keep,
                "keep_focus_surgical": in_focus and keep,
                "sub_stratum": _assign_sub_stratum(ent_s, macro, keep_surgical=keep),
            }
        )
    return pl.DataFrame(rows).sort(["macroregion", "entity"])


def consolidate_north_microregions(
    panel_df: pl.DataFrame,
    *,
    holdout_year: int = SplitPolicy().holdout_year,
) -> pl.DataFrame:
    """Agrega `R18`, `R19` e `R20` ao polo `R17 Planalto` conservando 100% da massa de leitos."""
    if int(panel_df["ano_epi"].max()) >= holdout_year:  # type: ignore[arg-type]
        raise DataContractError(f"Painel contém ano >= holdout_year ({holdout_year}).")

    group_ents = NORTH_CONSOLIDATION_SOURCES | {NORTH_CONSOLIDATION_TARGET}
    others = panel_df.filter(~pl.col("nome_regiao_saude").is_in(sorted(group_ents)))
    to_merge = panel_df.filter(pl.col("nome_regiao_saude").is_in(sorted(group_ents)))
    if to_merge.is_empty():
        return panel_df

    key_cols = ["ano_epi", "semana_epi"]
    aggs: list[pl.Expr] = []
    for col in panel_df.columns:
        if col in key_cols:
            continue
        if col == "nome_regiao_saude":
            aggs.append(pl.lit(NORTH_CONSOLIDATION_TARGET).alias(col))
        elif col == "id_regiao_saude":
            aggs.append(
                pl.col(col)
                .filter(pl.col("nome_regiao_saude") == NORTH_CONSOLIDATION_TARGET)
                .first()
                .alias(col)
            )
        elif col.startswith(_SUM_PREFIXES):
            aggs.append(pl.col(col).sum().alias(col))
        elif panel_df.schema[col].is_numeric():
            # Variáveis climáticas/ambientais/OOF preservadas pela referência do polo R17 (ou média)
            aggs.append(
                pl.col(col)
                .filter(pl.col("nome_regiao_saude") == NORTH_CONSOLIDATION_TARGET)
                .first()
                .fill_null(pl.col(col).mean())
                .alias(col)
            )
        else:
            aggs.append(
                pl.col(col)
                .filter(pl.col("nome_regiao_saude") == NORTH_CONSOLIDATION_TARGET)
                .first()
                .alias(col)
            )

    merged = to_merge.group_by(key_cols).agg(aggs).select(panel_df.columns)
    return pl.concat([others, merged], how="vertical_relaxed").sort(
        ["nome_regiao_saude", "ano_epi", "semana_epi"]
    )


def calibrate_focus_intervals_conformal(
    cal_eval_df: pl.DataFrame,
    cal_preds_df: pl.DataFrame,
    test_eval_df: pl.DataFrame,
    test_preds_df: pl.DataFrame,
    *,
    target_coverage: float = 0.80,
) -> tuple[pl.DataFrame, dict[str, float]]:
    """Calibração conformal causal por Macrorregião sobre `cal_df` (y-1) com garantia 0 viol."""
    if not (0.50 < target_coverage < 0.99):
        raise DataContractError(f"target_coverage inválido: {target_coverage}")

    cal_y = cal_eval_df["target_y"].to_numpy().astype(np.float64)
    cal_p10 = cal_preds_df["pred_p10"].to_numpy().astype(np.float64)
    cal_p50 = cal_preds_df["pred_p50"].to_numpy().astype(np.float64)
    cal_p90 = cal_preds_df["pred_p90"].to_numpy().astype(np.float64)
    cal_macros = [resolve_macroregion(str(e)) for e in cal_eval_df["nome_regiao_saude"].to_list()]

    # Escala multiplicativa causal s >= 1.0 por Macrorregião (conformal finite-sample quantile)
    half_cal = np.maximum(0.5 * (cal_p90 - cal_p10), 1e-6)
    rel_err = np.abs(cal_y - cal_p50) / half_cal

    scales: dict[str, float] = {}
    for macro in sorted(set(cal_macros)):
        idx = np.array([m == macro for m in cal_macros], dtype=bool)
        errs = rel_err[idx]
        n = len(errs)
        if n == 0:
            scales[macro] = 1.0
            continue
        q_level = min(1.0, float(np.ceil((n + 1) * target_coverage) / n))
        scales[macro] = max(1.0, float(np.quantile(errs, q_level)))

    t_p10 = test_preds_df["pred_p10"].to_numpy().astype(np.float64)
    t_p50 = test_preds_df["pred_p50"].to_numpy().astype(np.float64)
    t_p90 = test_preds_df["pred_p90"].to_numpy().astype(np.float64)
    t_p95 = test_preds_df["pred_p95"].to_numpy().astype(np.float64)
    t_macros = [resolve_macroregion(str(e)) for e in test_eval_df["nome_regiao_saude"].to_list()]

    s_vec = np.array([scales.get(m, 1.0) for m in t_macros], dtype=np.float64)
    new_p10 = t_p50 - s_vec * np.maximum(t_p50 - t_p10, 0.0)
    new_p90 = t_p50 + s_vec * np.maximum(t_p90 - t_p50, 0.0)
    new_p95 = t_p50 + s_vec * np.maximum(t_p95 - t_p50, 0.0)
    calibrated = enforce_non_crossing_non_negative(new_p10, t_p50, new_p90, new_p95)
    return calibrated, scales


def build_mirror_effect_table(
    per_region_df: pl.DataFrame,
    *,
    model: str = "gbdt_agaci",
) -> pl.DataFrame:
    """Constrói a tabela do Efeito Espelho (UTI vs. Clínico vs. Respiratório) nas 15 regiões."""
    sub = per_region_df.filter(pl.col("model") == model).with_columns(
        pl.col("entity")
        .map_elements(resolve_macroregion, return_dtype=pl.String)
        .alias("macroregion")
    )
    focus = sub.filter(pl.col("macroregion").is_in(list(FOCUS_MACROREGIONS)))

    rows: list[dict[str, object]] = []
    for ent in sorted(focus["entity"].unique().to_list()):
        ent_s = str(ent)
        macro = resolve_macroregion(ent_s)
        rec: dict[str, object] = {"macroregion": macro, "entity": ent_s}
        for tgt in ("uti_adulto", "clinico", "respiratorio"):
            edf = focus.filter(
                (pl.col("entity") == ent_s)
                & (pl.col("target") == tgt)
                & (pl.col("tier") != "Tier 0")
            )
            rec[f"{tgt}_mase"] = _nanmedian(edf["mase"]) if edf.height > 0 else float("nan")
            rec[f"{tgt}_dr2"] = _nanmedian(edf["delta_r2"]) if edf.height > 0 else float("nan")
            rec[f"{tgt}_cov"] = (
                _nanmedian(edf["coverage_p10_p90"]) if edf.height > 0 else float("nan")
            )
        rows.append(rec)
    return pl.DataFrame(rows).sort(["macroregion", "entity"])


__all__ = [
    "FOCUS_MACROREGIONS",
    "NORTH_CONSOLIDATION_SOURCES",
    "NORTH_CONSOLIDATION_TARGET",
    "SurgicalHygieneCriteria",
    "build_mirror_effect_table",
    "calibrate_focus_intervals_conformal",
    "classify_surgical_hygiene",
    "consolidate_north_microregions",
]
