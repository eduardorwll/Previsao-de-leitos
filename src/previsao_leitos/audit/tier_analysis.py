"""Auditoria estratificada ex-ante por prontidão de dados (Feature F53).

Implementa o protocolo em camadas definido em `spec/SPEC-f53-stratified-tier-audit.md`:
- Classificação estritamente ex-ante (`ano_epi <= train_end_year`, jamais usando erro);
- Tabela de atrito amostral (`RECORD`) e guarda programática do holdout `2026`;
- Avaliação estratificada por Tier (Tier 0..3), decomposição explicativa de erro
  regional (Spearman + regressão robusta) e régua pré-registrada para ablação
  *Treino Global vs. Treino Restrito*.

Fronteira obrigatória: Not for patient care or live clinical use.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl
from scipy.stats import spearmanr
from sklearn.linear_model import HuberRegressor

from previsao_leitos.audit.metrics import compute_xcorr_lag
from previsao_leitos.domain import PROVISIONAL_2025_MAX_WEEK, DataContractError, SplitPolicy

TIER_LABELS: dict[str, str] = {
    "Tier 0": "Sem oferta no alvo (excluída RECORD)",
    "Tier 1": "Polos Terciários / Dados Completos",
    "Tier 2": "Interior Estável",
    "Tier 3": "Cadastro Frágil / Baixo Volume",
}

TARGET_COL_MAP: dict[str, tuple[str, str]] = {
    "uti_adulto": ("uti_adulto_diarias", "cnes_uti_sus_leitos"),
    "uti_total": ("diarias_uti_total_ativas", "cnes_uti_sus_leitos"),
    "clinico": ("clinico_pacientes_dia", "cnes_total_sus_leitos"),
    "respiratorio": ("respiratorio_pacientes_dia", "cnes_total_sus_leitos"),
}

DEFAULT_ERROR_DRIVER_COLS: tuple[str, ...] = (
    "zero_cap_rate",
    "saturation_rate",
    "g3_viol_rate",
    "volume_beds",
    "demand_cv",
    "external_inflow_share",
)


@dataclass(frozen=True)
class TierCriteria:
    """Critérios ex-ante congelados para classificação de prontidão de dados (F53)."""

    tier1_min_beds: float = 30.0
    tier1_max_g3_rate: float = 0.05
    tier2_min_beds: float = 10.0
    saturation_ratio: float = 0.90
    g3_ratio: float = 1.30
    holdout_year: int | None = None


def _resolve_holdout(criteria: TierCriteria) -> int:
    return (
        SplitPolicy().holdout_year if criteria.holdout_year is None else int(criteria.holdout_year)
    )


def _assert_no_holdout(df: pl.DataFrame, *, holdout_year: int, context: str) -> None:
    for col in ("ano_epi", "eval_year", "origin_year", "target_year", "ano"):
        if col in df.columns and df.height > 0:
            max_val = df[col].max()
            if isinstance(max_val, (int, float)) and int(max_val) >= holdout_year:
                raise DataContractError(
                    f"Violação de holdout ({holdout_year}) detectada em '{context}' "
                    f"(coluna '{col}'={max_val})."
                )


def _nanmedian(series: pl.Series) -> float:
    arr = series.cast(pl.Float64).to_numpy()
    finite = arr[np.isfinite(arr)]
    return float(np.median(finite)) if finite.size > 0 else float("nan")


def suppress_small_cell_lgpd(value: int | float | None) -> str:
    """Aplica supressão LGPD n < 5 em contagens publicadas (ADR-0005 Opção B)."""
    if value is None or not np.isfinite(float(value)):
        return "0"
    n = round(float(value))
    if n <= 0:
        return "0"
    if n < 5:
        return "<5 (sup.)"
    return f"{n:,}".replace(",", ".")


def compute_external_inflow_share(
    w_ref_df: pl.DataFrame,
    ibge_df: pl.DataFrame,
    panel_train_df: pl.DataFrame,
    *,
    entity_col: str = "nome_regiao_saude",
) -> pl.DataFrame:
    """Calcula a fração de fluxo externo inter-regional via W_ref (<= 2022)."""
    req_w = {"id_municipio_residencia_6d", "id_municipio_estabelecimento_6d", "diarias_uti_total"}
    req_i = {"id_municipio", "id_regiao_saude", entity_col}
    if not req_w.issubset(set(w_ref_df.columns)) or not req_i.issubset(set(ibge_df.columns)):
        raise DataContractError("Colunas obrigatórias ausentes em W_ref ou IBGE.")

    mun_map = ibge_df.select(
        [
            pl.col("id_municipio").cast(pl.Utf8).str.slice(0, 6).alias("mun6"),
            pl.col("id_regiao_saude").cast(pl.Utf8).alias("id_regiao"),
            pl.col(entity_col).cast(pl.Utf8).alias("entity"),
        ]
    ).unique(subset=["mun6"])
    flows = (
        w_ref_df.join(
            mun_map.rename({"mun6": "id_municipio_residencia_6d", "id_regiao": "reg_orig"}).select(
                ["id_municipio_residencia_6d", "reg_orig"]
            ),
            on="id_municipio_residencia_6d",
            how="left",
        )
        .join(
            mun_map.rename(
                {"mun6": "id_municipio_estabelecimento_6d", "id_regiao": "reg_dest"}
            ).select(["id_municipio_estabelecimento_6d", "reg_dest", "entity"]),
            on="id_municipio_estabelecimento_6d",
            how="left",
        )
        .filter(
            pl.col("reg_orig").is_not_null()
            & pl.col("reg_dest").is_not_null()
            & (pl.col("reg_orig") != pl.col("reg_dest"))
        )
        .group_by("entity")
        .agg(pl.col("diarias_uti_total").sum().cast(pl.Float64).alias("ext_uti_diarias"))
    )

    tot = (
        panel_train_df.group_by(entity_col)
        .agg(pl.col("uti_adulto_diarias").sum().cast(pl.Float64).alias("tot_uti_diarias"))
        .rename({entity_col: "entity"})
    )

    return (
        tot.join(flows, on="entity", how="left")
        .with_columns(pl.col("ext_uti_diarias").fill_null(0.0))
        .with_columns(
            pl.when(pl.col("tot_uti_diarias") > 1.0)
            .then((pl.col("ext_uti_diarias") / pl.col("tot_uti_diarias")).clip(0.0, 1.0))
            .otherwise(0.0)
            .alias("external_inflow_share")
        )
        .select(["entity", "external_inflow_share"])
    )


def classify_regions_ex_ante(
    panel: pl.DataFrame,
    *,
    train_end_year: int,
    target: str = "uti_adulto",
    entity_col: str = "nome_regiao_saude",
    criteria: TierCriteria | None = None,
    external_inflow_df: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Classifica regiões em Tier 0..3 usando estritamente `ano_epi <= train_end_year`."""
    crit = criteria or TierCriteria()
    holdout_year = _resolve_holdout(crit)
    if train_end_year >= holdout_year:
        raise DataContractError(
            f"train_end_year ({train_end_year}) atinge ou excede o holdout ({holdout_year})."
        )
    _assert_no_holdout(panel, holdout_year=holdout_year, context="classify_regions_ex_ante")

    if target not in TARGET_COL_MAP:
        raise DataContractError(f"Alvo desconhecido em classify_regions_ex_ante: {target!r}")
    occ_col, cap_col = TARGET_COL_MAP[target]
    for col in (entity_col, "ano_epi", occ_col, cap_col):
        if col not in panel.columns:
            raise DataContractError(f"Coluna obrigatória ausente no painel: {col!r}")

    train = panel.filter(pl.col("ano_epi") <= train_end_year)
    if train.is_empty():
        raise DataContractError(f"Painel de treino vazio para ano_epi <= {train_end_year}.")

    has_hu = "hu_uti_adulto_diarias" in train.columns
    beds_expr = pl.col(occ_col).cast(pl.Float64) / 7.0
    cap_expr = pl.col(cap_col).cast(pl.Float64)

    aggs: list[pl.Expr] = [
        beds_expr.mean().alias("volume_beds"),
        cap_expr.mean().alias("cnes_cap_mean"),
        ((beds_expr > 0.0) & (cap_expr <= 0.0)).mean().cast(pl.Float64).alias("zero_cap_rate"),
        ((cap_expr > 0.0) & (beds_expr / cap_expr >= crit.saturation_ratio))
        .mean()
        .cast(pl.Float64)
        .alias("saturation_rate"),
        ((cap_expr > 0.0) & (beds_expr / cap_expr > crit.g3_ratio))
        .mean()
        .cast(pl.Float64)
        .alias("g3_viol_rate"),
        (beds_expr.std() / (beds_expr.mean() + 1e-6)).cast(pl.Float64).alias("demand_cv"),
        pl.len().alias("n_train_weeks"),
    ]
    if has_hu:
        aggs.append(pl.col("hu_uti_adulto_diarias").cast(pl.Float64).mean().alias("hu_uti_mean"))
    else:
        aggs.append(pl.lit(0.0).alias("hu_uti_mean"))

    stats = train.group_by(entity_col).agg(aggs).rename({entity_col: "entity"}).sort("entity")
    if external_inflow_df is not None and not external_inflow_df.is_empty():
        stats = stats.join(
            external_inflow_df.select(["entity", "external_inflow_share"]),
            on="entity",
            how="left",
        ).with_columns(pl.col("external_inflow_share").fill_null(0.0))
    else:
        stats = stats.with_columns(pl.lit(0.0).alias("external_inflow_share"))

    tiers: list[str] = []
    labels: list[str] = []
    reasons: list[str] = []
    for row in stats.to_dicts():
        vol = float(row["volume_beds"] or 0.0)
        cap = float(row["cnes_cap_mean"] or 0.0)
        zcr = float(row["zero_cap_rate"] or 0.0)
        g3r = float(row["g3_viol_rate"] or 0.0)
        hu = float(row["hu_uti_mean"] or 0.0)
        if vol <= 1e-9 and cap <= 1e-9:
            t = "Tier 0"
            reason = "Sem ocupação nem capacidade instalada no alvo (excluída RECORD)"
        elif (
            zcr <= 1e-9 and g3r < crit.tier1_max_g3_rate and vol >= crit.tier1_min_beds and hu > 0.0
        ):
            t = "Tier 1"
            reason = "Elegível Tier 1 (zero_cap=0, G3<5%, >=30 leitos/dia, HU ativo)"
        elif zcr <= 1e-9 and vol >= crit.tier2_min_beds:
            t = "Tier 2"
            reason = "Elegível Tier 2 (zero_cap=0, >=10 leitos/dia)"
        else:
            t = "Tier 3"
            if zcr > 1e-9:
                reason = f"Cadastro frágil (zero_cap={zcr * 100:.1f}%)"
            else:
                reason = f"Baixo volume ({vol:.1f} leitos/dia < {crit.tier2_min_beds:.0f})"
        tiers.append(t)
        labels.append(TIER_LABELS[t])
        reasons.append(reason)

    return stats.with_columns(
        [
            pl.lit(train_end_year, dtype=pl.Int32).alias("train_end_year"),
            pl.lit(target).alias("target"),
            pl.Series("tier", tiers),
            pl.Series("tier_label", labels),
            pl.Series("attrition_reason", reasons),
        ]
    )


def build_attrition_table(tier_df: pl.DataFrame) -> pl.DataFrame:
    """Gera tabela de atrito amostral RECORD listando regiões Tier 0 e Tier 3."""
    return (
        tier_df.filter(pl.col("tier").is_in(["Tier 0", "Tier 3"]))
        .select(
            [
                "train_end_year",
                "target",
                "entity",
                "tier",
                "volume_beds",
                "cnes_cap_mean",
                "zero_cap_rate",
                "g3_viol_rate",
                "attrition_reason",
            ]
        )
        .sort(["target", "tier", "entity"])
    )


def evaluate_predictions_by_tier(
    predictions_df: pl.DataFrame,
    tier_assignments_by_fold: pl.DataFrame,
    *,
    target: str,
    models: Sequence[str] = ("gbdt_agaci", "persistencia"),
    eval_max_week_2025: int = PROVISIONAL_2025_MAX_WEEK,
    holdout_year: int | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Avalia previsões por região e agrega por Tier ex-ante (sem vazamento)."""
    h_yr = SplitPolicy().holdout_year if holdout_year is None else int(holdout_year)
    _assert_no_holdout(predictions_df, holdout_year=h_yr, context="evaluate_predictions_by_tier")

    sub = predictions_df.filter(
        (pl.col("target") == target)
        & pl.col("model").is_in(list(models))
        & ((pl.col("eval_year") < 2025) | (pl.col("target_week") <= eval_max_week_2025))
    )
    pers = (
        predictions_df.filter((pl.col("target") == target) & (pl.col("model") == "persistencia"))
        .select(
            [
                "entity",
                "eval_year",
                "target_week",
                pl.col("pred_p50").cast(pl.Float64).alias("y_origin"),
            ]
        )
        .unique(subset=["entity", "eval_year", "target_week"])
    )

    tiers_join = tier_assignments_by_fold.filter(pl.col("target") == target).with_columns(
        (pl.col("train_end_year") + 2).cast(pl.Int64).alias("eval_year")
    )
    joined = sub.join(pers, on=["entity", "eval_year", "target_week"], how="inner").join(
        tiers_join.select(
            [
                "entity",
                "eval_year",
                "tier",
                "tier_label",
                "zero_cap_rate",
                "saturation_rate",
                "g3_viol_rate",
                "volume_beds",
                "demand_cv",
                "external_inflow_share",
            ]
        ),
        on=["entity", "eval_year"],
        how="inner",
    )

    region_rows: list[dict[str, Any]] = []
    for key, grp in joined.group_by(["model", "eval_year", "entity", "tier"]):
        model_name, eval_yr, ent, tier_name = key
        grp_s = grp.sort("target_week")
        y = grp_s["observed"].cast(pl.Float64).to_numpy()
        y0 = grp_s["y_origin"].cast(pl.Float64).to_numpy()
        yhat = grp_s["pred_p50"].cast(pl.Float64).to_numpy()
        p10 = grp_s["pred_p10"].cast(pl.Float64).to_numpy()
        p90 = grp_s["pred_p90"].cast(pl.Float64).to_numpy()

        mae_m = float(np.mean(np.abs(y - yhat)))
        mae_p = float(np.mean(np.abs(y - y0)))
        mase = mae_m / mae_p if mae_p > 1e-6 else float("nan")

        d_real = y - y0
        d_pred = yhat - y0
        sse_r = float(np.sum(d_real**2))
        dr2 = 1.0 - float(np.sum((d_real - d_pred) ** 2)) / sse_r if sse_r > 1e-6 else float("nan")
        sign_hit = (
            float(np.mean(np.sign(d_real) == np.sign(d_pred))) if d_real.size > 0 else float("nan")
        )
        cov = float(np.mean((y >= p10) & (y <= p90)))
        peak_err = (
            float(abs(int(np.argmax(yhat)) - int(np.argmax(y)))) if y.size >= 4 else float("nan")
        )
        xlag = (
            float(
                compute_xcorr_lag(
                    grp_s,
                    yhat,
                    entity_col="entity",
                    week_col="target_week",
                    target_col="observed",
                )
            )
            if y.size >= 8
            else float("nan")
        )
        q85 = float(np.quantile(y, 0.85))
        ev_mask = y >= q85
        ev_mae = float(np.mean(np.abs(y[ev_mask] - yhat[ev_mask]))) if np.any(ev_mask) else mae_m

        first = grp_s.row(0, named=True)
        region_rows.append(
            {
                "target": target,
                "model": str(model_name),
                "eval_year": int(eval_yr),
                "entity": str(ent),
                "tier": str(tier_name),
                "n_weeks": int(grp_s.height),
                "mae_model": mae_m,
                "mae_pers": mae_p,
                "mase": mase,
                "delta_r2": dr2,
                "sign_hit": sign_hit,
                "coverage_p10_p90": cov,
                "peak_abs_weeks": peak_err,
                "xcorr_lag": xlag,
                "event_mae": ev_mae,
                "zero_cap_rate": float(first["zero_cap_rate"]),
                "saturation_rate": float(first["saturation_rate"]),
                "g3_viol_rate": float(first["g3_viol_rate"]),
                "volume_beds": float(first["volume_beds"]),
                "demand_cv": float(first["demand_cv"]),
                "external_inflow_share": float(first["external_inflow_share"]),
            }
        )

    per_region_df = pl.DataFrame(region_rows)

    tier_rows: list[dict[str, Any]] = []
    for (model_name, tier_name), grp in per_region_df.group_by(["model", "tier"]):
        valid_mase = grp.filter(pl.col("mase").is_finite())
        tot_mae_m = float(grp["mae_model"].sum())
        tot_mae_p = float(grp["mae_pers"].sum())
        mase_pooled = tot_mae_m / tot_mae_p if tot_mae_p > 1e-6 else float("nan")
        tier_rows.append(
            {
                "target": target,
                "model": str(model_name),
                "tier": str(tier_name),
                "tier_label": TIER_LABELS.get(str(tier_name), str(tier_name)),
                "n_region_folds": int(grp.height),
                "n_unique_regions": int(grp["entity"].n_unique()),
                "mase_macro": _nanmedian(valid_mase["mase"]),
                "mase_pooled": mase_pooled,
                "delta_r2_median": _nanmedian(valid_mase["delta_r2"]),
                "sign_hit_median": _nanmedian(valid_mase["sign_hit"]),
                "coverage_median": _nanmedian(grp["coverage_p10_p90"]),
                "peak_abs_median": _nanmedian(valid_mase["peak_abs_weeks"]),
                "xcorr_lag_median": _nanmedian(valid_mase["xcorr_lag"]),
                "event_mae_median": _nanmedian(valid_mase["event_mae"]),
            }
        )
    tier_summary_df = pl.DataFrame(tier_rows).sort(["target", "model", "tier"])
    return per_region_df, tier_summary_df


def analyze_regional_error_drivers(
    per_region_df: pl.DataFrame,
    *,
    model: str = "gbdt_agaci",
    features: Sequence[str] = DEFAULT_ERROR_DRIVER_COLS,
) -> pl.DataFrame:
    """Quantifica correlação de Spearman e inclinação robusta Huber dos determinantes de erro."""
    sub = per_region_df.filter(
        (pl.col("model") == model)
        & (pl.col("tier") != "Tier 0")
        & pl.col("mase").is_finite()
        & pl.col("delta_r2").is_finite()
    )
    agg = sub.group_by("entity").agg(
        [
            pl.col("mase").median().alias("mase"),
            pl.col("delta_r2").median().alias("delta_r2"),
            *[pl.col(f).mean().alias(f) for f in features if f in sub.columns],
        ]
    )
    rows: list[dict[str, Any]] = []
    for feat in features:
        if feat not in agg.columns:
            continue
        x = agg[feat].cast(pl.Float64).to_numpy()
        y_mase = agg["mase"].cast(pl.Float64).to_numpy()
        y_dr2 = agg["delta_r2"].cast(pl.Float64).to_numpy()
        valid = np.isfinite(x) & np.isfinite(y_mase) & np.isfinite(y_dr2)
        xv, ym, yd = x[valid], y_mase[valid], y_dr2[valid]
        if xv.size < 5 or np.std(xv) < 1e-12:
            rows.append(
                {
                    "feature": feat,
                    "n_regions": int(xv.size),
                    "spearman_mase": float("nan"),
                    "p_mase": float("nan"),
                    "spearman_dr2": float("nan"),
                    "p_dr2": float("nan"),
                    "huber_std_slope_mase": float("nan"),
                    "huber_std_slope_dr2": float("nan"),
                }
            )
            continue
        rm, pm = spearmanr(xv, ym)
        rd, pd = spearmanr(xv, yd)
        xz = ((xv - np.mean(xv)) / np.std(xv)).reshape(-1, 1)
        slope_m = float(HuberRegressor(max_iter=300).fit(xz, ym).coef_[0])
        slope_d = float(HuberRegressor(max_iter=300).fit(xz, yd).coef_[0])
        rows.append(
            {
                "feature": feat,
                "n_regions": int(xv.size),
                "spearman_mase": float(rm),
                "p_mase": float(pm),
                "spearman_dr2": float(rd),
                "p_dr2": float(pd),
                "huber_std_slope_mase": slope_m,
                "huber_std_slope_dr2": slope_d,
            }
        )
    return pl.DataFrame(rows)


def evaluate_pooling_ablation_decision(
    global_folds: pl.DataFrame,
    restricted_folds: pl.DataFrame,
    *,
    min_mase_gain_pct: float = 2.0,
    min_dr2_gain: float = 0.02,
    min_coverage: float = 0.80,
) -> dict[str, Any]:
    """Aplica o critério pré-registrado da F53 para Treino Global vs. Treino Restrito."""
    g_mase = _nanmedian(global_folds["mase_pooled"])
    r_mase = _nanmedian(restricted_folds["mase_pooled"])
    mase_delta_pct = (r_mase - g_mase) / max(g_mase, 1e-9) * 100.0
    g_dr2 = _nanmedian(global_folds["delta_r2"])
    r_dr2 = _nanmedian(restricted_folds["delta_r2"])
    dr2_gain = r_dr2 - g_dr2
    r_cov = _nanmedian(restricted_folds["coverage_p10_p90"])
    r_viol = int(restricted_folds["monotonic_violations"].sum())

    accepted = (
        (mase_delta_pct <= -min_mase_gain_pct)
        and (dr2_gain >= min_dr2_gain)
        and (r_cov >= min_coverage)
        and (r_viol == 0)
    )
    return {
        "global_mase_pooled": g_mase,
        "restricted_mase_pooled": r_mase,
        "mase_delta_pct": mase_delta_pct,
        "global_delta_r2": g_dr2,
        "restricted_delta_r2": r_dr2,
        "delta_r2_gain": dr2_gain,
        "restricted_coverage": r_cov,
        "restricted_monotonic_violations": r_viol,
        "decision": "ACCEPT_RESTRICTED_TRAINING" if accepted else "KEEP_GLOBAL_POOLING",
    }
