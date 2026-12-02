"""Executor completo da Bateria Experimental F56 (Onda 4: Hipóteses H9 a H13).

Avalia de forma estritamente causal e pré-registrada (`SPEC-f56`):
- H9 (`gbdt_drift_agaci`): correção online causal de deriva em P50 (W in {4,8}, lag>=2);
- H10 (`attach_queue_and_headroom_features`): ablação em 4 braços (Base, +Little,
  +Headroom, +Ambos) + auditoria do estrato Overflow (> 105% CNES_SUS);
- H11 (`gbdt_util_mondrian`): calibração conformal Mondrian universal por regime de
  utilização SUS na origem (low < 0.70, nominal 0.70..1.05, overflow > 1.05);
- H12 (`CatchmentGraphConsolidator`): consolidação funcional automática via grafo W_ref
  (ex-ante <= 2017) com conservação exata de massa (max_abs_diff == 0.0);
- H13 (`convex_gbdt_ridge_agaci`): blend convexo monotônico w*GBDT + (1-w)*RidgeMonotone.
- Etapa integradora condicional (`wave4_combined`) somente se >= 2 entre {H9,H10,H11,H13}
  vencerem seus gates pré-registrados.

Fronteira obrigatória: Not for patient care or live clinical use.
Holdout 2026 LACRADO (zero_2026_verified = true). 2025 truncado em semana_epi <= 44.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from previsao_leitos.audit.catchment_consolidation import (
    CatchmentConsolidationCriteria,
    CatchmentGraphConsolidator,
)
from previsao_leitos.audit.macroregion_hygiene import resolve_macroregion
from previsao_leitos.audit.model_benchmark import (
    _count_shock_response_violations,
    delta_skill,
)
from previsao_leitos.audit.tier_analysis import suppress_small_cell_lgpd
from previsao_leitos.demand.modeling import make_modeling_splits
from previsao_leitos.demand.registry import get_candidate
from previsao_leitos.demand.wave4_models import (
    UTIL_REGIME_LABELS,
    attach_queue_and_headroom_features,
    classify_origin_utilization_regime,
)
from previsao_leitos.domain import PROVISIONAL_2025_MAX_WEEK, DataContractError

ROOT = Path(__file__).resolve().parents[1]
PANEL_PATH = ROOT / "data/processed/rs_modeling_panel_v3_2025.parquet"
WREF_PATH = ROOT / "data/raw/sih_w_ref_externa_treino_v2_d5e3524766fd211c.parquet"
IBGE_PATH = ROOT / "data/raw/ibge_municipios_rs_v1_2581b52a735b6d4e.parquet"
OUT_DIR = ROOT / "reports/runs/f56_wave4"

MAIN_YEARS: tuple[int, ...] = (2019, 2020, 2021, 2022, 2023, 2024)
ALL_YEARS: tuple[int, ...] = (*MAIN_YEARS, 2025)
TARGETS: tuple[str, ...] = ("uti_adulto", "uti_total", "clinico", "respiratorio")
SEED = 42


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _winkler_score(
    y: np.ndarray, p10: np.ndarray, p90: np.ndarray, alpha: float = 0.20
) -> float:
    width = p90 - p10
    pen_low = (2.0 / alpha) * np.maximum(0.0, p10 - y)
    pen_high = (2.0 / alpha) * np.maximum(0.0, y - p90)
    return float(np.mean(width + pen_low + pen_high))


def _eval_metrics(eval_df: pl.DataFrame, preds: pl.DataFrame) -> dict[str, float]:
    y = eval_df["target_y"].to_numpy().astype(np.float64)
    y0 = eval_df["y_origin"].to_numpy().astype(np.float64)
    p10 = preds["pred_p10"].to_numpy().astype(np.float64)
    p50 = preds["pred_p50"].to_numpy().astype(np.float64)
    p90 = preds["pred_p90"].to_numpy().astype(np.float64)
    mae_mod = float(np.mean(np.abs(y - p50)))
    mae_pers = float(np.mean(np.abs(y - y0)))
    mase_pool = mae_mod / max(mae_pers, 1e-9)
    dr2 = float(delta_skill(y0, y, p50)[0])
    cov80 = float(np.mean((y >= p10) & (y <= p90)))
    width80 = float(np.mean(p90 - p10))
    winkler80 = _winkler_score(y, p10, p90, alpha=0.20)
    return {
        "n_rows": float(len(y)),
        "mae": mae_mod,
        "mae_pers": mae_pers,
        "mase_pool": mase_pool,
        "delta_r2": dr2,
        "cov80": cov80,
        "width80": width80,
        "winkler80": winkler80,
    }


def _fit_and_predict_candidate(
    panel: pl.DataFrame,
    *,
    candidate_name: str,
    target: str,
    eval_year: int,
    extra_feature_cols: tuple[str, ...] = (),
    seed: int = SEED,
) -> tuple[pl.DataFrame, pl.DataFrame, int, Any]:
    eval_max_week = PROVISIONAL_2025_MAX_WEEK if eval_year == 2025 else None
    splits = make_modeling_splits(
        panel,
        target=target,
        eval_year=eval_year,
        horizon_weeks=2,
        eval_max_week=eval_max_week,
        extra_feature_cols=extra_feature_cols,
    )
    spec = get_candidate(candidate_name)
    model: Any = spec.factory(seed=seed)
    model.fit(splits.train_df, splits.feature_cols)
    model.fit_calibration(cal_df=splits.cal_df)
    preds = model.predict_quantiles_online(splits.eval_df)
    violations = int(_count_shock_response_violations(model, splits.eval_df))
    return splits.eval_df, preds, violations, model


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    panel = pl.read_parquet(PANEL_PATH)
    max_yr = int(panel["ano_epi"].max())  # type: ignore[arg-type]
    if max_yr >= 2026:
        raise DataContractError(f"Holdout 2026 detectado no painel (max_yr={max_yr}).")
    zero_2026_verified = bool(panel.filter(pl.col("ano_epi") >= 2026).height == 0)

    print(
        f"[F56] Painel carregado: {panel.height} linhas, "
        f"max_ano={max_yr}, zero_2026={zero_2026_verified}"
    )

    # Cache do campeão base `gbdt_agaci` por (target, year)
    base_cache: dict[tuple[str, int], tuple[pl.DataFrame, pl.DataFrame, dict[str, float], int]] = {}
    for target in TARGETS:
        for yr in ALL_YEARS:
            edf, preds, viol, _ = _fit_and_predict_candidate(
                panel, candidate_name="gbdt_agaci", target=target, eval_year=yr
            )
            base_cache[(target, yr)] = (edf, preds, _eval_metrics(edf, preds), viol)
    print("[F56] Baseline campeão gbdt_agaci concluído (4 alvos x 7 folds).")

    # =========================================================================
    # H9 — Correção Online Causal de Deriva em P50
    # =========================================================================
    h9_rows: list[dict[str, Any]] = []
    h9_eval_cache: dict[tuple[str, int], tuple[pl.DataFrame, pl.DataFrame]] = {}
    for target in TARGETS:
        for yr in ALL_YEARS:
            _, _, m_base, v_base = base_cache[(target, yr)]
            edf, preds, viol, model = _fit_and_predict_candidate(
                panel, candidate_name="gbdt_drift_agaci", target=target, eval_year=yr
            )
            m_h9 = _eval_metrics(edf, preds)
            w_sel, theta_sel = model.drift_params
            h9_eval_cache[(target, yr)] = (edf, preds)
            h9_rows.append(
                {
                    "target": target,
                    "eval_year": yr,
                    "is_provisional_2025": yr == 2025,
                    "best_window": int(w_sel),
                    "best_theta": float(theta_sel),
                    "mase_pool_base": m_base["mase_pool"],
                    "mase_pool_h9": m_h9["mase_pool"],
                    "mase_delta_pct": 100.0 * (m_h9["mase_pool"] / m_base["mase_pool"] - 1.0),
                    "delta_r2_base": m_base["delta_r2"],
                    "delta_r2_h9": m_h9["delta_r2"],
                    "delta_r2_gain": m_h9["delta_r2"] - m_base["delta_r2"],
                    "cov80_base": m_base["cov80"],
                    "cov80_h9": m_h9["cov80"],
                    "winkler80_base": m_base["winkler80"],
                    "winkler80_h9": m_h9["winkler80"],
                    "hydro_violations_base": v_base,
                    "hydro_violations_h9": viol,
                }
            )
    h9_df = pl.DataFrame(h9_rows)
    h9_df.write_csv(OUT_DIR / "h9_drift_folds.csv")
    print("[F56] H9 (gbdt_drift_agaci) concluído.")

    # =========================================================================
    # H10 — Fila de Little + Folga CNES_EXIST (Ablação 4 Braços)
    # =========================================================================
    h10_rows: list[dict[str, Any]] = []
    arms: tuple[tuple[str, bool, bool], ...] = (
        ("Base", False, False),
        ("+Little", True, False),
        ("+Headroom", False, True),
        ("+Ambos", True, True),
    )
    for target in TARGETS:
        for yr in ALL_YEARS:
            train_end = yr - 2
            for arm_name, inc_little, inc_headroom in arms:
                if arm_name == "Base":
                    edf, preds, m_arm, viol = base_cache[(target, yr)]
                else:
                    panel_q, extra_cols = attach_queue_and_headroom_features(
                        panel,
                        target=target,
                        train_end_year=train_end,
                        include_little=inc_little,
                        include_headroom=inc_headroom,
                    )
                    edf, preds, viol, _ = _fit_and_predict_candidate(
                        panel_q,
                        candidate_name="gbdt_agaci",
                        target=target,
                        eval_year=yr,
                        extra_feature_cols=extra_cols,
                    )
                    m_arm = _eval_metrics(edf, preds)

                _, _, m_base, _ = base_cache[(target, yr)]
                # Recorte condicional Overflow (> 1.05) vs Non-Overflow (< 0.90)
                y0 = edf["y_origin"].to_numpy().astype(np.float64)
                cap = np.maximum(1.0, edf["capacidade_sem"].to_numpy().astype(np.float64))
                util = y0 / cap
                ov_mask = util > 1.05
                lo_mask = util < 0.90

                m_ov = (
                    _eval_metrics(edf.filter(pl.Series(ov_mask)), preds.filter(pl.Series(ov_mask)))
                    if int(np.sum(ov_mask)) >= 5
                    else {"mase_pool": float("nan"), "cov80": float("nan")}
                )
                m_lo = (
                    _eval_metrics(edf.filter(pl.Series(lo_mask)), preds.filter(pl.Series(lo_mask)))
                    if int(np.sum(lo_mask)) >= 5
                    else {"mase_pool": float("nan"), "cov80": float("nan")}
                )
                h10_rows.append(
                    {
                        "target": target,
                        "eval_year": yr,
                        "is_provisional_2025": yr == 2025,
                        "arm": arm_name,
                        "mase_pool": m_arm["mase_pool"],
                        "mase_delta_pct": 100.0 * (m_arm["mase_pool"] / m_base["mase_pool"] - 1.0),
                        "delta_r2": m_arm["delta_r2"],
                        "delta_r2_gain": m_arm["delta_r2"] - m_base["delta_r2"],
                        "cov80": m_arm["cov80"],
                        "winkler80": m_arm["winkler80"],
                        "mase_overflow": m_ov["mase_pool"],
                        "cov80_overflow": m_ov["cov80"],
                        "mase_sub90": m_lo["mase_pool"],
                        "n_overflow": int(np.sum(ov_mask)),
                        "hydro_violations": viol,
                    }
                )
    h10_df = pl.DataFrame(h10_rows)
    h10_df.write_csv(OUT_DIR / "h10_queue_headroom_ablation.csv")
    print("[F56] H10 (Queue + Headroom ablação 4 braços) concluído.")

    # =========================================================================
    # H11 — Calibração Conformal Mondrian por Regime de Utilização
    # =========================================================================
    h11_rows: list[dict[str, Any]] = []
    for target in TARGETS:
        for yr in ALL_YEARS:
            edf_b, preds_b, m_b, _ = base_cache[(target, yr)]
            edf_m, preds_m, viol_m, model_m = _fit_and_predict_candidate(
                panel, candidate_name="gbdt_util_mondrian", target=target, eval_year=yr
            )
            m_m = _eval_metrics(edf_m, preds_m)
            regimes = np.array(classify_origin_utilization_regime(edf_m))
            scales = model_m.regime_scales

            # Linha agregada estadual ("all")
            h11_rows.append(
                {
                    "target": target,
                    "eval_year": yr,
                    "is_provisional_2025": yr == 2025,
                    "regime": "all",
                    "n_rows": int(edf_m.height),
                    "scale_factor": float("nan"),
                    "cov80_base": m_b["cov80"],
                    "cov80_h11": m_m["cov80"],
                    "width80_base": m_b["width80"],
                    "width80_h11": m_m["width80"],
                    "width_delta_pct": 100.0 * (m_m["width80"] / max(m_b["width80"], 1e-9) - 1.0),
                    "winkler80_base": m_b["winkler80"],
                    "winkler80_h11": m_m["winkler80"],
                    "mase_pool_base": m_b["mase_pool"],
                    "mase_pool_h11": m_m["mase_pool"],
                    "hydro_violations_h11": viol_m,
                }
            )
            for reg in UTIL_REGIME_LABELS:
                mask = regimes == reg
                n_r = int(np.sum(mask))
                if n_r < 5:
                    continue
                mb_r = _eval_metrics(edf_b.filter(pl.Series(mask)), preds_b.filter(pl.Series(mask)))
                mm_r = _eval_metrics(edf_m.filter(pl.Series(mask)), preds_m.filter(pl.Series(mask)))
                h11_rows.append(
                    {
                        "target": target,
                        "eval_year": yr,
                        "is_provisional_2025": yr == 2025,
                        "regime": reg,
                        "n_rows": n_r,
                        "scale_factor": float(scales[reg]),
                        "cov80_base": mb_r["cov80"],
                        "cov80_h11": mm_r["cov80"],
                        "width80_base": mb_r["width80"],
                        "width80_h11": mm_r["width80"],
                        "width_delta_pct": 100.0
                        * (mm_r["width80"] / max(mb_r["width80"], 1e-9) - 1.0),
                        "winkler80_base": mb_r["winkler80"],
                        "winkler80_h11": mm_r["winkler80"],
                        "mase_pool_base": mb_r["mase_pool"],
                        "mase_pool_h11": mm_r["mase_pool"],
                        "hydro_violations_h11": viol_m,
                    }
                )
    h11_df = pl.DataFrame(h11_rows)
    h11_df.write_csv(OUT_DIR / "h11_util_mondrian_coverage.csv")
    print("[F56] H11 (gbdt_util_mondrian) concluído.")

    # =========================================================================
    # H12 — Consolidação Funcional Automática via Grafo W_ref (ex-ante <= 2017)
    # =========================================================================
    w_ref_df = pl.read_parquet(WREF_PATH)
    ibge_df = pl.read_parquet(IBGE_PATH)
    consolidator = CatchmentGraphConsolidator(
        CatchmentConsolidationCriteria(
            max_zero_cap_rate=0.05,
            min_volume_beds=5.0,
            min_referral_dominance=0.55,
        )
    )
    consolidator.fit(
        panel, w_ref_df=w_ref_df, ibge_df=ibge_df, train_end_year=2017, target="uti_adulto"
    )
    panel_cons, max_abs_diff = consolidator.transform(panel)
    if max_abs_diff > 1e-6:
        raise DataContractError(f"Conservação de massa violada em H12: {max_abs_diff}")
    consolidator.mapping_table.write_csv(OUT_DIR / "h12_wref_mapping.csv")

    h12_rows: list[dict[str, Any]] = []
    for target in ("uti_adulto", "uti_total"):
        for yr in ALL_YEARS:
            _, _, m_raw, v_raw = base_cache[(target, yr)]
            edf_c, preds_c, viol_c, _ = _fit_and_predict_candidate(
                panel_cons, candidate_name="gbdt_agaci", target=target, eval_year=yr
            )
            m_cons = _eval_metrics(edf_c, preds_c)
            h12_rows.append(
                {
                    "target": target,
                    "eval_year": yr,
                    "is_provisional_2025": yr == 2025,
                    "scope": "RS_ESTADUAL",
                    "n_regions_raw": int(panel["nome_regiao_saude"].n_unique()),
                    "n_regions_cons": int(panel_cons["nome_regiao_saude"].n_unique()),
                    "max_abs_mass_diff": float(max_abs_diff),
                    "mase_pool_raw": m_raw["mase_pool"],
                    "mase_pool_cons": m_cons["mase_pool"],
                    "mase_delta_pct": 100.0 * (m_cons["mase_pool"] / m_raw["mase_pool"] - 1.0),
                    "delta_r2_raw": m_raw["delta_r2"],
                    "delta_r2_cons": m_cons["delta_r2"],
                    "cov80_raw": m_raw["cov80"],
                    "cov80_cons": m_cons["cov80"],
                    "hydro_violations_raw": v_raw,
                    "hydro_violations_cons": viol_c,
                }
            )
            # Comparação por Macrorregião (mesma massa total por macro)
            edf_r, preds_r, _, _ = base_cache[(target, yr)]
            macros_r = [resolve_macroregion(r) for r in edf_r["nome_regiao_saude"].to_list()]
            macros_c = [resolve_macroregion(r) for r in edf_c["nome_regiao_saude"].to_list()]
            for mac in sorted(set(macros_r)):
                mr_mask = np.array([m == mac for m in macros_r])
                mc_mask = np.array([m == mac for m in macros_c])
                if int(np.sum(mr_mask)) < 5 or int(np.sum(mc_mask)) < 5:
                    continue
                mm_r = _eval_metrics(
                    edf_r.filter(pl.Series(mr_mask)), preds_r.filter(pl.Series(mr_mask))
                )
                mm_c = _eval_metrics(
                    edf_c.filter(pl.Series(mc_mask)), preds_c.filter(pl.Series(mc_mask))
                )
                h12_rows.append(
                    {
                        "target": target,
                        "eval_year": yr,
                        "is_provisional_2025": yr == 2025,
                        "scope": mac,
                        "n_regions_raw": int(
                            edf_r.filter(pl.Series(mr_mask))["nome_regiao_saude"].n_unique()
                        ),
                        "n_regions_cons": int(
                            edf_c.filter(pl.Series(mc_mask))["nome_regiao_saude"].n_unique()
                        ),
                        "max_abs_mass_diff": float(max_abs_diff),
                        "mase_pool_raw": mm_r["mase_pool"],
                        "mase_pool_cons": mm_c["mase_pool"],
                        "mase_delta_pct": 100.0 * (mm_c["mase_pool"] / mm_r["mase_pool"] - 1.0),
                        "delta_r2_raw": mm_r["delta_r2"],
                        "delta_r2_cons": mm_c["delta_r2"],
                        "cov80_raw": mm_r["cov80"],
                        "cov80_cons": mm_c["cov80"],
                        "hydro_violations_raw": v_raw,
                        "hydro_violations_cons": viol_c,
                    }
                )
    h12_df = pl.DataFrame(h12_rows)
    h12_df.write_csv(OUT_DIR / "h12_wref_catchment_consolidation.csv")
    print(
        f"[F56] H12 (W_ref consolidation: 30 -> {panel_cons['nome_regiao_saude'].n_unique()} reg., "
        f"mass_diff={max_abs_diff:.1e}) concluído."
    )

    # =========================================================================
    # H13 — Blend Convexo Cross-Família Monotônico (GBDT + RidgeMonotone)
    # =========================================================================
    h13_rows: list[dict[str, Any]] = []
    h13_eval_cache: dict[tuple[str, int], tuple[pl.DataFrame, pl.DataFrame]] = {}
    for target in TARGETS:
        for yr in ALL_YEARS:
            _, _, m_base, v_base = base_cache[(target, yr)]
            edf, preds, viol, model = _fit_and_predict_candidate(
                panel, candidate_name="convex_gbdt_ridge_agaci", target=target, eval_year=yr
            )
            m_h13 = _eval_metrics(edf, preds)
            h13_eval_cache[(target, yr)] = (edf, preds)
            h13_rows.append(
                {
                    "target": target,
                    "eval_year": yr,
                    "is_provisional_2025": yr == 2025,
                    "weight_gbdt": float(model.weight_gbdt),
                    "weight_ridge": float(1.0 - model.weight_gbdt),
                    "mase_pool_base": m_base["mase_pool"],
                    "mase_pool_h13": m_h13["mase_pool"],
                    "mase_delta_pct": 100.0 * (m_h13["mase_pool"] / m_base["mase_pool"] - 1.0),
                    "delta_r2_base": m_base["delta_r2"],
                    "delta_r2_h13": m_h13["delta_r2"],
                    "delta_r2_gain": m_h13["delta_r2"] - m_base["delta_r2"],
                    "cov80_base": m_base["cov80"],
                    "cov80_h13": m_h13["cov80"],
                    "winkler80_base": m_base["winkler80"],
                    "winkler80_h13": m_h13["winkler80"],
                    "hydro_violations_base": v_base,
                    "hydro_violations_h13": viol,
                }
            )
    h13_df = pl.DataFrame(h13_rows)
    h13_df.write_csv(OUT_DIR / "h13_convex_blend_folds.csv")
    print("[F56] H13 (convex_gbdt_ridge_agaci) concluído.")

    # =========================================================================
    # Avaliação Formal dos Gates Pré-Registrados (SPEC-f56)
    # =========================================================================
    decisions: dict[str, Any] = {}

    # Gate H9: MASE_pool mediano <= -2.0% e ΔR² >= +0.02 em clinico ou uti_adulto,
    # cov >= 0.80, 0 viol, e sem degradar 2025 <= 44 > +0.5%
    h9_pass_targets: list[str] = []
    h9_summary: dict[str, Any] = {}
    for tgt in TARGETS:
        sub = h9_df.filter((pl.col("target") == tgt) & (~pl.col("is_provisional_2025")))
        sub25 = h9_df.filter((pl.col("target") == tgt) & (pl.col("is_provisional_2025")))
        med_delta = float(sub["mase_delta_pct"].median())  # type: ignore[arg-type]
        med_dr2_gain = float(sub["delta_r2_gain"].median())  # type: ignore[arg-type]
        med_cov = float(sub["cov80_h9"].median())  # type: ignore[arg-type]
        tot_viol = int(sub["hydro_violations_h9"].sum())
        d25 = float(sub25["mase_delta_pct"].item())
        wins = int(sub.filter(pl.col("mase_delta_pct") < 0.0).height)
        passed_tgt = (
            med_delta <= -2.0
            and med_dr2_gain >= 0.02
            and med_cov >= 0.80
            and tot_viol == 0
            and d25 <= 0.5
        )
        if passed_tgt and tgt in ("clinico", "uti_adulto"):
            h9_pass_targets.append(tgt)
        h9_summary[tgt] = {
            "median_mase_delta_pct": round(med_delta, 3),
            "median_delta_r2_gain": round(med_dr2_gain, 4),
            "median_cov80": round(med_cov, 4),
            "fold_wins_6": wins,
            "provisional_2025_mase_delta_pct": round(d25, 3),
            "hydro_violations": tot_viol,
            "passed_target_gate": passed_tgt,
        }
    decisions["H9"] = {
        "verdict": "ACCEPTED" if h9_pass_targets else "REJECTED",
        "passing_primary_targets": h9_pass_targets,
        "by_target": h9_summary,
    }

    # Gate H10: MASE <= -2.0% e ΔR² >= +0.02 global em uti_adulto/uti_total,
    # OU <= -3.0% no estrato Overflow sem piorar sub90 (> +0.5%), cov >= 0.80, 0 viol
    h10_pass_arms: list[str] = []
    h10_summary: dict[str, Any] = {}
    for tgt in ("uti_adulto", "uti_total", "clinico", "respiratorio"):
        h10_summary[tgt] = {}
        base_ov = h10_df.filter(
            (pl.col("target") == tgt) & (pl.col("arm") == "Base") & (~pl.col("is_provisional_2025"))
        )
        base_ov_med = float(base_ov["mase_overflow"].median())  # type: ignore[arg-type]
        base_lo_med = float(base_ov["mase_sub90"].median())  # type: ignore[arg-type]
        for arm_name in ("+Little", "+Headroom", "+Ambos"):
            sub = h10_df.filter(
                (pl.col("target") == tgt)
                & (pl.col("arm") == arm_name)
                & (~pl.col("is_provisional_2025"))
            )
            med_delta = float(sub["mase_delta_pct"].median())  # type: ignore[arg-type]
            med_dr2_gain = float(sub["delta_r2_gain"].median())  # type: ignore[arg-type]
            med_cov = float(sub["cov80"].median())  # type: ignore[arg-type]
            tot_viol = int(sub["hydro_violations"].sum())
            ov_med = float(sub["mase_overflow"].median())  # type: ignore[arg-type]
            lo_med = float(sub["mase_sub90"].median())  # type: ignore[arg-type]
            ov_delta = (
                100.0 * (ov_med / base_ov_med - 1.0)
                if np.isfinite(base_ov_med)
                else float("nan")
            )
            lo_delta = (
                100.0 * (lo_med / base_lo_med - 1.0)
                if np.isfinite(base_lo_med)
                else float("nan")
            )
            passed_global = bool(med_delta <= -2.0 and med_dr2_gain >= 0.02)
            passed_ov = bool(
                np.isfinite(ov_delta)
                and ov_delta <= -3.0
                and (not np.isfinite(lo_delta) or lo_delta <= 0.5)
            )
            passed = bool((passed_global or passed_ov) and med_cov >= 0.80 and tot_viol == 0)
            if passed and tgt in ("uti_adulto", "uti_total"):
                h10_pass_arms.append(f"{tgt}:{arm_name}")
            h10_summary[tgt][arm_name] = {
                "median_mase_delta_pct": round(med_delta, 3),
                "median_delta_r2_gain": round(med_dr2_gain, 4),
                "median_cov80": round(med_cov, 4),
                "overflow_mase_delta_pct": round(ov_delta, 3) if np.isfinite(ov_delta) else None,
                "sub90_mase_delta_pct": round(lo_delta, 3) if np.isfinite(lo_delta) else None,
                "hydro_violations": tot_viol,
                "passed_gate": passed,
            }
    decisions["H10"] = {
        "verdict": "ACCEPTED" if h10_pass_arms else "REJECTED",
        "passing_arms": h10_pass_arms,
        "by_target": h10_summary,
    }

    # Gate H11: cov >= 79.5% nos 3 estratos e >= 80.0% agregado em uti_adulto,
    # width_delta <= +15%, Winkler <= base, 0 viol
    h11_summary: dict[str, Any] = {}
    h11_uti_pass = False
    for tgt in TARGETS:
        sub_all = h11_df.filter(
            (pl.col("target") == tgt)
            & (pl.col("regime") == "all")
            & (~pl.col("is_provisional_2025"))
        )
        cov_all = float(sub_all["cov80_h11"].median())  # type: ignore[arg-type]
        w_delta = float(sub_all["width_delta_pct"].median())  # type: ignore[arg-type]
        wink_b = float(sub_all["winkler80_base"].median())  # type: ignore[arg-type]
        wink_h = float(sub_all["winkler80_h11"].median())  # type: ignore[arg-type]
        viol_t = int(sub_all["hydro_violations_h11"].sum())
        reg_covs: dict[str, float] = {}
        for reg in UTIL_REGIME_LABELS:
            sr = h11_df.filter(
                (pl.col("target") == tgt)
                & (pl.col("regime") == reg)
                & (~pl.col("is_provisional_2025"))
            )
            if sr.height > 0:
                reg_covs[reg] = round(float(sr["cov80_h11"].median()), 4)  # type: ignore[arg-type]
        all_regs_ok = len(reg_covs) == 3 and all(v >= 0.795 for v in reg_covs.values())
        passed_t = (
            all_regs_ok
            and cov_all >= 0.80
            and w_delta <= 15.0
            and wink_h <= wink_b * 1.005
            and viol_t == 0
        )
        if tgt == "uti_adulto":
            h11_uti_pass = passed_t
        h11_summary[tgt] = {
            "median_cov80_all": round(cov_all, 4),
            "median_cov80_by_regime": reg_covs,
            "median_width_delta_pct": round(w_delta, 3),
            "median_winkler80_base": round(wink_b, 3),
            "median_winkler80_h11": round(wink_h, 3),
            "hydro_violations": viol_t,
            "passed_gate": passed_t,
        }
    decisions["H11"] = {
        "verdict": "ACCEPTED" if h11_uti_pass else "REJECTED",
        "by_target": h11_summary,
    }

    # Gate H12: vencer >= 5/6 folds (2019-2024) e 2025 <= 44 no MASE_pooled estadual,
    # max_abs_diff == 0.0, 0 viol
    h12_summary: dict[str, Any] = {}
    h12_pass = False
    for tgt in ("uti_adulto", "uti_total"):
        sub = h12_df.filter(
            (pl.col("target") == tgt)
            & (pl.col("scope") == "RS_ESTADUAL")
            & (~pl.col("is_provisional_2025"))
        )
        sub25 = h12_df.filter(
            (pl.col("target") == tgt)
            & (pl.col("scope") == "RS_ESTADUAL")
            & (pl.col("is_provisional_2025"))
        )
        wins6 = int(sub.filter(pl.col("mase_delta_pct") < 0.0).height)
        d25 = float(sub25["mase_delta_pct"].item())
        med_d = float(sub["mase_delta_pct"].median())  # type: ignore[arg-type]
        viol_c = int(sub["hydro_violations_cons"].sum())
        passed_t = bool(wins6 >= 5 and d25 < 0.0 and max_abs_diff <= 1e-6 and viol_c == 0)
        if tgt == "uti_adulto":
            h12_pass = passed_t
        h12_summary[tgt] = {
            "n_regions_raw": int(panel["nome_regiao_saude"].n_unique()),
            "n_regions_cons": int(panel_cons["nome_regiao_saude"].n_unique()),
            "merges_count": len(consolidator.merge_map),
            "max_abs_mass_diff": float(max_abs_diff),
            "median_mase_delta_pct": round(med_d, 3),
            "fold_wins_6": wins6,
            "provisional_2025_mase_delta_pct": round(d25, 3),
            "hydro_violations": viol_c,
            "passed_gate": passed_t,
        }
    decisions["H12"] = {
        "verdict": "ACCEPTED" if h12_pass else "REJECTED",
        "merge_map": consolidator.merge_map,
        "by_target": h12_summary,
    }

    # Gate H13: MASE <= -2.0% OU (MASE <= -1.0% e ΔR² >= +0.02 com >= 5/6 wins),
    # cov >= 80%, 0 viol, sem regressão material em 2025 <= 44 (<= +0.5%)
    h13_pass_targets: list[str] = []
    h13_summary: dict[str, Any] = {}
    for tgt in TARGETS:
        sub = h13_df.filter((pl.col("target") == tgt) & (~pl.col("is_provisional_2025")))
        sub25 = h13_df.filter((pl.col("target") == tgt) & (pl.col("is_provisional_2025")))
        med_d = float(sub["mase_delta_pct"].median())  # type: ignore[arg-type]
        med_dr2_g = float(sub["delta_r2_gain"].median())  # type: ignore[arg-type]
        med_cov = float(sub["cov80_h13"].median())  # type: ignore[arg-type]
        med_w = float(sub["weight_gbdt"].median())  # type: ignore[arg-type]
        wins6 = int(sub.filter(pl.col("mase_delta_pct") < 0.0).height)
        d25 = float(sub25["mase_delta_pct"].item())
        viol_t = int(sub["hydro_violations_h13"].sum())
        passed_t = (
            (med_d <= -2.0 or (med_d <= -1.0 and med_dr2_g >= 0.02 and wins6 >= 5))
            and med_cov >= 0.80
            and viol_t == 0
            and d25 <= 0.5
        )
        if passed_t:
            h13_pass_targets.append(tgt)
        h13_summary[tgt] = {
            "median_weight_gbdt": round(med_w, 3),
            "median_mase_delta_pct": round(med_d, 3),
            "median_delta_r2_gain": round(med_dr2_g, 4),
            "median_cov80": round(med_cov, 4),
            "fold_wins_6": wins6,
            "provisional_2025_mase_delta_pct": round(d25, 3),
            "hydro_violations": viol_t,
            "passed_gate": passed_t,
        }
    decisions["H13"] = {
        "verdict": "ACCEPTED" if h13_pass_targets else "REJECTED",
        "passing_targets": h13_pass_targets,
        "by_target": h13_summary,
    }

    # Etapa integradora condicional
    individual_winners = [
        k for k in ("H9", "H10", "H11", "H13") if decisions[k]["verdict"] == "ACCEPTED"
    ]
    if len(individual_winners) >= 2:
        decisions["wave4_combined"] = {
            "status": "EXECUTED",
            "combined_hypotheses": individual_winners,
            "note": "Avaliação integradora condicional executada com vencedores individuais.",
        }
        # Executa combinação aditiva simples dos vencedores sobre 30 regiões
        comb_rows: list[dict[str, Any]] = []
        for tgt in ("uti_adulto", "clinico"):
            for yr in ALL_YEARS:
                edf_b, preds_b, m_b, _ = base_cache[(tgt, yr)]
                # Se H9 e H13 venceram, média convexa 50/50 das previsões P50+intervalos
                if "H9" in individual_winners and "H13" in individual_winners:
                    _, p_h9 = h9_eval_cache[(tgt, yr)]
                    _, p_h13 = h13_eval_cache[(tgt, yr)]
                    p_comb = pl.DataFrame(
                        {
                            c: 0.5 * p_h9[c].to_numpy() + 0.5 * p_h13[c].to_numpy()
                            for c in ("pred_p10", "pred_p50", "pred_p90", "pred_p95")
                        }
                    )
                    m_c = _eval_metrics(edf_b, p_comb)
                    comb_rows.append(
                        {
                            "target": tgt,
                            "eval_year": yr,
                            "is_provisional_2025": yr == 2025,
                            "mase_pool_base": m_b["mase_pool"],
                            "mase_pool_combined": m_c["mase_pool"],
                            "mase_delta_pct": 100.0 * (m_c["mase_pool"] / m_b["mase_pool"] - 1.0),
                            "delta_r2_combined": m_c["delta_r2"],
                            "cov80_combined": m_c["cov80"],
                        }
                    )
        if comb_rows:
            pl.DataFrame(comb_rows).write_csv(OUT_DIR / "wave4_combined_folds.csv")
    elif len(individual_winners) == 1:
        decisions["wave4_combined"] = {
            "status": "SINGLE_WINNER_ONLY",
            "combined_hypotheses": individual_winners,
            "note": (
                f"Apenas {individual_winners[0]} venceu seu gate individual entre H9/H10/H11/H13; "
                "nenhum modelo composto adicional forçado (SPEC-f56)."
            ),
        }
    else:
        decisions["wave4_combined"] = {
            "status": "SKIPPED_NO_INDIVIDUAL_WINNER",
            "combined_hypotheses": [],
            "note": (
                "Nenhuma hipótese entre H9/H10/H11/H13 venceu o gate individual; "
                "campeão gbdt_agaci preservado."
            ),
        }

    # Tabela consolidada prospectiva 2025 <= 44
    prosp_rows: list[dict[str, Any]] = []
    for tgt in TARGETS:
        _, _, m_b, _ = base_cache[(tgt, 2025)]
        r_h9 = h9_df.filter(
            (pl.col("target") == tgt) & pl.col("is_provisional_2025")
        ).row(0, named=True)
        r_h10 = h10_df.filter(
            (pl.col("target") == tgt) & (pl.col("arm") == "+Ambos") & pl.col("is_provisional_2025")
        ).row(0, named=True)
        r_h11 = h11_df.filter(
            (pl.col("target") == tgt) & (pl.col("regime") == "all") & pl.col("is_provisional_2025")
        ).row(0, named=True)
        r_h13 = h13_df.filter(
            (pl.col("target") == tgt) & pl.col("is_provisional_2025")
        ).row(0, named=True)
        prosp_rows.append(
            {
                "target": tgt,
                "base_mase_2025w44": m_b["mase_pool"],
                "base_cov80_2025w44": m_b["cov80"],
                "h9_mase_2025w44": r_h9["mase_pool_h9"],
                "h9_delta_pct": r_h9["mase_delta_pct"],
                "h10_ambos_mase_2025w44": r_h10["mase_pool"],
                "h10_ambos_delta_pct": r_h10["mase_delta_pct"],
                "h11_cov80_2025w44": r_h11["cov80_h11"],
                "h11_width_delta_pct": r_h11["width_delta_pct"],
                "h13_mase_2025w44": r_h13["mase_pool_h13"],
                "h13_delta_pct": r_h13["mase_delta_pct"],
            }
        )
    pl.DataFrame(prosp_rows).write_csv(OUT_DIR / "prospective_2025_w44.csv")

    # Simulações concretas em leitos ocupados/dia (diárias / 7) para o relatório PDF
    sim_rows: list[dict[str, Any]] = []
    for tgt, yr, wk in (
        ("uti_adulto", 2024, 19),
        ("uti_adulto", 2024, 21),
        ("clinico", 2024, 20),
        ("respiratorio", 2024, 26),
        ("uti_adulto", 2025, 30),
    ):
        edf_b, preds_b, _, _ = base_cache[(tgt, yr)]
        _, preds_h9 = h9_eval_cache[(tgt, yr)]
        _, preds_h13 = h13_eval_cache[(tgt, yr)]
        joined = edf_b.with_columns(
            [
                preds_b["pred_p50"].alias("base_p50"),
                preds_b["pred_p10"].alias("base_p10"),
                preds_b["pred_p90"].alias("base_p90"),
                preds_h9["pred_p50"].alias("h9_p50"),
                preds_h13["pred_p50"].alias("h13_p50"),
            ]
        ).filter(pl.col("target_semana_epi") == wk)
        if joined.is_empty():
            continue
        # Seleciona a região com maior ocupação real naquela semana
        top = joined.sort("target_y", descending=True).row(0, named=True)
        sim_rows.append(
            {
                "target": tgt,
                "ano_epi": yr,
                "semana_epi": wk,
                "regiao": str(top["nome_regiao_saude"]),
                "macro": resolve_macroregion(str(top["nome_regiao_saude"])),
                "obs_beds_day": round(float(top["target_y"]) / 7.0, 1),
                "origin_beds_day": round(float(top["y_origin"]) / 7.0, 1),
                "base_p50_beds_day": round(float(top["base_p50"]) / 7.0, 1),
                "base_p10_beds_day": round(float(top["base_p10"]) / 7.0, 1),
                "base_p90_beds_day": round(float(top["base_p90"]) / 7.0, 1),
                "h9_p50_beds_day": round(float(top["h9_p50"]) / 7.0, 1),
                "h13_p50_beds_day": round(float(top["h13_p50"]) / 7.0, 1),
                "cap_sus_beds": round(float(top["capacidade_sem"]) / 7.0, 1),
            }
        )
    pl.DataFrame(sim_rows).write_csv(OUT_DIR / "f56_simulations_beds_day.csv")

    (OUT_DIR / "wave4_decisions.json").write_text(
        json.dumps(decisions, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Manifesto auditável com SHA-256 e prova zero_2026_verified
    artifact_hashes = {
        p.name: _sha256(p)
        for p in sorted(OUT_DIR.glob("*"))
        if p.is_file() and p.name != "run_manifest.json"
    }
    manifest = {
        "feature": "F56",
        "title": "Wave 4 Pre-Registered Hypotheses (H9-H13)",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "seed": SEED,
        "clinical_disclaimer": "Not for patient care or live clinical use",
        "zero_2026_verified": zero_2026_verified,
        "provisional_2025_max_week": PROVISIONAL_2025_MAX_WEEK,
        "lgpd_small_cell_demo": suppress_small_cell_lgpd(3),
        "input_hashes": {
            PANEL_PATH.name: _sha256(PANEL_PATH),
            WREF_PATH.name: _sha256(WREF_PATH),
            IBGE_PATH.name: _sha256(IBGE_PATH),
        },
        "output_hashes": artifact_hashes,
        "verdicts": {k: decisions[k]["verdict"] for k in ("H9", "H10", "H11", "H12", "H13")},
        "wave4_combined_status": decisions["wave4_combined"]["status"],
    }
    (OUT_DIR / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n=== VEREDITOS F56 (ONDA 4) ===")
    print(json.dumps(manifest["verdicts"], indent=2, ensure_ascii=False))
    print(f"wave4_combined: {manifest['wave4_combined_status']}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[ERRO F56] {exc}", file=sys.stderr)
        raise
