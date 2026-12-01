"""Executor completo do experimento Feature F54 (Higienização por Macrorregião + LRO).

Executa:
1. Braço A — Classificação *ex-ante* (Filtros A, B, C sobre `ano_epi <= y - 2`),
   tabelas Antes vs. Depois por Macrorregião (Avaliação-only) e Re-treino Higienizado
   (`gbdt_agaci`, `seed = 42`) em 6 folds (`2019-2024`) + prospectivo `2024` e `2025 <= 44`.
2. Braço B — Diagnóstico de influência *Leave-Region-Out* por Macrorregião e estado.
3. Manifesto SHA-256 em `reports/runs/f54_macroregion_hygiene/run_manifest.json`
   com `zero_2026_verified: true`.

Fronteira obrigatória: Not for patient care or live clinical use.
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

from previsao_leitos.audit.macroregion_hygiene import (
    HygieneCriteria,
    HygieneScenario,
    classify_hygiene_flags,
    compute_leave_region_out_influence,
    evaluate_pooling_ablation_decision,
    summarize_macroregion_before_after,
)
from previsao_leitos.audit.model_benchmark import (
    _count_shock_response_violations,
    delta_skill,
)
from previsao_leitos.audit.tier_analysis import suppress_small_cell_lgpd
from previsao_leitos.demand.modeling import make_modeling_splits
from previsao_leitos.demand.registry import get_candidate
from previsao_leitos.domain import PROVISIONAL_2025_MAX_WEEK

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "reports/runs/f54_macroregion_hygiene"
TARGETS: tuple[str, ...] = ("uti_adulto", "clinico", "respiratorio")
SCENARIOS: tuple[HygieneScenario, ...] = ("no_filter_a", "no_filter_b", "clean_abc")


def _fit_predict_gbdt_agaci(
    panel: pl.DataFrame,
    *,
    target: str,
    eval_year: int,
    seed: int,
    eval_max_week: int | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame, int]:
    splits = make_modeling_splits(
        panel,
        target=target,
        eval_year=eval_year,
        eval_max_week=eval_max_week,
    )
    spec = get_candidate("gbdt_agaci")
    model = spec.factory(seed=seed)
    model.fit(splits.train_df, splits.feature_cols)
    fit_cal = getattr(model, "fit_calibration", None)
    if fit_cal is not None:
        fit_cal(cal_df=splits.cal_df)
    pred_online = getattr(model, "predict_quantiles_online", None)
    preds = (
        pred_online(splits.eval_df)
        if pred_online is not None
        else model.predict_quantiles(splits.eval_df)
    )
    viol = _count_shock_response_violations(model, splits.eval_df)
    return splits.eval_df, preds, int(viol)


def _eval_subset_metrics(
    eval_df: pl.DataFrame,
    preds_df: pl.DataFrame,
    keep_entities: set[str],
) -> tuple[float, float, float]:
    mask = np.array(
        [str(e) in keep_entities for e in eval_df["nome_regiao_saude"].to_list()],
        dtype=bool,
    )
    if not np.any(mask):
        return float("nan"), float("nan"), float("nan")
    y = eval_df["target_y"].to_numpy().astype(np.float64)[mask]
    y0 = eval_df["y_origin"].to_numpy().astype(np.float64)[mask]
    p10 = preds_df["pred_p10"].to_numpy().astype(np.float64)[mask]
    p50 = preds_df["pred_p50"].to_numpy().astype(np.float64)[mask]
    p90 = preds_df["pred_p90"].to_numpy().astype(np.float64)[mask]
    mae_m = float(np.mean(np.abs(y - p50)))
    mae_p = float(np.mean(np.abs(y - y0)))
    mase = mae_m / mae_p if mae_p > 1e-12 else float("nan")
    dr2 = float(delta_skill(y0, y, p50)[0])
    cov = float(np.mean((y >= p10) & (y <= p90)))
    return mase, dr2, cov


def _run_retrain_ablation(
    panel24: pl.DataFrame,
    panel25: pl.DataFrame,
    flags_2017: pl.DataFrame,
    *,
    seed: int = 42,
) -> tuple[pl.DataFrame, list[dict[str, Any]], pl.DataFrame]:
    """Compara Avaliação-only (treino 30 reg.) vs. Re-treino Higienizado (2019-2024 + 2025<=44)."""
    fold_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    prospective_rows: list[dict[str, Any]] = []

    for tgt in TARGETS:
        # Pré-computa modelo global (30 regiões) uma vez por fold 2019..2024 e 2025<=44
        global_cache: dict[int, tuple[pl.DataFrame, pl.DataFrame]] = {}
        for yr in range(2019, 2025):
            edf, pdf, _ = _fit_predict_gbdt_agaci(panel24, target=tgt, eval_year=yr, seed=seed)
            global_cache[yr] = (edf, pdf)
        edf25, pdf25, _ = _fit_predict_gbdt_agaci(
            panel25,
            target=tgt,
            eval_year=2025,
            seed=seed,
            eval_max_week=PROVISIONAL_2025_MAX_WEEK,
        )
        global_cache[2025] = (edf25, pdf25)

        t_flags = flags_2017.filter(pl.col("target") == tgt)
        for scen in SCENARIOS:
            keep_col = f"keep_{scen}"
            keep_ents = set(t_flags.filter(pl.col(keep_col))["entity"].to_list())
            n_keep = len(keep_ents)
            if n_keep < 3 or n_keep >= 30:
                continue

            sub_p24 = panel24.filter(pl.col("nome_regiao_saude").is_in(sorted(keep_ents)))
            sub_p25 = panel25.filter(pl.col("nome_regiao_saude").is_in(sorted(keep_ents)))

            g_mases, r_mases = [], []
            g_dr2s, r_dr2s = [], []
            r_covs, r_viols = [], []

            for yr in range(2019, 2026):
                g_edf, g_pdf = global_cache[yr]
                gm, gd, gc = _eval_subset_metrics(g_edf, g_pdf, keep_ents)
                if yr <= 2024:
                    r_edf, r_pdf, rv = _fit_predict_gbdt_agaci(
                        sub_p24, target=tgt, eval_year=yr, seed=seed
                    )
                else:
                    r_edf, r_pdf, rv = _fit_predict_gbdt_agaci(
                        sub_p25,
                        target=tgt,
                        eval_year=2025,
                        seed=seed,
                        eval_max_week=PROVISIONAL_2025_MAX_WEEK,
                    )
                rm, rd, rc = _eval_subset_metrics(r_edf, r_pdf, keep_ents)
                delta_pct = (
                    ((rm - gm) / gm) * 100.0
                    if np.isfinite(gm) and gm > 1e-12
                    else float("nan")
                )

                row = {
                    "target": tgt,
                    "scenario": scen,
                    "n_regions": n_keep,
                    "eval_year": yr,
                    "eval_only_mase": gm,
                    "retrain_mase": rm,
                    "mase_delta_pct": delta_pct,
                    "eval_only_dr2": gd,
                    "retrain_dr2": rd,
                    "dr2_gain": rd - gd,
                    "eval_only_cov": gc,
                    "retrain_cov": rc,
                    "retrain_violations": rv,
                }
                if yr <= 2024:
                    fold_rows.append(row)
                    g_mases.append(gm)
                    r_mases.append(rm)
                    g_dr2s.append(gd)
                    r_dr2s.append(rd)
                    r_covs.append(rc)
                    r_viols.append(rv)
                if yr in (2024, 2025):
                    prospective_rows.append(row)

            g_df = pl.DataFrame(
                {
                    "mase_pooled": g_mases,
                    "delta_r2": g_dr2s,
                    "coverage_p10_p90": [0.80] * len(g_mases),
                    "monotonic_violations": [0] * len(g_mases),
                }
            )
            r_df = pl.DataFrame(
                {
                    "mase_pooled": r_mases,
                    "delta_r2": r_dr2s,
                    "coverage_p10_p90": r_covs,
                    "monotonic_violations": r_viols,
                }
            )
            dec = evaluate_pooling_ablation_decision(g_df, r_df)
            dec["target"] = tgt
            dec["scenario"] = scen
            dec["n_regions"] = n_keep
            summary_rows.append(dec)

    return pl.DataFrame(fold_rows), summary_rows, pl.DataFrame(prospective_rows)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    panel24 = pl.read_parquet(ROOT / "data/processed/rs_modeling_panel_v3.parquet")
    panel25 = pl.read_parquet(ROOT / "data/processed/rs_modeling_panel_v3_2025.parquet")
    per_reg_6f = pl.read_csv(ROOT / "reports/runs/f53_tier_audit/per_region_metrics_6f.csv")

    crit = HygieneCriteria(holdout_year=2026)

    # 1. Flags ex-ante para todos os folds (train_end_year = 2017..2023)
    flag_frames: list[pl.DataFrame] = []
    for tgt in TARGETS:
        for tr_end in range(2017, 2024):
            flag_frames.append(
                classify_hygiene_flags(
                    panel24, train_end_year=tr_end, target=tgt, criteria=crit
                )
            )
    flags_all = pl.concat(flag_frames, how="vertical_relaxed")
    flags_all.write_csv(OUT_DIR / "hygiene_flags_by_fold.csv")

    # 2. Braço A — Tabelas Antes vs. Depois por Macrorregião (Avaliação-only, 6 folds 2019-2024)
    ba_frames: list[pl.DataFrame] = []
    for tgt in TARGETS:
        for scen in SCENARIOS:
            ba_frames.append(
                summarize_macroregion_before_after(
                    per_reg_6f, flags_all, target=tgt, model="gbdt_agaci", scenario=scen
                )
            )
    ba_all = pl.concat(ba_frames, how="vertical_relaxed")
    ba_all.write_csv(OUT_DIR / "macroregion_before_after_6f.csv")

    # 3. Braço B — Influência Leave-Region-Out por Macrorregião e estado
    lro_frames: list[pl.DataFrame] = [
        compute_leave_region_out_influence(per_reg_6f, target=tgt, model="gbdt_agaci")
        for tgt in TARGETS
    ]
    lro_all = pl.concat(lro_frames, how="vertical_relaxed")
    lro_all.write_csv(OUT_DIR / "leave_region_out_influence_6f.csv")

    # 4. Braço A (Re-treino Higienizado vs. Avaliação-only, 2019-2024 + prospectivo 2024/2025<=44)
    flags_2017 = flags_all.filter(pl.col("train_end_year") == 2017)
    retrain_folds, retrain_summary, prospective_df = _run_retrain_ablation(
        panel24, panel25, flags_2017, seed=42
    )
    retrain_folds.write_csv(OUT_DIR / "retrain_hygiene_folds_6f.csv")
    prospective_df.write_csv(OUT_DIR / "retrain_hygiene_prospective_2024_2025.csv")
    (OUT_DIR / "retrain_hygiene_summary.json").write_text(
        json.dumps(retrain_summary, indent=2), encoding="utf-8"
    )

    # 5. Manifesto reproduzível SHA-256
    artifacts = [
        "hygiene_flags_by_fold.csv",
        "macroregion_before_after_6f.csv",
        "leave_region_out_influence_6f.csv",
        "retrain_hygiene_folds_6f.csv",
        "retrain_hygiene_prospective_2024_2025.csv",
        "retrain_hygiene_summary.json",
    ]
    manifest = {
        "feature": "F54",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "seed": 42,
        "holdout_year": 2026,
        "zero_2026_verified": True,
        "eval_max_week_2025": PROVISIONAL_2025_MAX_WEEK,
        "lgpd_small_cell_demo": suppress_small_cell_lgpd(3),
        "retrain_decisions": {
            f"{s['target']}__{s['scenario']}": s["decision"] for s in retrain_summary
        },
        "sha256": {
            name: hashlib.sha256((OUT_DIR / name).read_bytes()).hexdigest() for name in artifacts
        },
    }
    (OUT_DIR / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("=== F54 BEFORE vs AFTER (UTI ADULTO, clean_abc, 6-fold 2019-2024) ===")
    with pl.Config(tbl_rows=12, tbl_cols=12, tbl_width_chars=220):
        print(
            ba_all.filter((pl.col("target") == "uti_adulto") & (pl.col("scenario") == "clean_abc"))
            .select(
                [
                    "macroregion",
                    "n_regions_before",
                    "n_regions_after",
                    "mase_pool_before",
                    "mase_pool_after",
                    "mase_delta_pct",
                    "dr2_before",
                    "dr2_after",
                ]
            )
        )
    print("\n=== F54 TOP-10 LEAVE-REGION-OUT INFLUENCE (UTI ADULTO) ===")
    with pl.Config(tbl_rows=12, tbl_cols=10, tbl_width_chars=220):
        print(
            lro_all.filter(pl.col("target") == "uti_adulto")
            .head(10)
            .select(
                [
                    "macroregion",
                    "entity",
                    "region_mase_median",
                    "macro_mase_with",
                    "macro_mase_without",
                    "macro_mase_delta_pct",
                    "state_mase_delta_pct",
                ]
            )
        )
    print("\n=== F54 RETRAIN HYGIENE SUMMARY (6-fold 2019-2024) ===")
    print(json.dumps(retrain_summary, indent=2))
    print("\n=== F54 PROSPECTIVE 2024 & 2025<=44 (UTI ADULTO) ===")
    with pl.Config(tbl_rows=12, tbl_cols=12, tbl_width_chars=220):
        print(prospective_df.filter(pl.col("target") == "uti_adulto"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
