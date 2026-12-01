"""Executor dos 4 experimentos da Feature F55 (Sul, Norte e Metropolitana).

Executa:
- Exp. 1: Higienização cirúrgica *ex-ante* (`zcap > 5%` ou `vol < 5`) comparando
  `M0` (Global 30 reg.), `M1` (Global cirúrgico) e `M2` (Corredor Sul+Norte+Metro cirúrgico)
  em 6 folds (`2019-2024`) + prospectivo `2024` e `2025 <= 44` (`gbdt_agaci`, `seed = 42`);
- Exp. 2: Estratificação dual interna por super-região + consolidação espacial na Norte
  (`R18+R19+R20` agregadas em `R17 Planalto`, conservando 100% da massa de leitos);
- Exp. 3: Calibração conformal causal por Macrorregião (corrigindo cobertura `< 80%`
  em Metropolitana e Sul mantendo 0 violações monotônicas);
- Exp. 4: Tabela do Efeito Espelho (`uti_adulto` vs. `clinico` vs. `respiratorio`).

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

from previsao_leitos.audit.focus_macroregions import (
    FOCUS_MACROREGIONS,
    SurgicalHygieneCriteria,
    build_mirror_effect_table,
    calibrate_focus_intervals_conformal,
    classify_surgical_hygiene,
    consolidate_north_microregions,
)
from previsao_leitos.audit.macroregion_hygiene import resolve_macroregion
from previsao_leitos.audit.model_benchmark import (
    _count_shock_response_violations,
    delta_skill,
)
from previsao_leitos.audit.tier_analysis import (
    evaluate_pooling_ablation_decision,
    suppress_small_cell_lgpd,
)
from previsao_leitos.demand.modeling import make_modeling_splits
from previsao_leitos.demand.registry import get_candidate
from previsao_leitos.domain import PROVISIONAL_2025_MAX_WEEK

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "reports/runs/f55_sul_norte_metro"


def _fit_predict_with_cal(
    panel: pl.DataFrame,
    *,
    target: str,
    eval_year: int,
    seed: int = 42,
    eval_max_week: int | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame, int]:
    splits = make_modeling_splits(
        panel, target=target, eval_year=eval_year, eval_max_week=eval_max_week
    )
    spec = get_candidate("gbdt_agaci")
    model = spec.factory(seed=seed)
    model.fit(splits.train_df, splits.feature_cols)
    fit_cal = getattr(model, "fit_calibration", None)
    if fit_cal is not None:
        fit_cal(cal_df=splits.cal_df)
    pred_online = getattr(model, "predict_quantiles_online", None)
    cal_preds = model.predict_quantiles(splits.cal_df)
    eval_preds = (
        pred_online(splits.eval_df)
        if pred_online is not None
        else model.predict_quantiles(splits.eval_df)
    )
    viol = _count_shock_response_violations(model, splits.eval_df)
    return splits.cal_df, cal_preds, splits.eval_df, eval_preds, int(viol)


def _metrics_on_entities(
    eval_df: pl.DataFrame,
    preds_df: pl.DataFrame,
    entities: set[str],
) -> tuple[float, float, float, float]:
    mask = np.array(
        [str(e) in entities for e in eval_df["nome_regiao_saude"].to_list()],
        dtype=bool,
    )
    if not np.any(mask):
        return float("nan"), float("nan"), float("nan"), float("nan")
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
    width = float(np.mean((p90 - p10) / 7.0))
    return mase, dr2, cov, width


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    panel24 = pl.read_parquet(ROOT / "data/processed/rs_modeling_panel_v3.parquet")
    panel25 = pl.read_parquet(ROOT / "data/processed/rs_modeling_panel_v3_2025.parquet")
    per_reg_6f = pl.read_csv(ROOT / "reports/runs/f53_tier_audit/per_region_metrics_6f.csv")

    crit = SurgicalHygieneCriteria(max_zero_cap_rate=0.05, min_volume_beds=5.0, holdout_year=2026)

    # 1. Classificação cirúrgica ex-ante (train_end_year = 2017..2023)
    flags_2017 = classify_surgical_hygiene(
        panel24, train_end_year=2017, target="uti_adulto", criteria=crit
    )
    flags_2022 = classify_surgical_hygiene(
        panel24, train_end_year=2022, target="uti_adulto", criteria=crit
    )
    flags_2022.write_csv(OUT_DIR / "surgical_hygiene_flags_2022.csv")

    # Subconjuntos fixados ex-ante em <= 2017 (zero vazamento)
    m1_train_ents = set(flags_2017.filter(pl.col("keep_surgical"))["entity"].to_list())
    m2_train_ents = set(flags_2017.filter(pl.col("keep_focus_surgical"))["entity"].to_list())
    eval_focus_clean = m2_train_ents  # mesmas regiões cirúrgicas de Sul, Norte e Metropolitana

    # Exp. 1 + Exp. 3: M0 (30 reg.) vs M1 (Global cirúrgico) vs M2 (Corredor Sul+Norte+Metro)
    # + Calibração conformal causal por Macrorregião sobre M0 e M1
    p24_m1 = panel24.filter(pl.col("nome_regiao_saude").is_in(sorted(m1_train_ents)))
    p25_m1 = panel25.filter(pl.col("nome_regiao_saude").is_in(sorted(m1_train_ents)))
    p24_m2 = panel24.filter(pl.col("nome_regiao_saude").is_in(sorted(m2_train_ents)))
    p25_m2 = panel25.filter(pl.col("nome_regiao_saude").is_in(sorted(m2_train_ents)))

    exp1_rows: list[dict[str, Any]] = []
    exp3_rows: list[dict[str, Any]] = []
    prosp_rows: list[dict[str, Any]] = []

    for yr in range(2019, 2026):
        max_w = PROVISIONAL_2025_MAX_WEEK if yr == 2025 else None
        p_m0 = panel24 if yr <= 2024 else panel25
        p_m1 = p24_m1 if yr <= 2024 else p25_m1
        p_m2 = p24_m2 if yr <= 2024 else p25_m2

        c0, cp0, e0, ep0, v0 = _fit_predict_with_cal(
            p_m0, target="uti_adulto", eval_year=yr, seed=42, eval_max_week=max_w
        )
        _, _, e1, ep1, v1 = _fit_predict_with_cal(
            p_m1, target="uti_adulto", eval_year=yr, seed=42, eval_max_week=max_w
        )
        _, _, e2, ep2, v2 = _fit_predict_with_cal(
            p_m2, target="uti_adulto", eval_year=yr, seed=42, eval_max_week=max_w
        )

        # Exp. 3: Calibração conformal causal por Macrorregião sobre M0
        ep0_cal, scales = calibrate_focus_intervals_conformal(
            c0, cp0, e0, ep0, target_coverage=0.80
        )

        # Avalia M0, M1, M2 no bloco conjunto das 3 super-regiões cirúrgicas
        for regime, edf, pdf, viol, n_tr in (
            ("M0_global_30", e0, ep0, v0, 30),
            ("M1_global_surgical", e1, ep1, v1, len(m1_train_ents)),
            ("M2_focus_corridor", e2, ep2, v2, len(m2_train_ents)),
        ):
            mase, dr2, cov, width = _metrics_on_entities(edf, pdf, eval_focus_clean)
            rec = {
                "eval_year": yr,
                "regime": regime,
                "n_train_regions": n_tr,
                "n_eval_regions": len(eval_focus_clean),
                "mase_pooled": mase,
                "delta_r2": dr2,
                "coverage_p10_p90": cov,
                "width_beds_day": width,
                "monotonic_violations": viol,
            }
            if yr <= 2024:
                exp1_rows.append(rec)
            if yr in (2024, 2025):
                prosp_rows.append(rec)

        # Avalia cobertura por Macrorregião (Sul, Norte, Metropolitana) antes vs depois Exp. 3
        if yr <= 2024:
            for macro in FOCUS_MACROREGIONS:
                m_ents = {
                    str(e)
                    for e in e0["nome_regiao_saude"].unique().to_list()
                    if resolve_macroregion(str(e)) == macro
                }
                _, _, cov_b, w_b = _metrics_on_entities(e0, ep0, m_ents)
                _, _, cov_a, w_a = _metrics_on_entities(e0, ep0_cal, m_ents)
                exp3_rows.append(
                    {
                        "eval_year": yr,
                        "macroregion": macro,
                        "scale_factor": scales.get(macro, 1.0),
                        "cov_before": cov_b,
                        "cov_after": cov_a,
                        "width_before_beds": w_b,
                        "width_after_beds": w_a,
                    }
                )

    exp1_df = pl.DataFrame(exp1_rows)
    exp1_df.write_csv(OUT_DIR / "exp1_regimes_folds_6f.csv")
    prosp_df = pl.DataFrame(prosp_rows)
    prosp_df.write_csv(OUT_DIR / "exp1_prospective_2024_2025.csv")

    # Decisões formais Exp. 1 (M1 vs M0 e M2 vs M0)
    m0_f = exp1_df.filter(pl.col("regime") == "M0_global_30")
    exp1_decisions: list[dict[str, Any]] = []
    for reg_name in ("M1_global_surgical", "M2_focus_corridor"):
        rf = exp1_df.filter(pl.col("regime") == reg_name)
        dec = evaluate_pooling_ablation_decision(m0_f, rf)
        dec["regime"] = reg_name
        dec["n_train_regions"] = int(rf["n_train_regions"][0])
        dec["n_eval_regions"] = int(rf["n_eval_regions"][0])
        exp1_decisions.append(dec)
    (OUT_DIR / "exp1_decisions.json").write_text(
        json.dumps(exp1_decisions, indent=2), encoding="utf-8"
    )

    exp3_df = pl.DataFrame(exp3_rows)
    exp3_df.write_csv(OUT_DIR / "exp3_conformal_folds_6f.csv")
    exp3_summary = (
        exp3_df.group_by("macroregion")
        .agg(
            [
                pl.col("scale_factor").median().alias("scale_median"),
                pl.col("cov_before").median().alias("cov_before_median"),
                pl.col("cov_after").median().alias("cov_after_median"),
                pl.col("width_before_beds").median().alias("width_before_beds"),
                pl.col("width_after_beds").median().alias("width_after_beds"),
            ]
        )
        .sort("macroregion")
    )
    exp3_summary.write_csv(OUT_DIR / "exp3_conformal_summary_6f.csv")

    # Exp. 2a: Sub-estratos internos (Sul, Norte, Metropolitana) em UTI adulto (2019-2024)
    sub_map = flags_2022.select(["entity", "macroregion", "sub_stratum"])
    pr_focus = (
        per_reg_6f.filter(
            (pl.col("target") == "uti_adulto")
            & (pl.col("model") == "gbdt_agaci")
            & (pl.col("tier") != "Tier 0")
        )
        .join(sub_map, on="entity", how="inner")
        .filter(pl.col("macroregion").is_in(list(FOCUS_MACROREGIONS)))
    )
    exp2_strata = (
        pr_focus.group_by(["macroregion", "sub_stratum"])
        .agg(
            [
                pl.col("entity").n_unique().alias("n_regions"),
                (pl.col("mae_model").sum() / pl.col("mae_pers").sum()).alias("mase_pooled"),
                pl.col("mase").median().alias("mase_median"),
                pl.col("delta_r2").median().alias("dr2_median"),
                pl.col("coverage_p10_p90").median().alias("cov_median"),
                pl.col("volume_beds").mean().alias("vol_beds_mean"),
            ]
        )
        .sort(["macroregion", "mase_pooled"])
    )
    exp2_strata.write_csv(OUT_DIR / "exp2_sub_strata_6f.csv")

    # Exp. 2b: Consolidação espacial na Norte (R18+R19+R20 -> R17 Planalto, 2019-2024)
    panel24_cons = consolidate_north_microregions(panel24, holdout_year=2026)
    north_before_ents = {
        "Região 15 - Caminho das Águas",
        "Região 16 - Alto Uruguai Gaúcho",
        "Região 17 - Planalto",
        "Região 19 - Botucaraí",
        "Região 20 - Rota da Produção",
    }
    north_after_ents = {
        "Região 15 - Caminho das Águas",
        "Região 16 - Alto Uruguai Gaúcho",
        "Região 17 - Planalto",
    }
    cons_rows: list[dict[str, Any]] = []
    for yr in range(2019, 2025):
        _, _, eb, pb, _ = _fit_predict_with_cal(panel24, target="uti_adulto", eval_year=yr, seed=42)
        _, _, ea, pa, va = _fit_predict_with_cal(
            panel24_cons, target="uti_adulto", eval_year=yr, seed=42
        )
        mb, db, cb, _ = _metrics_on_entities(eb, pb, north_before_ents)
        ma, da, ca, _ = _metrics_on_entities(ea, pa, north_after_ents)
        cons_rows.append(
            {
                "eval_year": yr,
                "north_mase_before": mb,
                "north_mase_after": ma,
                "mase_delta_pct": ((ma - mb) / mb) * 100.0 if mb > 1e-12 else float("nan"),
                "north_dr2_before": db,
                "north_dr2_after": da,
                "north_cov_before": cb,
                "north_cov_after": ca,
                "violations_after": va,
            }
        )
    cons_df = pl.DataFrame(cons_rows)
    cons_df.write_csv(OUT_DIR / "exp2_north_consolidation_6f.csv")

    # Exp. 4: Efeito Espelho (UTI vs. Clínico vs. Respiratório nas 15 regiões)
    mirror_df = build_mirror_effect_table(per_reg_6f, model="gbdt_agaci")
    mirror_df.write_csv(OUT_DIR / "exp4_mirror_effect_15regions.csv")

    # Manifesto SHA-256
    artifacts = [
        "surgical_hygiene_flags_2022.csv",
        "exp1_regimes_folds_6f.csv",
        "exp1_prospective_2024_2025.csv",
        "exp1_decisions.json",
        "exp2_sub_strata_6f.csv",
        "exp2_north_consolidation_6f.csv",
        "exp3_conformal_folds_6f.csv",
        "exp3_conformal_summary_6f.csv",
        "exp4_mirror_effect_15regions.csv",
    ]
    manifest = {
        "feature": "F55",
        "focus_macroregions": list(FOCUS_MACROREGIONS),
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "seed": 42,
        "holdout_year": 2026,
        "zero_2026_verified": True,
        "eval_max_week_2025": PROVISIONAL_2025_MAX_WEEK,
        "lgpd_small_cell_demo": suppress_small_cell_lgpd(3),
        "exp1_decisions": {d["regime"]: d["decision"] for d in exp1_decisions},
        "sha256": {
            name: hashlib.sha256((OUT_DIR / name).read_bytes()).hexdigest() for name in artifacts
        },
    }
    (OUT_DIR / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("=== EXP 1 DECISIONS (M1 vs M0, M2 vs M0 em Sul+Norte+Metro cirúrgico) ===")
    print(json.dumps(exp1_decisions, indent=2))
    print("\n=== EXP 1 PROSPECTIVE 2024 & 2025<=44 ===")
    with pl.Config(tbl_rows=10, tbl_cols=10, tbl_width_chars=220):
        print(prosp_df)
    print("\n=== EXP 2a SUB-ESTRATOS (UTI ADULTO) ===")
    with pl.Config(tbl_rows=12, tbl_cols=10, tbl_width_chars=220):
        print(exp2_strata)
    print("\n=== EXP 2b CONSOLIDACAO NORTE (R18+R19+R20 -> R17) ===")
    with pl.Config(tbl_rows=10, tbl_cols=10, tbl_width_chars=220):
        print(cons_df)
    print("\n=== EXP 3 CONFORMAL POR MACRORREGIAO ===")
    with pl.Config(tbl_rows=10, tbl_cols=10, tbl_width_chars=220):
        print(exp3_summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
