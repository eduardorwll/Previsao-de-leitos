"""Benchmark multi-modelo: previsões, métricas, comparação e catraca.

Um único ponto de avaliação para todos os candidatos de demanda: treina cada um
com o mesmo split causal, mede os mesmos indicadores e compara com a persistência,
com o campeão registrado e entre si.

A catraca aqui é **quantílica** (MASE, Pinball P95, cobertura e *timing* de pico).
A especificidade de surto e o ECE binário continuam sendo auditados pelo caminho
dedicado da Task 1.2.4, e não são reavaliados neste módulo.

Fronteira obrigatória: Not for patient care or live clinical use.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np
import polars as pl

from previsao_leitos.audit.hypothesis_ledger import (
    ChampionChallengerRatchet,
    ModelScorecard,
    RatchetCriteria,
    RatchetEvaluation,
)
from previsao_leitos.audit.metrics import (
    compute_xcorr_lag,
    estimate_surge_probability_from_quantiles,
    evaluate_probabilistic_predictions,
    expected_calibration_error,
    percentage_error_summary,
    pinball_loss,
)
from previsao_leitos.demand.modeling import ModelingSplits
from previsao_leitos.demand.models import DemandForecaster
from previsao_leitos.demand.quantiles import SHOCK_COL as _SHOCK_COL
from previsao_leitos.demand.registry import (
    CandidateSpec,
    champion_spec,
    resolve_selection,
)
from previsao_leitos.domain import DataContractError

_MIN_ROWS_FOR_REGION_TABLE = 5


@dataclass(frozen=True)
class BenchmarkResult:
    """Saída auditável de um run de benchmark."""

    run_id: str
    target_key: str
    target_col: str
    eval_year: int
    predictions: pl.DataFrame
    metrics: pl.DataFrame
    comparison: pl.DataFrame
    decisions: pl.DataFrame
    eligibility: pl.DataFrame
    candidates: tuple[str, ...] = ()
    notes: tuple[str, ...] = field(default_factory=tuple)


def _fit_one(spec: CandidateSpec, splits: ModelingSplits, *, seed: int = 42) -> DemandForecaster:
    model = spec.factory(seed=seed)
    if spec.fit_mode == "plain":
        return model.fit(splits.train_df, splits.feature_cols)
    if spec.fit_mode == "train_cal":
        model.fit(splits.train_df, splits.feature_cols)
        calibrator = getattr(model, "fit_calibration", None)
        if calibrator is None:
            raise DataContractError(f"{spec.name}: calibração 'train_cal' indisponível.")
        return cast(DemandForecaster, calibrator(train_df=splits.train_df, cal_df=splits.cal_df))
    if spec.fit_mode == "cal_only":
        model.fit(splits.train_df, splits.feature_cols)
        calibrator = getattr(model, "fit_calibration", None)
        if calibrator is None:
            raise DataContractError(f"{spec.name}: calibração 'cal_only' indisponível.")
        return cast(DemandForecaster, calibrator(cal_df=splits.cal_df))
    raise DataContractError(f"{spec.name}: fit_mode desconhecido '{spec.fit_mode}'.")


def _count_shock_response_violations(
    model: DemandForecaster,
    eval_df: pl.DataFrame,
    *,
    feature_cols: Sequence[str] | None = None,
    bump: float = 0.10,
) -> int:
    """Conta quedas de P50 quando o choque hidrológico aumenta (ADR-0001)."""
    candidates = list(feature_cols) if feature_cols is not None else list(eval_df.columns)
    shock_cols = [
        col
        for col in dict.fromkeys([*candidates, _SHOCK_COL])
        if col in eval_df.columns
        and (col == _SHOCK_COL or col.startswith(f"{_SHOCK_COL}_lag"))
    ]
    if not shock_cols:
        return 0
    try:
        base = model.predict_quantiles(eval_df)["pred_p50"].to_numpy().astype(np.float64)
        bumped = eval_df.with_columns(
            [
                (pl.col(col).fill_null(0.0) + bump).clip(0.0, 1.0).alias(col)
                for col in shock_cols
            ]
        )
        raised = model.predict_quantiles(bumped)["pred_p50"].to_numpy().astype(np.float64)
    except (DataContractError, KeyError):
        return 0
    return int(np.sum(raised < base - 1e-9))


def _peak_timing_error(
    eval_df: pl.DataFrame,
    p50: np.ndarray,
    *,
    entity_col: str,
    week_col: str,
    target_col: str,
) -> float:
    """Erro absoluto médio (em semanas) entre o pico observado e o pico previsto."""
    frame = (
        eval_df.select(
            [
                pl.col(entity_col),
                pl.col(week_col),
                pl.col(target_col),
            ]
        )
        .with_columns(
            pl.Series("_p50", p50),
            pl.col(target_col).alias("_obs"),
        )
        .sort([entity_col, week_col])
    )
    errors: list[float] = []
    for _, group in frame.group_by(entity_col, maintain_order=True):
        if group.height == 0:
            continue
        obs_idx = group["_obs"].arg_max()
        pred_idx = group["_p50"].arg_max()
        if obs_idx is None or pred_idx is None:
            continue
        obs_week = float(group[week_col][int(obs_idx)])
        pred_week = float(group[week_col][int(pred_idx)])
        errors.append(abs(obs_week - pred_week))
    return float(np.mean(errors)) if errors else 0.0


def _tidy_predictions(
    eval_df: pl.DataFrame,
    preds: pl.DataFrame,
    *,
    model_name: str,
    entity_col: str,
    target_col: str,
) -> pl.DataFrame:
    return eval_df.select(
        [
            pl.col(entity_col).alias("entity"),
            pl.col("ano_epi").alias("origin_year"),
            pl.col("semana_epi").alias("origin_week"),
            pl.col("target_ano_epi").alias("target_year"),
            pl.col("target_semana_epi").alias("target_week"),
            pl.col(target_col).alias("observed"),
        ]
    ).with_columns(
        pl.lit(model_name).alias("model"),
        preds["pred_p10"],
        preds["pred_p50"],
        preds["pred_p90"],
        preds["pred_p95"],
    )


def _region_comparison(
    eval_df: pl.DataFrame,
    preds: pl.DataFrame,
    *,
    model_name: str,
    entity_col: str,
    target_col: str,
    week_col: str,
) -> pl.DataFrame:
    frame = eval_df.select(
        [
            pl.col(entity_col).alias("entity"),
            pl.col(week_col).alias("week"),
            pl.col(target_col),
        ]
    ).with_columns(
        pl.col(target_col).alias("observed"),
        pl.Series("pred_p50", preds["pred_p50"].to_numpy()),
    )
    table = (
        frame.group_by("entity")
        .agg(
            pl.len().alias("n_obs"),
            pl.col("observed").mean().alias("mean_observed"),
            pl.col("pred_p50").mean().alias("mean_predicted"),
            (pl.col("pred_p50") - pl.col("observed")).mean().alias("bias"),
            (pl.col("pred_p50") - pl.col("observed")).abs().mean().alias("mae"),
            pl.col("observed").max().alias("peak_observed"),
            pl.col("pred_p50").max().alias("peak_predicted"),
        )
        .with_columns(pl.lit(model_name).alias("model"))
        .sort("entity")
    )
    # LGPD: regiões com menos de 5 semanas não entram na tabela publicada.
    return table.filter(pl.col("n_obs") >= _MIN_ROWS_FOR_REGION_TABLE)


#: Piso pré-registrado de habilidade sobre a mudança para reivindicar "previsão".
MIN_DELTA_R2: float = 0.20


def delta_skill(
    y_origin: Any, observed: Any, prediction: Any
) -> tuple[float, float]:
    """Habilidade sobre a mudança: R² do delta (vs. "não mudar") e acerto de sinal.

    `delta_r2 = 1 - SSE(d_real - d_pred) / SSE(d_real)`, com `d = valor - y_origin`.
    O denominador é exatamente a persistência: 0 = nenhuma habilidade em prever a
    mudança; 1 = previsão perfeita; negativo = pior que não prever.
    """
    y0 = np.asarray(y_origin, dtype=np.float64)
    obs = np.asarray(observed, dtype=np.float64)
    pred = np.asarray(prediction, dtype=np.float64)
    d_real = obs - y0
    d_pred = pred - y0
    sst = float(np.sum(d_real**2))
    delta_r2 = float("nan") if sst <= 0.0 else 1.0 - float(np.sum((d_real - d_pred) ** 2)) / sst
    mask = np.abs(d_real) > 1e-9
    sign_hit = (
        float(np.mean(np.sign(d_pred[mask]) == np.sign(d_real[mask])))
        if bool(mask.any())
        else float("nan")
    )
    return delta_r2, sign_hit


def _surge_calibration_metrics(
    eval_df: pl.DataFrame,
    preds: pl.DataFrame,
    *,
    target_col: str = "target_y",
    baseline_col: str = "y_roll12",
) -> tuple[float | None, float | None]:
    """Calcula ECE binário de surto e especificidade no interior sem constantes fictícias."""
    if baseline_col not in eval_df.columns or eval_df.is_empty():
        return None, None
    y_true = eval_df[target_col].to_numpy().astype(np.float64)
    base = eval_df[baseline_col].to_numpy().astype(np.float64)
    valid_pos = y_true > 1e-9
    y_surge = np.where(
        valid_pos & np.where(base > 1e-9, y_true >= 1.10 * base, y_true >= 1.0),
        1.0,
        0.0,
    )
    surge_thr = 1.10 * np.maximum(base, 1e-6)
    p_surge = estimate_surge_probability_from_quantiles(preds, surge_thr, baseline=base)
    ece_val = expected_calibration_error(y_surge, p_surge, n_bins=8)

    interior_spec: float | None = None
    if "porte_regional" in eval_df.columns:
        porte = eval_df["porte_regional"].cast(pl.String).to_numpy()
        int_neg = (porte == "interior") & (y_surge == 0.0)
        if bool(np.any(int_neg)):
            interior_spec = float(np.mean(p_surge[int_neg] < 0.50))
    return interior_spec, ece_val


def _metric_row(
    *,
    spec: CandidateSpec,
    metrics: dict[str, Any],
    pct: dict[str, float],
    peak_error: float,
    xcorr_lag: float,
    monotonic_violations: int,
    fit_seconds: float,
    predict_seconds: float,
    n_obs: int,
    delta_r2: float = float("nan"),
    sign_hit: float = float("nan"),
    interior_specificity: float | None = None,
    ece: float | None = None,
) -> dict[str, object]:
    return {
        "candidate": spec.name,
        "family": spec.family,
        "status": "ok",
        "is_champion": spec.is_champion,
        "mae_p50": float(metrics["mae_p50"]),
        "mae_persistencia": float(metrics["mae_persistencia"]),
        "mae_sazonal": float(metrics["mae_sazonal"]),
        "mase_vs_pers": float(metrics["mase_vs_pers"]),
        "mase_ci95_low": float(metrics["mase_ci95_low"]),
        "mase_ci95_high": float(metrics["mase_ci95_high"]),
        "mase_vs_saz": float(metrics["mase_vs_saz"]),
        "pinball_p10": float(metrics.get("pinball_p10", float("nan"))),
        "pinball_p50": float(metrics["pinball_p50"]),
        "pinball_p90": float(metrics["pinball_p90"]),
        "pinball_p95": float(metrics["pinball_p95"]),
        "cobertura_p10_p90": float(metrics["cobertura_p10_p90"]),
        "peak_timing_error_weeks": peak_error,
        "xcorr_lag": xcorr_lag,
        "monotonic_violations": monotonic_violations,
        "interior_specificity": interior_specificity,
        "ece": ece,
        "wmape": pct["wmape"],
        "erro_pct_mediana": pct["erro_pct_mediana"],
        "erro_pct_p90": pct["erro_pct_p90"],
        "subestimacao_pct": pct["subestimacao_pct"],
        "erro_pct_evento": pct["erro_pct_evento"],
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
        "n_obs": n_obs,
        "delta_r2": delta_r2,
        "sign_hit": sign_hit,
    }


def run_benchmark(
    splits: ModelingSplits,
    *,
    run_id: str,
    candidates: str | Sequence[str] = "all",
    n_boot: int = 200,
    seed: int = 42,
    include_ratchet: bool = True,
) -> BenchmarkResult:
    """Treina, avalia e compara todos os candidatos selecionados."""
    specs = resolve_selection(candidates)
    if splits.eval_df.height == 0:
        raise DataContractError("Conjunto de avaliação vazio; benchmark abortado.")

    metric_rows: list[dict[str, Any]] = []
    prediction_frames: list[pl.DataFrame] = []
    comparison_frames: list[pl.DataFrame] = []
    notes: list[str] = []

    for spec in specs:
        if not spec.available:
            metric_rows.append(
                {
                    "candidate": spec.name,
                    "family": spec.family,
                    "status": "unavailable",
                    "error": f"extras ausentes: {', '.join(spec.requires)}",
                    "is_champion": spec.is_champion,
                }
            )
            continue
        try:
            import time

            t0 = time.perf_counter()
            model = _fit_one(spec, splits, seed=seed)
            fit_seconds = time.perf_counter() - t0
            t1 = time.perf_counter()
            if spec.online and hasattr(model, "predict_quantiles_online"):
                preds = model.predict_quantiles_online(
                    splits.eval_df,
                    target_col="target_y",
                    year_col="target_ano_epi",
                    week_col="target_semana_epi",
                )
            else:
                preds = model.predict_quantiles(splits.eval_df)
            predict_seconds = time.perf_counter() - t1
            if preds.height != splits.eval_df.height:
                raise DataContractError(
                    f"{spec.name}: {preds.height} previsões para {splits.eval_df.height} linhas."
                )
            scored = splits.eval_df.with_columns(
                pl.Series("pred_p10", preds["pred_p10"].to_numpy()),
                pl.Series("pred_p50", preds["pred_p50"].to_numpy()),
                pl.Series("pred_p90", preds["pred_p90"].to_numpy()),
                pl.Series("pred_p95", preds["pred_p95"].to_numpy()),
            )
            cluster_col = (
                "bacia_id" if "bacia_id" in splits.eval_df.columns else splits.entity_col
            )
            metrics = evaluate_probabilistic_predictions(
                splits.eval_df,
                preds,
                model_name=spec.name,
                block_col=cluster_col,
                n_boot=n_boot,
                seed=seed,
            )
            metrics["pinball_p10"] = pinball_loss(
                splits.eval_df["target_y"].to_numpy(),
                preds["pred_p10"].to_numpy(),
                alpha=0.10,
            )
            p50_arr = preds["pred_p50"].to_numpy().astype(np.float64)
            peak_error = _peak_timing_error(
                splits.eval_df,
                p50_arr,
                entity_col=splits.entity_col,
                week_col="target_semana_epi",
                target_col="target_y",
            )
            xcorr_lag = compute_xcorr_lag(
                splits.eval_df,
                p50_arr,
                entity_col=splits.entity_col,
                week_col="target_semana_epi",
                target_col="target_y",
            )
            monotonic_violations = _count_shock_response_violations(
                model, splits.eval_df, feature_cols=splits.feature_cols
            )
            interior_spec, ece_val = _surge_calibration_metrics(splits.eval_df, preds)
            event_mask = (
                splits.eval_df[_SHOCK_COL].fill_null(0.0).to_numpy() >= 0.5
                if _SHOCK_COL in splits.eval_df.columns
                else None
            )
            delta_r2, sign_hit = delta_skill(
                splits.eval_df["y_origin"].to_numpy(),
                splits.eval_df["target_y"].to_numpy(),
                preds["pred_p50"].to_numpy(),
            )
            pct = percentage_error_summary(
                splits.eval_df["target_y"].to_numpy(),
                preds["pred_p50"].to_numpy(),
                event_mask=event_mask,
            )
            metric_rows.append(
                _metric_row(
                    spec=spec,
                    metrics=metrics,
                    pct=pct,
                    peak_error=peak_error,
                    xcorr_lag=xcorr_lag,
                    monotonic_violations=monotonic_violations,
                    fit_seconds=fit_seconds,
                    predict_seconds=predict_seconds,
                    n_obs=scored.height,
                    delta_r2=delta_r2,
                    sign_hit=sign_hit,
                    interior_specificity=interior_spec,
                    ece=ece_val,
                )
            )
            prediction_frames.append(
                _tidy_predictions(
                    splits.eval_df,
                    preds,
                    model_name=spec.name,
                    entity_col=splits.entity_col,
                    target_col="target_y",
                )
            )
            comparison_frames.append(
                _region_comparison(
                    splits.eval_df,
                    preds,
                    model_name=spec.name,
                    entity_col=splits.entity_col,
                    target_col="target_y",
                    week_col="target_semana_epi",
                )
            )
        except Exception as exc:
            metric_rows.append(
                {
                    "candidate": spec.name,
                    "family": spec.family,
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                    "is_champion": spec.is_champion,
                }
            )

    metrics_df = pl.DataFrame(metric_rows, infer_schema_length=None)
    predictions = (
        pl.concat(prediction_frames, how="diagonal_relaxed")
        if prediction_frames
        else pl.DataFrame()
    )
    comparison = (
        pl.concat(comparison_frames, how="diagonal_relaxed")
        if comparison_frames
        else pl.DataFrame()
    )
    decisions = (
        _evaluate_decisions(metrics_df)
        if include_ratchet
        else pl.DataFrame(schema={"candidate": pl.String, "decision": pl.String})
    )

    if metrics_df.filter(pl.col("status") == "ok").height == 0:
        raise DataContractError("Nenhum candidato concluiu o benchmark.")
    if include_ratchet and decisions.height == 0:
        notes.append(
            f"Campeão '{champion_spec().name}' não incluído na seleção; catraca omitida."
        )
    if "mae_sazonal" in metrics_df.columns:
        seasonal = metrics_df["mae_sazonal"]
        all_missing = seasonal.null_count() == seasonal.len() or bool(
            seasonal.is_nan().fill_null(True).all()
        )
        if all_missing:
            notes.append("Sazonal-ingênuo indisponível no painel (lag 52 incompleto).")

    return BenchmarkResult(
        run_id=run_id,
        target_key=splits.target_key,
        target_col=splits.target_col,
        eval_year=splits.eval_year,
        predictions=predictions,
        metrics=metrics_df,
        comparison=comparison,
        decisions=decisions,
        eligibility=summarize_eligibility(metrics_df),
        candidates=tuple(spec.name for spec in specs),
        notes=tuple(notes),
    )


def summarize_eligibility(
    metrics_df: pl.DataFrame,
    *,
    min_coverage: float = 0.80,
    max_violations: int = 0,
    min_delta_r2: float = MIN_DELTA_R2,
) -> pl.DataFrame:
    """Modelos que satisfazem os pisos duros de cobertura e monotonicidade.

    A catraca promove apenas com ganho de MASE; esta tabela responde a outra
    pergunta: *quem é confiável para uso*, independentemente de ganhar a corrida
    de acurácia.
    """
    ok = metrics_df.filter(pl.col("status") == "ok")
    for optional in ("delta_r2", "sign_hit"):
        if optional not in ok.columns:
            ok = ok.with_columns(pl.lit(None, dtype=pl.Float64).alias(optional))
    if ok.height == 0:
        return pl.DataFrame(
            schema={
                "candidate": pl.String,
                "mase_vs_pers": pl.Float64,
                "cobertura_p10_p90": pl.Float64,
                "monotonic_violations": pl.Int64,
                "delta_r2": pl.Float64,
                "sign_hit": pl.Float64,
                "eligible": pl.Boolean,
                "predictive_skill": pl.Boolean,
            }
        )
    return (
        ok.select(
            [
                "candidate",
                "mase_vs_pers",
                "cobertura_p10_p90",
                "monotonic_violations",
                "delta_r2",
                "sign_hit",
            ]
        )
        .with_columns(
            (
                (pl.col("cobertura_p10_p90") >= min_coverage)
                & (pl.col("monotonic_violations") <= max_violations)
            ).alias("eligible"),
            (pl.col("delta_r2") >= min_delta_r2).fill_null(False).alias("predictive_skill"),
        )
        .sort(["eligible", "mase_vs_pers"], descending=[True, False])
    )


def _scorecard_from_row(row: dict[str, Any], *, prefix: str) -> ModelScorecard:
    raw_spec = row.get("interior_specificity")
    raw_ece = row.get("ece")
    interior_spec = (
        float(raw_spec) if raw_spec is not None and np.isfinite(float(raw_spec)) else None
    )
    ece_val = float(raw_ece) if raw_ece is not None and np.isfinite(float(raw_ece)) else None
    return ModelScorecard(
        run_id=str(row["candidate"]),
        model_name=f"{prefix}:{row['candidate']}",
        mase=float(row["mase_vs_pers"]),
        pinball_p95=float(row["pinball_p95"]),
        coverage_p90=float(row["cobertura_p10_p90"]),
        peak_timing_error_weeks=float(row["peak_timing_error_weeks"]),
        interior_specificity=interior_spec,
        ece=ece_val,
        monotonic_violations=int(row.get("monotonic_violations") or 0),
    )


def _evaluate_decisions(
    metrics_df: pl.DataFrame, *, min_delta_r2: float = MIN_DELTA_R2
) -> pl.DataFrame:
    """Compara cada candidato contra o campeão registrado (catraca quantílica).

    Gate secundário: um challenger que vence no MASE mas tem `delta_r2` abaixo do
    piso — e não melhor que o campeão — não é promovido; o ganho vem da âncora,
    não de previsão da mudança.
    """
    champion_name = champion_spec().name
    ok = metrics_df.filter(pl.col("status") == "ok").to_dicts()
    champion_row = next((row for row in ok if row["candidate"] == champion_name), None)
    if champion_row is None:
        return pl.DataFrame(
            schema={
                "candidate": pl.String,
                "champion": pl.String,
                "decision": pl.String,
                "summary": pl.String,
            }
        )

    criteria = RatchetCriteria(
        min_coverage_p90=0.80,
        min_interior_specificity=0.0,
        max_monotonic_violations=0,
    )
    ratchet = ChampionChallengerRatchet(criteria)
    champion = _scorecard_from_row(champion_row, prefix="champion")
    champion_delta = float(champion_row.get("delta_r2") or float("nan"))
    rows: list[dict[str, Any]] = []
    for row in ok:
        if row["candidate"] == champion_name:
            continue
        evaluation: RatchetEvaluation = ratchet.evaluate(
            champion=champion,
            challenger=_scorecard_from_row(row, prefix="challenger"),
        )
        decision = evaluation.decision
        summary = evaluation.summary
        challenger_delta = float(row.get("delta_r2") or float("nan"))
        if (
            decision == "PROMOTE"
            and np.isfinite(challenger_delta)
            and challenger_delta < min_delta_r2
            and (not np.isfinite(champion_delta) or challenger_delta <= champion_delta)
        ):
            decision = "REJECT"
            summary = (
                f"{summary} Gate delta_r2: {challenger_delta:.3f} < piso {min_delta_r2:.2f} "
                "e não supera o campeão; ganho de MASE vem da âncora, não da mudança."
            )
        rows.append(
            {
                "candidate": row["candidate"],
                "champion": champion_name,
                "decision": decision,
                "delta_r2": challenger_delta,
                "champion_delta_r2": champion_delta,
                "summary": summary,
            }
        )
    return pl.DataFrame(rows, infer_schema_length=None)
