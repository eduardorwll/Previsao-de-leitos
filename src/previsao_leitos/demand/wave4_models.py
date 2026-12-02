"""Modelos e calibradores da Onda 4 — Feature F56 (H9, H10, H11 e H13).

Implementa:
- `H9` (`OnlineDriftAgACIForecaster`): correção online causal de deriva de nível em `P50`
  usando média móvel de resíduos observáveis na origem (`lag >= horizon_weeks`) + `AgACI`;
- `H10` (`attach_queue_and_headroom_features`): *features* causais de giro hospitalar /
  desequilíbrio de fila de Little (`adm * LOS_train - occ`) e folga suplementar `CNES_EXIST`;
- `H11` (`UtilMondrianAgACICalibrator`): calibração conformal Mondrian universal por regime
  de utilização na origem (`low < 0.70`, `nominal 0.70..1.05`, `overflow > 1.05`);
- `H13` (`ConvexMonotonicBlendForecaster`): combinação convexa exatamente monotônica
  (`ADR-0001`) entre `QuantileGBDTForecaster` e `ConstrainedMonotonicRidgeForecaster` + `AgACI`.

Fronteira obrigatória: Not for patient care or live clinical use.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl

from previsao_leitos.demand.adaptive_conformal import AgACIConformalCalibrator
from previsao_leitos.demand.models import QuantileGBDTForecaster
from previsao_leitos.demand.quantiles import (
    MONOTONE_POSITIVE_PREFIXES,
    DemandForecaster,
    enforce_non_crossing_non_negative,
    entity_col,
)
from previsao_leitos.demand.wave2_models import ConstrainedMonotonicRidgeForecaster
from previsao_leitos.domain import DataContractError, SplitPolicy

LITTLE_FEATURE_COLS: tuple[str, ...] = (
    "origin_turnover_ratio",
    "little_queue_imbalance",
)
HEADROOM_FEATURE_COLS: tuple[str, ...] = (
    "origin_sus_utilization",
    "supplementary_cnes_headroom",
)
QUEUE_HEADROOM_FEATURE_COLS: tuple[str, ...] = (
    *LITTLE_FEATURE_COLS,
    *HEADROOM_FEATURE_COLS,
)

_TARGET_ADM_CAP_MAP: dict[str, tuple[str, str, str, str | None, float]] = {
    "uti_adulto": (
        "uti_adulto_diarias",
        "uti_adulto_internacoes",
        "cnes_uti_sus_leitos",
        "cnes_uti_exist_leitos",
        7.0,
    ),
    "uti_total": (
        "diarias_uti_total_ativas",
        "uti_adulto_internacoes",
        "cnes_uti_sus_leitos",
        "cnes_uti_exist_leitos",
        7.0,
    ),
    "clinico": (
        "clinico_pacientes_dia",
        "clinico_internacoes",
        "cnes_total_sus_leitos",
        None,
        7.0,
    ),
    "respiratorio": (
        "respiratorio_pacientes_dia",
        "respiratorio_internacoes",
        "cnes_total_sus_leitos",
        None,
        7.0,
    ),
}


def attach_queue_and_headroom_features(
    panel: pl.DataFrame,
    *,
    target: str,
    train_end_year: int,
    include_little: bool = True,
    include_headroom: bool = True,
    holdout_year: int = SplitPolicy().holdout_year,
) -> tuple[pl.DataFrame, tuple[str, ...]]:
    """H10: adiciona features causais de giro (Little) e folga CNES sem mudar capacidade_sem."""
    if train_end_year >= holdout_year:
        raise DataContractError(
            f"Holdout {holdout_year} lacrado: train_end_year={train_end_year} proibido."
        )
    if target not in _TARGET_ADM_CAP_MAP:
        raise DataContractError(
            f"Alvo desconhecido em attach_queue_and_headroom_features: {target!r}"
        )
    if int(panel["ano_epi"].max()) >= holdout_year:  # type: ignore[arg-type]
        raise DataContractError(f"Painel contém ano >= holdout_year ({holdout_year}).")

    occ_col, adm_col, cap_sus_col, cap_exist_col, scale = _TARGET_ADM_CAP_MAP[target]
    ent = entity_col(panel)

    # Congela LOS médio regional exclusivamente sobre a janela de treino (<= train_end_year)
    train = panel.filter(pl.col("ano_epi") <= train_end_year)
    if train.is_empty():
        raise DataContractError(f"Janela de treino vazia para train_end_year={train_end_year}.")

    glob_occ = float(train[occ_col].cast(pl.Float64).fill_null(0.0).sum())
    glob_adm = max(1.0, float(train[adm_col].cast(pl.Float64).fill_null(0.0).sum()))
    glob_los = glob_occ / glob_adm

    los_by_ent = (
        train.group_by(ent)
        .agg(
            [
                pl.col(occ_col).cast(pl.Float64).fill_null(0.0).sum().alias("_s_occ"),
                pl.col(adm_col).cast(pl.Float64).fill_null(0.0).sum().alias("_s_adm"),
            ]
        )
        .with_columns(
            pl.when(pl.col("_s_adm") > 0.0)
            .then(pl.col("_s_occ") / pl.col("_s_adm"))
            .otherwise(pl.lit(glob_los))
            .alias("_los_train")
        )
        .select([ent, "_los_train"])
    )

    out = panel.join(los_by_ent, on=ent, how="left").with_columns(
        pl.col("_los_train").fill_null(glob_los)
    )
    occ_e = pl.col(occ_col).cast(pl.Float64).fill_null(0.0)
    adm_e = pl.col(adm_col).cast(pl.Float64).fill_null(0.0)
    sus_e = pl.col(cap_sus_col).cast(pl.Float64).fill_null(0.0).clip(lower_bound=1.0)
    cap_sem_e = (sus_e * scale).clip(lower_bound=1.0)

    added: list[str] = []
    exprs: list[pl.Expr] = []
    if include_little:
        exprs.extend(
            [
                (adm_e / (occ_e + 1.0)).alias("origin_turnover_ratio"),
                ((adm_e * pl.col("_los_train") - occ_e) / cap_sem_e).alias(
                    "little_queue_imbalance"
                ),
            ]
        )
        added.extend(LITTLE_FEATURE_COLS)

    if include_headroom:
        exprs.append(((occ_e / scale) / sus_e).alias("origin_sus_utilization"))
        if cap_exist_col is not None and cap_exist_col in out.columns:
            exist_e = pl.col(cap_exist_col).cast(pl.Float64).fill_null(0.0)
            exprs.append(
                ((exist_e - (occ_e / scale)).clip(lower_bound=0.0) / sus_e).alias(
                    "supplementary_cnes_headroom"
                )
            )
        else:
            exprs.append(pl.lit(0.0).alias("supplementary_cnes_headroom"))
        added.extend(HEADROOM_FEATURE_COLS)

    out = out.with_columns(exprs).drop("_los_train")
    return out, tuple(added)


_DEFAULT_THETA_GRID: tuple[float, ...] = tuple(round(0.05 * idx, 2) for idx in range(17))
_DEFAULT_WEIGHT_GRID: tuple[float, ...] = tuple(round(0.05 * idx, 2) for idx in range(21))
UTIL_REGIME_LABELS: tuple[str, ...] = ("low", "nominal", "overflow")


def _time_key(year: int, week: int) -> int:
    return int(year) * 53 + int(week)


class OnlineDriftAgACIForecaster:
    """H9: GBDT monotônico + rastreador causal online de deriva em P50 + AgACI."""

    def __init__(
        self,
        *,
        horizon_weeks: int = 2,
        candidate_windows: Sequence[int] = (4, 8),
        theta_grid: Sequence[float] = _DEFAULT_THETA_GRID,
        max_iter: int = 120,
        max_depth: int = 5,
        random_state: int = 42,
    ) -> None:
        self._horizon = int(horizon_weeks)
        self._windows = tuple(int(w) for w in candidate_windows)
        self._theta_grid = tuple(float(t) for t in theta_grid)
        self._base = QuantileGBDTForecaster(
            monotone_positive_prefixes=MONOTONE_POSITIVE_PREFIXES,
            monotone_negative_prefixes=("frac_floresta",),
            max_iter=max_iter,
            max_depth=max_depth,
            random_state=random_state,
        )
        self._agaci = AgACIConformalCalibrator(
            base_model=self._base, feedback_lag_weeks=self._horizon
        )
        self._best_window: int = 4
        self._best_theta: float = 0.0
        self._cal_tail_errors: dict[str, list[tuple[int, float]]] = {}
        self._fitted: bool = False

    @property
    def model_name(self) -> str:
        return "gbdt_drift_agaci"

    @property
    def drift_params(self) -> tuple[int, float]:
        return self._best_window, self._best_theta

    def fit(
        self, train_df: pl.DataFrame, feature_cols: Sequence[str]
    ) -> OnlineDriftAgACIForecaster:
        self._base.fit(train_df, feature_cols)
        self._fitted = True
        return self

    def _compute_causal_drift_series(
        self,
        df: pl.DataFrame,
        raw_p50: np.ndarray,
        *,
        window: int,
        seed_history: dict[str, list[tuple[int, float]]] | None = None,
        target_col: str = "target_y",
        year_col: str = "target_ano_epi",
        week_col: str = "target_semana_epi",
    ) -> tuple[np.ndarray, dict[str, list[tuple[int, float]]]]:
        ent = entity_col(df)
        ents = [str(e) for e in df[ent].to_list()]
        yrs = [int(y) for y in df[year_col].to_list()]
        wks = [int(w) for w in df[week_col].to_list()]
        has_target = target_col in df.columns
        y_vals = (
            df[target_col].to_numpy().astype(np.float64)
            if has_target
            else np.full(df.height, np.nan)
        )

        hist: dict[str, list[tuple[int, float]]] = {
            k: list(v) for k, v in (seed_history or {}).items()
        }
        order = sorted(range(df.height), key=lambda i: (_time_key(yrs[i], wks[i]), ents[i]))
        drift = np.zeros(df.height, dtype=np.float64)

        for idx in order:
            e_name = ents[idx]
            tk = _time_key(yrs[idx], wks[idx])
            cutoff = tk - self._horizon
            past = [err for t_old, err in hist.get(e_name, []) if t_old <= cutoff]
            if past:
                drift[idx] = float(np.mean(past[-window:]))
            if has_target and np.isfinite(y_vals[idx]):
                hist.setdefault(e_name, []).append((tk, float(y_vals[idx] - raw_p50[idx])))
        return drift, hist

    def fit_calibration(
        self,
        *,
        cal_df: pl.DataFrame,
        target_col: str = "target_y",
        year_col: str = "target_ano_epi",
        week_col: str = "target_semana_epi",
    ) -> OnlineDriftAgACIForecaster:
        if not self._fitted:
            raise DataContractError("OnlineDriftAgACIForecaster.fit() deve ser chamado antes.")
        raw = self._base.predict_quantiles(cal_df)
        raw_p50 = raw["pred_p50"].to_numpy().astype(np.float64)
        y_cal = cal_df[target_col].to_numpy().astype(np.float64)

        best_loss = float("inf")
        best_w = self._windows[0]
        best_theta = 0.0
        best_hist: dict[str, list[tuple[int, float]]] = {}

        for win in self._windows:
            drift_vec, hist = self._compute_causal_drift_series(
                cal_df,
                raw_p50,
                window=win,
                target_col=target_col,
                year_col=year_col,
                week_col=week_col,
            )
            for theta in self._theta_grid:
                pred = np.maximum(0.0, raw_p50 + theta * drift_vec)
                loss = float(np.mean(np.abs(y_cal - pred))) + 1e-4 * (theta**2)
                if loss < best_loss:
                    best_loss = loss
                    best_w = win
                    best_theta = theta
                    best_hist = hist

        self._best_window = best_w
        self._best_theta = best_theta
        self._cal_tail_errors = best_hist
        self._agaci.fit_calibration(
            cal_df=cal_df, target_col=target_col, year_col=year_col, week_col=week_col
        )
        return self

    def predict_quantiles(self, df: pl.DataFrame) -> pl.DataFrame:
        """Predição estática (sem ler target_y): preserva monotonicidade exata ADR-0001."""
        return self._agaci.predict_quantiles(df)

    def predict_quantiles_online(
        self,
        eval_df: pl.DataFrame,
        *,
        target_col: str = "target_y",
        year_col: str = "target_ano_epi",
        week_col: str = "target_semana_epi",
    ) -> pl.DataFrame:
        """Predição online estritamente causal (lag >= horizon_weeks) em P50 + AgACI."""
        raw = self._base.predict_quantiles(eval_df)
        raw_p50 = raw["pred_p50"].to_numpy().astype(np.float64)
        drift_vec, _ = self._compute_causal_drift_series(
            eval_df,
            raw_p50,
            window=self._best_window,
            seed_history=self._cal_tail_errors,
            target_col=target_col,
            year_col=year_col,
            week_col=week_col,
        )
        agaci_preds = self._agaci.predict_quantiles_online(
            eval_df, target_col=target_col, year_col=year_col, week_col=week_col
        )
        shift = self._best_theta * drift_vec
        p10 = agaci_preds["pred_p10"].to_numpy().astype(np.float64) + shift
        p50 = agaci_preds["pred_p50"].to_numpy().astype(np.float64) + shift
        p90 = agaci_preds["pred_p90"].to_numpy().astype(np.float64) + shift
        p95 = agaci_preds["pred_p95"].to_numpy().astype(np.float64) + shift
        return enforce_non_crossing_non_negative(p10, p50, p90, p95)


def classify_origin_utilization_regime(df: pl.DataFrame) -> list[str]:
    """Classifica cada linha em regime ex-ante de utilização SUS na origem (`t_0`)."""
    y0 = df["y_origin"].to_numpy().astype(np.float64)
    if "capacidade_sem" in df.columns:
        cap = np.maximum(1.0, df["capacidade_sem"].to_numpy().astype(np.float64))
    else:
        cap = np.maximum(1.0, df["y_roll12"].to_numpy().astype(np.float64))
    util = y0 / cap
    out: list[str] = []
    for u in util:
        if u < 0.70:
            out.append("low")
        elif u <= 1.05:
            out.append("nominal")
        else:
            out.append("overflow")
    return out


_utilization_regime = classify_origin_utilization_regime


class UtilMondrianAgACICalibrator:
    """H11: Calibração conformal Mondrian universal por regime de utilização na origem."""

    def __init__(
        self,
        *,
        base_model: DemandForecaster | None = None,
        target_coverage: float = 0.80,
        shrinkage_n: float = 30.0,
        horizon_weeks: int = 2,
        random_state: int = 42,
    ) -> None:
        self._base: DemandForecaster = base_model or QuantileGBDTForecaster(
            monotone_positive_prefixes=MONOTONE_POSITIVE_PREFIXES,
            monotone_negative_prefixes=("frac_floresta",),
            max_iter=120,
            max_depth=5,
            random_state=random_state,
        )
        self._agaci = AgACIConformalCalibrator(
            base_model=self._base, feedback_lag_weeks=horizon_weeks
        )
        self._target_cov = float(target_coverage)
        self._shrinkage_n = float(shrinkage_n)
        self._scales: dict[str, float] = {"low": 1.0, "nominal": 1.0, "overflow": 1.0}

    @property
    def model_name(self) -> str:
        return "gbdt_util_mondrian"

    @property
    def regime_scales(self) -> dict[str, float]:
        return dict(self._scales)

    def fit(
        self, train_df: pl.DataFrame, feature_cols: Sequence[str]
    ) -> UtilMondrianAgACICalibrator:
        self._base.fit(train_df, feature_cols)
        return self

    def fit_calibration(
        self,
        *,
        cal_df: pl.DataFrame,
        target_col: str = "target_y",
        year_col: str = "target_ano_epi",
        week_col: str = "target_semana_epi",
    ) -> UtilMondrianAgACICalibrator:
        self._agaci.fit_calibration(
            cal_df=cal_df, target_col=target_col, year_col=year_col, week_col=week_col
        )
        cal_preds = self._agaci.predict_quantiles(cal_df)
        y = cal_df[target_col].to_numpy().astype(np.float64)
        p10 = cal_preds["pred_p10"].to_numpy().astype(np.float64)
        p50 = cal_preds["pred_p50"].to_numpy().astype(np.float64)
        p90 = cal_preds["pred_p90"].to_numpy().astype(np.float64)
        half = np.maximum(0.5 * (p90 - p10), 1e-6)
        rel_err = np.abs(y - p50) / half
        regimes = _utilization_regime(cal_df)

        n_all = len(rel_err)
        q_glob = min(1.0, float(np.ceil((n_all + 1) * self._target_cov) / max(1, n_all)))
        s_glob = float(np.clip(np.quantile(rel_err, q_glob), 0.85, 2.0))

        new_scales: dict[str, float] = {}
        for reg in ("low", "nominal", "overflow"):
            idx = np.array([r == reg for r in regimes], dtype=bool)
            n_g = int(np.sum(idx))
            if n_g == 0:
                new_scales[reg] = s_glob
                continue
            q_g = min(1.0, float(np.ceil((n_g + 1) * self._target_cov) / n_g))
            s_raw = float(np.clip(np.quantile(rel_err[idx], q_g), 0.85, 2.0))
            new_scales[reg] = (n_g * s_raw + self._shrinkage_n * s_glob) / (
                n_g + self._shrinkage_n
            )
        self._scales = new_scales
        return self

    def _apply_regime_scales(self, df: pl.DataFrame, preds: pl.DataFrame) -> pl.DataFrame:
        regimes = _utilization_regime(df)
        s_vec = np.array([self._scales.get(r, 1.0) for r in regimes], dtype=np.float64)
        p10 = preds["pred_p10"].to_numpy().astype(np.float64)
        p50 = preds["pred_p50"].to_numpy().astype(np.float64)
        p90 = preds["pred_p90"].to_numpy().astype(np.float64)
        p95 = preds["pred_p95"].to_numpy().astype(np.float64)
        new_10 = p50 - s_vec * np.maximum(p50 - p10, 0.0)
        new_90 = p50 + s_vec * np.maximum(p90 - p50, 0.0)
        new_95 = p50 + s_vec * np.maximum(p95 - p50, 0.0)
        return enforce_non_crossing_non_negative(new_10, p50, new_90, new_95)

    def predict_quantiles(self, df: pl.DataFrame) -> pl.DataFrame:
        return self._apply_regime_scales(df, self._agaci.predict_quantiles(df))

    def predict_quantiles_online(
        self,
        eval_df: pl.DataFrame,
        *,
        target_col: str = "target_y",
        year_col: str = "target_ano_epi",
        week_col: str = "target_semana_epi",
    ) -> pl.DataFrame:
        online_preds = self._agaci.predict_quantiles_online(
            eval_df, target_col=target_col, year_col=year_col, week_col=week_col
        )
        return self._apply_regime_scales(eval_df, online_preds)


@dataclass
class _ConvexBlendBase:
    """Adaptador interno que expõe o blend convexo como DemandForecaster para o AgACI."""

    gbdt: QuantileGBDTForecaster
    ridge: ConstrainedMonotonicRidgeForecaster
    weight_gbdt: float = 0.5

    @property
    def model_name(self) -> str:
        return "convex_gbdt_ridge"

    def fit(self, train_df: pl.DataFrame, feature_cols: Sequence[str]) -> _ConvexBlendBase:
        self.gbdt.fit(train_df, feature_cols)
        self.ridge.fit(train_df, feature_cols)
        return self

    def predict_quantiles(self, df: pl.DataFrame) -> pl.DataFrame:
        pg = self.gbdt.predict_quantiles(df)
        pr = self.ridge.predict_quantiles(df)
        w = self.weight_gbdt
        q10 = w * pg["pred_p10"].to_numpy() + (1.0 - w) * pr["pred_p10"].to_numpy()
        q50 = w * pg["pred_p50"].to_numpy() + (1.0 - w) * pr["pred_p50"].to_numpy()
        q90 = w * pg["pred_p90"].to_numpy() + (1.0 - w) * pr["pred_p90"].to_numpy()
        q95 = w * pg["pred_p95"].to_numpy() + (1.0 - w) * pr["pred_p95"].to_numpy()
        return enforce_non_crossing_non_negative(q10, q50, q90, q95)


class ConvexMonotonicBlendForecaster:
    """H13: Blend convexo exatamente monotônico (`w*GBDT + (1-w)*RidgeMonotone`) + AgACI."""

    def __init__(
        self,
        *,
        weight_grid: Sequence[float] = _DEFAULT_WEIGHT_GRID,
        horizon_weeks: int = 2,
        max_iter: int = 120,
        max_depth: int = 5,
        ridge_alpha: float = 100.0,
        random_state: int = 42,
    ) -> None:
        self._grid = tuple(float(w) for w in weight_grid)
        gbdt = QuantileGBDTForecaster(
            monotone_positive_prefixes=MONOTONE_POSITIVE_PREFIXES,
            monotone_negative_prefixes=("frac_floresta",),
            max_iter=max_iter,
            max_depth=max_depth,
            random_state=random_state,
        )
        ridge = ConstrainedMonotonicRidgeForecaster(
            alpha=ridge_alpha,
            monotone_positive_prefixes=MONOTONE_POSITIVE_PREFIXES,
            monotone_negative_prefixes=("frac_floresta",),
        )
        self._blend = _ConvexBlendBase(gbdt=gbdt, ridge=ridge, weight_gbdt=0.5)
        self._agaci = AgACIConformalCalibrator(
            base_model=self._blend, feedback_lag_weeks=horizon_weeks
        )

    @property
    def model_name(self) -> str:
        return "convex_gbdt_ridge_agaci"

    @property
    def weight_gbdt(self) -> float:
        return self._blend.weight_gbdt

    def fit(
        self, train_df: pl.DataFrame, feature_cols: Sequence[str]
    ) -> ConvexMonotonicBlendForecaster:
        self._blend.fit(train_df, feature_cols)
        return self

    def fit_calibration(
        self,
        *,
        cal_df: pl.DataFrame,
        target_col: str = "target_y",
        year_col: str = "target_ano_epi",
        week_col: str = "target_semana_epi",
    ) -> ConvexMonotonicBlendForecaster:
        pg = self._blend.gbdt.predict_quantiles(cal_df)["pred_p50"].to_numpy().astype(np.float64)
        pr = self._blend.ridge.predict_quantiles(cal_df)["pred_p50"].to_numpy().astype(np.float64)
        y = cal_df[target_col].to_numpy().astype(np.float64)

        best_w = 0.5
        best_mae = float("inf")
        for w in self._grid:
            mae = float(np.mean(np.abs(y - (w * pg + (1.0 - w) * pr))))
            if mae < best_mae:
                best_mae = mae
                best_w = w
        self._blend.weight_gbdt = best_w
        self._agaci.fit_calibration(
            cal_df=cal_df, target_col=target_col, year_col=year_col, week_col=week_col
        )
        return self

    def predict_quantiles(self, df: pl.DataFrame) -> pl.DataFrame:
        return self._agaci.predict_quantiles(df)

    def predict_quantiles_online(
        self,
        eval_df: pl.DataFrame,
        *,
        target_col: str = "target_y",
        year_col: str = "target_ano_epi",
        week_col: str = "target_semana_epi",
    ) -> pl.DataFrame:
        return self._agaci.predict_quantiles_online(
            eval_df, target_col=target_col, year_col=year_col, week_col=week_col
        )


__all__ = [
    "HEADROOM_FEATURE_COLS",
    "LITTLE_FEATURE_COLS",
    "QUEUE_HEADROOM_FEATURE_COLS",
    "ConvexMonotonicBlendForecaster",
    "OnlineDriftAgACIForecaster",
    "UtilMondrianAgACICalibrator",
    "attach_queue_and_headroom_features",
]
