"""Modelos experimentais da Onda 2 (H4 e H5): Ridge monotônico e regime-switching causal.

- **H4 (`ConstrainedMonotonicRidgeForecaster`):** regressão Ridge linear sobre `target_delta`
  com restrição convexa exata de sinal (`w_j >= 0` para drivers hidrológicos/exposição e
  `w_j <= 0` para cobertura florestal), garantindo 0 violações monotônicas (ADR-0001).
- **H5 (`ChangePointStackedAgaciForecaster`):** detector causal online de mudança de regime
  (CUSUM/EWMA sobre inovações observáveis `<= t_0`) modulando continuamente o peso entre
  `QuantileGBDTForecaster` ancorado e `ExogenousDeltaForecaster`, com parâmetros congelados
  em `fit`/`fit_calibration` e intervalos online do `AgACIConformalCalibrator`.

Fronteira obrigatória: Not for patient care or live clinical use.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import polars as pl
from scipy.optimize import minimize

from previsao_leitos.demand.models import (
    QUANTILE_LEVELS,
    ExogenousDeltaForecaster,
    QuantileGBDTForecaster,
    _enforce_non_crossing_non_negative,
    _entity_col,
)
from previsao_leitos.domain import DataContractError

_DEFAULT_MONO_POS: tuple[str, ...] = (
    "chuva_sem_mm",
    "chuva_montante_multihop",
    "api_max_sem",
    "remanso_lagunar_idx",
    "exposicao_aterro_ativa",
    "prob_enchente_f03",
    "severidade_hidro_f03",
    "el_nino_intensity",
)


class ConstrainedMonotonicRidgeForecaster:
    """H4: Ridge linear global sobre `target_delta` com monotonicidade convexa exata (ADR-0001)."""

    def __init__(
        self,
        *,
        alpha: float = 100.0,
        monotone_positive_prefixes: Sequence[str] = _DEFAULT_MONO_POS,
        monotone_negative_prefixes: Sequence[str] = ("frac_floresta",),
    ) -> None:
        if alpha < 0.0:
            raise DataContractError(f"alpha deve ser >= 0 (recebido: {alpha}).")
        self._alpha = float(alpha)
        self._pos_prefixes = tuple(monotone_positive_prefixes)
        self._neg_prefixes = tuple(monotone_negative_prefixes)
        self._feature_cols: tuple[str, ...] = ()
        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None
        self._coef: np.ndarray | None = None
        self._res_quantiles: dict[float, float] = {}

    @property
    def model_name(self) -> str:
        return "ConstrainedMonotonicRidge (H4)"

    @property
    def coef_(self) -> np.ndarray:
        if self._coef is None:
            raise DataContractError("ConstrainedMonotonicRidgeForecaster não foi ajustado.")
        return self._coef.copy()

    def _build_bounds(self, feature_cols: Sequence[str]) -> list[tuple[float | None, float | None]]:
        bounds: list[tuple[float | None, float | None]] = [(None, None)]  # intercepto livre
        for col in feature_cols:
            if any(col.startswith(p) for p in self._pos_prefixes):
                bounds.append((0.0, None))
            elif any(col.startswith(p) for p in self._neg_prefixes):
                bounds.append((None, 0.0))
            else:
                bounds.append((None, None))
        return bounds

    def _extract_matrix(self, df: pl.DataFrame) -> np.ndarray:
        x = df.select(list(self._feature_cols)).to_numpy().astype(np.float64)
        if self._mean is not None:
            nan_mask = ~np.isfinite(x)
            if bool(nan_mask.any()):
                x = np.where(nan_mask, self._mean[None, :], x)
        return x

    def fit(
        self, train_df: pl.DataFrame, feature_cols: Sequence[str]
    ) -> ConstrainedMonotonicRidgeForecaster:
        if train_df.is_empty():
            raise DataContractError("train_df vazio em ConstrainedMonotonicRidgeForecaster.")
        self._feature_cols = tuple(feature_cols)
        x_raw = train_df.select(list(self._feature_cols)).to_numpy().astype(np.float64)
        means = np.nanmean(x_raw, axis=0)
        self._mean = np.where(np.isfinite(means), means, 0.0)
        x_tr = np.where(np.isfinite(x_raw), x_raw, self._mean[None, :])

        std = np.std(x_tr, axis=0)
        self._std = np.where(std < 1e-8, 1.0, std)
        z_tr = (x_tr - self._mean) / self._std
        a_tr = np.hstack([np.ones((z_tr.shape[0], 1), dtype=np.float64), z_tr])
        y_delta = train_df["target_delta"].to_numpy().astype(np.float64)

        n_obs = float(max(a_tr.shape[0], 1))
        ata = (a_tr.T @ a_tr) / n_obs
        aty = (a_tr.T @ y_delta) / n_obs
        pen = np.full(a_tr.shape[1], self._alpha / n_obs, dtype=np.float64)
        pen[0] = 0.0

        def _obj_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
            grad = (ata @ w - aty) + pen * w
            diff = a_tr @ w - y_delta
            loss = 0.5 * float(np.mean(diff**2)) + 0.5 * float(np.sum(pen * (w**2)))
            return loss, grad

        bounds = self._build_bounds(self._feature_cols)
        res = minimize(
            _obj_and_grad,
            x0=np.zeros(a_tr.shape[1], dtype=np.float64),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"ftol": 1e-12, "gtol": 1e-9, "maxiter": 500},
        )
        coef = np.asarray(res.x, dtype=np.float64)
        for idx, (lo, hi) in enumerate(bounds):
            if lo is not None and coef[idx] < lo:
                coef[idx] = lo
            if hi is not None and coef[idx] > hi:
                coef[idx] = hi

        self._coef = coef
        residuals = y_delta - (a_tr @ self._coef)
        self._res_quantiles = {q: float(np.quantile(residuals, q)) for q in QUANTILE_LEVELS}
        return self

    def predict_quantiles(self, df: pl.DataFrame) -> pl.DataFrame:
        if self._coef is None or self._mean is None or self._std is None:
            raise DataContractError("ConstrainedMonotonicRidgeForecaster não foi ajustado.")
        x_ev = self._extract_matrix(df)
        y_orig = df["y_origin"].to_numpy().astype(np.float64)
        z_ev = (x_ev - self._mean) / self._std
        a_ev = np.hstack([np.ones((z_ev.shape[0], 1), dtype=np.float64), z_ev])
        center = y_orig + (a_ev @ self._coef)
        return _enforce_non_crossing_non_negative(
            center + self._res_quantiles[0.10],
            center + self._res_quantiles[0.50],
            center + self._res_quantiles[0.90],
            center + self._res_quantiles[0.95],
        )


def _causal_innovation_series(df: pl.DataFrame, *, lag_steps: int = 2) -> np.ndarray:
    """Inovação normalizada estritamente causal (`<= t_0`) preservando a ordem das linhas.

    Usa apenas `y_origin` (conhecido em `t_0`) e `y_roll12` (média móvel causal `<= t_0`):
    ``e_t = |y_origin_t - y_origin_{t-lag}| / max(y_roll12_t, 1.0)``.
    """
    entity = _entity_col(df)
    keys = [entity, "target_ano_epi", "target_semana_epi"]
    scale_col = "y_roll12" if "y_roll12" in df.columns else "y_origin"
    ordered = (
        df.with_row_index("_rid")
        .select(["_rid", *keys, "y_origin", scale_col])
        .sort(keys)
        .with_columns(
            (
                (pl.col("y_origin") - pl.col("y_origin").shift(lag_steps).over(entity)).abs()
                / pl.col(scale_col).clip(lower_bound=1.0)
            )
            .fill_null(0.0)
            .alias("_innov")
        )
        .sort("_rid")
    )
    return ordered["_innov"].to_numpy().astype(np.float64)


def _causal_cusum_scores(
    df: pl.DataFrame,
    *,
    mu: float,
    sigma: float,
    decay: float = 0.75,
    slack: float = 0.5,
) -> np.ndarray:
    """Calcula escore CUSUM/EWMA causal por entidade sem usar informação futura."""
    entity = _entity_col(df)
    keys = [entity, "target_ano_epi", "target_semana_epi"]
    innov = _causal_innovation_series(df, lag_steps=2)
    z = (innov - mu) / max(sigma, 1e-6)
    work = (
        df.with_row_index("_rid")
        .select(["_rid", *keys])
        .with_columns(pl.Series("_z", z, dtype=pl.Float64))
        .sort(keys)
    )
    rids = work["_rid"].to_numpy()
    ents = work[entity].to_list()
    z_ord = work["_z"].to_numpy().astype(np.float64)
    scores_ord = np.zeros(len(z_ord), dtype=np.float64)

    prev_ent: object = None
    cur_s = 0.0
    for idx in range(len(z_ord)):
        ent = ents[idx]
        if ent != prev_ent:
            cur_s = 0.0
            prev_ent = ent
        zi = float(z_ord[idx]) if np.isfinite(z_ord[idx]) else 0.0
        cur_s = max(0.0, decay * cur_s + (zi - slack))
        scores_ord[idx] = cur_s

    out = np.empty(len(z_ord), dtype=np.float64)
    out[rids] = scores_ord
    return out


class ChangePointStackedAgaciForecaster:
    """H5: detector online causal (CUSUM/EWMA) modulando blend P50 com intervalos AgACI."""

    def __init__(
        self,
        *,
        weights: Sequence[float] = (0.0, 0.15, 0.30, 0.45, 0.60),
        thresholds: Sequence[float] = (0.5, 1.5, 2.5, 4.0),
        decay: float = 0.75,
        slack: float = 0.5,
        max_iter: int = 120,
        max_depth: int = 5,
        random_state: int = 42,
    ) -> None:
        self._weights = tuple(float(w) for w in weights)
        self._thresholds = tuple(float(t) for t in thresholds)
        self._decay = float(decay)
        self._slack = float(slack)
        self._anchored = QuantileGBDTForecaster(
            monotone_positive_prefixes=_DEFAULT_MONO_POS,
            monotone_negative_prefixes=("frac_floresta",),
            max_iter=max_iter,
            max_depth=max_depth,
            random_state=random_state,
        )
        self._delta = ExogenousDeltaForecaster(
            monotone_positive_prefixes=_DEFAULT_MONO_POS,
            monotone_negative_prefixes=("frac_floresta",),
            max_iter=max_iter,
            max_depth=max_depth,
            random_state=random_state,
        )
        from previsao_leitos.demand.adaptive_conformal import AgACIConformalCalibrator

        self._agaci = AgACIConformalCalibrator(base_model=self._anchored)
        self._innov_mu: float = 0.0
        self._innov_sigma: float = 1.0
        self._w_max: float = 0.0
        self._tau: float = float("inf")

    @property
    def model_name(self) -> str:
        return "bocpd_stacked_agaci"

    @property
    def w_max(self) -> float:
        return self._w_max

    @property
    def tau(self) -> float:
        return self._tau

    def fit(
        self, train_df: pl.DataFrame, feature_cols: Sequence[str]
    ) -> ChangePointStackedAgaciForecaster:
        self._anchored.fit(train_df, feature_cols)
        self._delta.fit(train_df, feature_cols)
        innov = _causal_innovation_series(train_df, lag_steps=2)
        finite = innov[np.isfinite(innov)]
        self._innov_mu = float(np.mean(finite)) if finite.size > 0 else 0.0
        sd = float(np.std(finite)) if finite.size > 1 else 1.0
        self._innov_sigma = sd if sd > 1e-6 else 1.0
        return self

    def _regime_weights(self, df: pl.DataFrame, w_max: float, tau: float) -> np.ndarray:
        if w_max <= 0.0 or not np.isfinite(tau):
            return np.zeros(df.height, dtype=np.float64)
        scores = _causal_cusum_scores(
            df,
            mu=self._innov_mu,
            sigma=self._innov_sigma,
            decay=self._decay,
            slack=self._slack,
        )
        logits = np.clip(scores - tau, -20.0, 20.0)
        sig = 1.0 / (1.0 + np.exp(-logits))
        return np.where(scores > 0.0, w_max * sig, 0.0)

    def fit_calibration(
        self, *, cal_df: pl.DataFrame, target_col: str = "target_y"
    ) -> ChangePointStackedAgaciForecaster:
        self._agaci.fit_calibration(cal_df=cal_df, target_col=target_col)
        qc = self._anchored.predict_quantiles(cal_df)["pred_p50"].to_numpy().astype(np.float64)
        qd = self._delta.predict_quantiles(cal_df)["pred_p50"].to_numpy().astype(np.float64)
        y = cal_df[target_col].to_numpy().astype(np.float64)

        best_mae = float(np.mean(np.abs(y - qc)))
        best_w = 0.0
        best_tau = float("inf")
        for w in self._weights:
            if w <= 0.0:
                continue
            for tau in self._thresholds:
                wt = self._regime_weights(cal_df, w, tau)
                mae = float(np.mean(np.abs(y - ((1.0 - wt) * qc + wt * qd))))
                if mae < best_mae - 1e-12:
                    best_mae, best_w, best_tau = mae, w, tau

        self._w_max = best_w
        self._tau = best_tau
        return self

    def _blend_p50(self, df: pl.DataFrame, base_p50: np.ndarray) -> np.ndarray:
        if self._w_max <= 0.0:
            return base_p50
        d50 = self._delta.predict_quantiles(df)["pred_p50"].to_numpy().astype(np.float64)
        wt = self._regime_weights(df, self._w_max, self._tau)
        return np.asarray((1.0 - wt) * base_p50 + wt * d50, dtype=np.float64)

    def predict_quantiles_online(
        self,
        eval_df: pl.DataFrame,
        *,
        target_col: str = "target_y",
        year_col: str = "target_ano_epi",
        week_col: str = "target_semana_epi",
    ) -> pl.DataFrame:
        q = self._agaci.predict_quantiles_online(
            eval_df, target_col=target_col, year_col=year_col, week_col=week_col
        )
        p50 = self._blend_p50(eval_df, q["pred_p50"].to_numpy().astype(np.float64))
        return _enforce_non_crossing_non_negative(
            q["pred_p10"].to_numpy().astype(np.float64),
            p50,
            q["pred_p90"].to_numpy().astype(np.float64),
            q["pred_p95"].to_numpy().astype(np.float64),
        )

    def predict_quantiles(self, df: pl.DataFrame) -> pl.DataFrame:
        q = self._agaci.predict_quantiles(df)
        p50 = self._blend_p50(df, q["pred_p50"].to_numpy().astype(np.float64))
        return _enforce_non_crossing_non_negative(
            q["pred_p10"].to_numpy().astype(np.float64),
            p50,
            q["pred_p90"].to_numpy().astype(np.float64),
            q["pred_p95"].to_numpy().astype(np.float64),
        )
