"""Modelos globais ex-ante de demanda: QuantileGBDT monotônico, NegBin Hurdle e PooledRidge."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np
import polars as pl
import statsmodels.api as sm
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor

from previsao_leitos.domain import DataContractError

QUANTILE_LEVELS: tuple[float, ...] = (0.10, 0.50, 0.90, 0.95)
QUANTILE_COL_NAMES: tuple[str, ...] = ("pred_p10", "pred_p50", "pred_p90", "pred_p95")


class DemandForecaster(Protocol):
    """Interface unificada de modelos probabilísticos ex-ante (quantis P10/P50/P90/P95)."""

    @property
    def model_name(self) -> str: ...

    def fit(self, train_df: pl.DataFrame, feature_cols: Sequence[str]) -> DemandForecaster: ...

    def predict_quantiles(self, df: pl.DataFrame) -> pl.DataFrame: ...


def _enforce_non_crossing_non_negative(
    q10: np.ndarray,
    q50: np.ndarray,
    q90: np.ndarray,
    q95: np.ndarray,
) -> pl.DataFrame:
    """Garante 0 <= P10 <= P50 <= P90 <= P95 por ordenação monotônica linha a linha."""
    stacked = np.vstack([q10, q50, q90, q95]).T
    stacked = np.maximum(0.0, stacked)
    stacked.sort(axis=1)
    return pl.DataFrame(
        {
            "pred_p10": stacked[:, 0],
            "pred_p50": stacked[:, 1],
            "pred_p90": stacked[:, 2],
            "pred_p95": stacked[:, 3],
        }
    )


class QuantileGBDTForecaster:
    """GBDT Location-Scale com monotonicidade exata (ADR-0001) e quantis P10/P50/P90/P95.

    Usa `HistGradientBoostingRegressor(loss='squared_error', monotonic_cst=...)` (que preserva
    monotonicidade exata em 100% das folhas, evitando a quebra de monotonicidade do
    `update_leaves_values` em `loss='quantile'` do scikit-learn) acoplado a quantis
    residuais heterocedásticos escalados pelo porte regional (`y_roll12`).
    """

    def __init__(
        self,
        *,
        monotone_positive_prefixes: Sequence[str] = (),
        monotone_negative_prefixes: Sequence[str] = (),
        max_iter: int = 160,
        max_depth: int = 5,
        learning_rate: float = 0.05,
        min_samples_leaf: int = 25,
        l2_regularization: float = 1.0,
        random_state: int = 42,
    ) -> None:
        self._pos_prefixes = tuple(monotone_positive_prefixes)
        self._neg_prefixes = tuple(monotone_negative_prefixes)
        self._max_iter = max_iter
        self._max_depth = max_depth
        self._lr = learning_rate
        self._min_leaf = min_samples_leaf
        self._l2 = l2_regularization
        self._seed = random_state
        self._feature_cols: tuple[str, ...] = ()
        self._loc_model: Any = None
        self._scale_quantiles: dict[float, float] = {}

    @property
    def model_name(self) -> str:
        return "QuantileGBDT (Monotonic)"

    def _build_monotonic_cst(self, feature_cols: Sequence[str]) -> list[int]:
        cst: list[int] = []
        for col in feature_cols:
            if any(col.startswith(p) for p in self._pos_prefixes):
                cst.append(1)
            elif any(col.startswith(p) for p in self._neg_prefixes):
                cst.append(-1)
            else:
                cst.append(0)
        return cst

    @staticmethod
    def _regional_scale(df: pl.DataFrame) -> np.ndarray:
        if "y_roll12" in df.columns:
            base = df["y_roll12"].to_numpy().astype(np.float64)
        else:
            base = df["y_origin"].to_numpy().astype(np.float64)
        return np.asarray(np.maximum(1.0, np.sqrt(np.maximum(base, 1.0))), dtype=np.float64)

    def fit(self, train_df: pl.DataFrame, feature_cols: Sequence[str]) -> QuantileGBDTForecaster:
        self._feature_cols = tuple(feature_cols)
        x_tr = train_df.select(list(self._feature_cols)).to_numpy().astype(np.float64)
        y_delta = train_df["target_delta"].to_numpy().astype(np.float64)
        mono_cst = self._build_monotonic_cst(self._feature_cols)

        est = HistGradientBoostingRegressor(
            loss="squared_error",
            monotonic_cst=mono_cst,
            max_iter=self._max_iter,
            max_depth=self._max_depth,
            learning_rate=self._lr,
            min_samples_leaf=self._min_leaf,
            l2_regularization=self._l2,
            random_state=self._seed,
        )
        est.fit(x_tr, y_delta)
        self._loc_model = est

        pred_tr = np.asarray(est.predict(x_tr), dtype=np.float64)
        scale_tr = self._regional_scale(train_df)
        std_res = (y_delta - pred_tr) / scale_tr
        self._scale_quantiles = {q: float(np.quantile(std_res, q)) for q in QUANTILE_LEVELS}
        return self

    def predict_quantiles(self, df: pl.DataFrame) -> pl.DataFrame:
        if self._loc_model is None:
            raise DataContractError("QuantileGBDTForecaster precisa ser ajustado antes de prever.")
        x_ev = df.select(list(self._feature_cols)).to_numpy().astype(np.float64)
        y_orig = df["y_origin"].to_numpy().astype(np.float64)
        loc = y_orig + np.asarray(self._loc_model.predict(x_ev), dtype=np.float64)
        scale = self._regional_scale(df)
        return _enforce_non_crossing_non_negative(
            loc + scale * self._scale_quantiles[0.10],
            loc + scale * self._scale_quantiles[0.50],
            loc + scale * self._scale_quantiles[0.90],
            loc + scale * self._scale_quantiles[0.95],
        )


class ExogenousDeltaForecaster(QuantileGBDTForecaster):
    """Delta-first: prevê a mudança usando apenas features exógenas (F36).

    Mesma arquitetura do campeão (`y_origin + delta`), mas remove as features de
    âncora/autoregressivas (`y_origin`, `y_roll4`, `y_roll12`, `y_dev_roll12`) do
    treino. O objetivo é forçar o modelo a extrair sinal de chuva/API/exposição,
    impedindo que ele apenas reproduza a persistência.
    """

    ANCHOR_COLS: frozenset[str] = frozenset(
        {"y_origin", "y_roll4", "y_roll12", "y_dev_roll12"}
    )

    @property
    def model_name(self) -> str:
        return "delta_first_exo"

    def fit(
        self, train_df: pl.DataFrame, feature_cols: Sequence[str]
    ) -> ExogenousDeltaForecaster:
        exogenous = tuple(col for col in feature_cols if col not in self.ANCHOR_COLS)
        super().fit(train_df, exogenous)
        return self


class StackedDeltaForecaster:
    """Empilhamento condicional campeao x delta-first (F37).

    Treina dois modelos no mesmo split: o GBDT ancorado (campeão) e o delta-first
    exógeno. O peso `w` é escolhido **no ano de calibração** (nunca na avaliação),
    minimizando o MAE do P50 combinado. `w = 0` significa campeão puro; `w = 1`,
    delta-first puro.
    """

    def __init__(
        self,
        *,
        weights: Sequence[float] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6),
        max_iter: int = 120,
        max_depth: int = 5,
        random_state: int = 42,
    ) -> None:
        self._weights = tuple(float(w) for w in weights)
        self._anchored = QuantileGBDTForecaster(
            monotone_positive_prefixes=(
                "chuva_sem_mm",
                "chuva_montante_multihop",
                "api_max_sem",
                "remanso_lagunar_idx",
                "exposicao_aterro_ativa",
                "prob_enchente_f03_oof",
                "severidade_hidro_f03_oof",
                "el_nino_intensity",
            ),
            monotone_negative_prefixes=("frac_floresta",),
            max_iter=max_iter,
            max_depth=max_depth,
            random_state=random_state,
        )
        self._delta = ExogenousDeltaForecaster(
            monotone_positive_prefixes=(
                "chuva_sem_mm",
                "chuva_montante_multihop",
                "api_max_sem",
                "remanso_lagunar_idx",
                "exposicao_aterro_ativa",
                "prob_enchente_f03_oof",
                "severidade_hidro_f03_oof",
                "el_nino_intensity",
            ),
            monotone_negative_prefixes=("frac_floresta",),
            max_iter=max_iter,
            max_depth=max_depth,
            random_state=random_state,
        )
        self._w: float = 0.0
        self._calibration_mae: float = float("nan")

    @property
    def model_name(self) -> str:
        return "stacked_delta"

    @property
    def weight(self) -> float:
        return self._w

    def fit(self, train_df: pl.DataFrame, feature_cols: Sequence[str]) -> StackedDeltaForecaster:
        self._anchored.fit(train_df, feature_cols)
        self._delta.fit(train_df, feature_cols)
        return self

    def fit_calibration(
        self, *, train_df: pl.DataFrame, cal_df: pl.DataFrame
    ) -> StackedDeltaForecaster:
        del train_df
        qc = self._anchored.predict_quantiles(cal_df)["pred_p50"].to_numpy().astype(np.float64)
        qd = self._delta.predict_quantiles(cal_df)["pred_p50"].to_numpy().astype(np.float64)
        y = cal_df["target_y"].to_numpy().astype(np.float64)
        best_mae, best_w = float("inf"), 0.0
        for w in self._weights:
            mae = float(np.mean(np.abs(y - ((1.0 - w) * qc + w * qd))))
            if mae < best_mae:
                best_mae, best_w = mae, w
        self._w = best_w
        self._calibration_mae = best_mae
        return self

    def predict_quantiles(self, df: pl.DataFrame) -> pl.DataFrame:
        a = self._anchored.predict_quantiles(df)
        d = self._delta.predict_quantiles(df)
        blended = [
            (1.0 - self._w) * a[c].to_numpy().astype(np.float64)
            + self._w * d[c].to_numpy().astype(np.float64)
            for c in ("pred_p10", "pred_p50", "pred_p90", "pred_p95")
        ]
        return _enforce_non_crossing_non_negative(*blended)


def _entity_col(df: pl.DataFrame) -> str:
    return "nome_regiao_saude" if "nome_regiao_saude" in df.columns else "entity"


def _rolling_volatility(df: pl.DataFrame, *, window: int = 8) -> pl.DataFrame:
    """Volatilidade causal de `y_origin` por região, alinhada à ordem original das linhas."""
    entity = _entity_col(df)
    keys = [entity, "target_ano_epi", "target_semana_epi"]
    vol = (
        df.select([*keys, "y_origin"])
        .sort(keys)
        .with_columns(
            pl.col("y_origin")
             .rolling_std(window_size=window)
            .over(entity)
            .alias("_vol")
        )
        .select([*keys, "_vol"])
    )
    return df.with_row_index("_rid").join(vol, on=keys, how="left").sort("_rid")


class RegimeStackedAgaciForecaster:
    """B1+B2: empilha o P50 (campeao x delta-first) com gate de volatilidade, mantendo
    os intervalos do AgACI (F37b).

    O peso `w` e o quantil de volatilidade `q` são escolhidos **no ano de calibração**,
    minimizando o MAE do P50 combinado. Em previsão, o blend é aplicado apenas nas
    semanas de volatilidade alta (acima do quantil `q`); nas demais, `w = 0`.
    """

    def __init__(
        self,
        *,
        weights: Sequence[float] = (0.0, 0.15, 0.3, 0.45, 0.6),
        vol_quantiles: Sequence[float] = (0.5, 0.7, 0.85),
        vol_window: int = 8,
        max_iter: int = 120,
        max_depth: int = 5,
        random_state: int = 42,
    ) -> None:
        self._weights = tuple(float(w) for w in weights)
        self._vol_qs = tuple(float(q) for q in vol_quantiles)
        self._win = int(vol_window)
        self._anchored = QuantileGBDTForecaster(
            monotone_positive_prefixes=(
                "chuva_sem_mm",
                "chuva_montante_multihop",
                "api_max_sem",
                "remanso_lagunar_idx",
                "exposicao_aterro_ativa",
                "prob_enchente_f03_oof",
                "severidade_hidro_f03_oof",
                "el_nino_intensity",
            ),
            monotone_negative_prefixes=("frac_floresta",),
            max_iter=max_iter,
            max_depth=max_depth,
            random_state=random_state,
        )
        self._delta = ExogenousDeltaForecaster(
            monotone_positive_prefixes=(
                "chuva_sem_mm",
                "chuva_montante_multihop",
                "api_max_sem",
                "remanso_lagunar_idx",
                "exposicao_aterro_ativa",
                "prob_enchente_f03_oof",
                "severidade_hidro_f03_oof",
                "el_nino_intensity",
            ),
            monotone_negative_prefixes=("frac_floresta",),
            max_iter=max_iter,
            max_depth=max_depth,
            random_state=random_state,
        )
        from previsao_leitos.demand.adaptive_conformal import AgACIConformalCalibrator

        self._agaci = AgACIConformalCalibrator(base_model=self._anchored)
        self._w: float = 0.0
        self._q: float = 0.7
        self._thr: float = float("inf")

    @property
    def model_name(self) -> str:
        return "stacked_delta_agaci"

    @property
    def weight(self) -> float:
        return self._w

    @property
    def vol_quantile(self) -> float:
        return self._q

    @property
    def vol_threshold(self) -> float:
        return self._thr

    def fit(
        self, train_df: pl.DataFrame, feature_cols: Sequence[str]
    ) -> RegimeStackedAgaciForecaster:
        self._anchored.fit(train_df, feature_cols)
        self._delta.fit(train_df, feature_cols)
        return self

    def fit_calibration(
        self, *, cal_df: pl.DataFrame, target_col: str = "target_y"
    ) -> RegimeStackedAgaciForecaster:
        self._agaci.fit_calibration(cal_df=cal_df, target_col=target_col)
        qc = self._anchored.predict_quantiles(cal_df)["pred_p50"].to_numpy().astype(np.float64)
        qd = self._delta.predict_quantiles(cal_df)["pred_p50"].to_numpy().astype(np.float64)
        y = cal_df[target_col].to_numpy().astype(np.float64)
        vol = _rolling_volatility(cal_df, window=self._win)["_vol"].to_numpy().astype(np.float64)
        finite_vol = vol[np.isfinite(vol)]
        best = (float("inf"), 0.0, 0.7, float("inf"))
        for w in self._weights:
            for q in self._vol_qs:
                thr = float(np.quantile(finite_vol, q)) if finite_vol.size > 0 else float("inf")
                gate = np.where(np.isfinite(vol) & (vol > thr), w, 0.0)
                mae = float(np.mean(np.abs(y - ((1.0 - gate) * qc + gate * qd))))
                if mae < best[0]:
                    best = (mae, w, q, thr)
        self._w, self._q, self._thr = best[1], best[2], best[3]
        return self

    def _blend_p50(self, df: pl.DataFrame, base_p50: np.ndarray) -> np.ndarray:
        d50 = self._delta.predict_quantiles(df)["pred_p50"].to_numpy().astype(np.float64)
        vol = _rolling_volatility(df, window=self._win)["_vol"].to_numpy().astype(np.float64)
        gate = np.where(np.isfinite(vol) & (vol > self._thr), self._w, 0.0)
        return np.asarray((1.0 - gate) * base_p50 + gate * d50, dtype=np.float64)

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


class NegativeBinomialHurdleForecaster:
    """Modelo de Contagem Hurdle / Binomial Negativa (statsmodels) para agravos esparsos (Onda 2).

    Combina GLM Binomial (probabilidade de contagem positiva) e GLM Binomial Negativa
    (link logarítmico) para produzir quantis preditivos analíticos (P10/P50/P90/P95).
    """

    def __init__(self, *, alpha_dispersion: float = 0.75, ridge_l2: float = 1e-2) -> None:
        self._alpha_disp = alpha_dispersion
        self._ridge_l2 = ridge_l2
        self._feature_cols: tuple[str, ...] = ()
        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None
        self._zero_res: Any = None
        self._count_res: Any = None
        self._fallback_rate: float = 0.0

    @property
    def model_name(self) -> str:
        return "NegBinHurdle (GLM)"

    def _scale(self, x: np.ndarray) -> np.ndarray:
        if self._mean is None or self._std is None:
            raise DataContractError("Escalador não inicializado em NegativeBinomialHurdle.")
        z = (x - self._mean) / self._std
        z = np.clip(z, -6.0, 6.0)
        return np.asarray(sm.add_constant(z, has_constant="add"), dtype=np.float64)

    def fit(
        self, train_df: pl.DataFrame, feature_cols: Sequence[str]
    ) -> NegativeBinomialHurdleForecaster:
        self._feature_cols = tuple(feature_cols)
        x_tr = train_df.select(list(self._feature_cols)).to_numpy().astype(np.float64)
        y_tr = np.maximum(0.0, train_df["target_y"].to_numpy().astype(np.float64))

        self._mean = np.mean(x_tr, axis=0)
        std = np.std(x_tr, axis=0)
        self._std = np.where(std < 1e-8, 1.0, std)
        self._fallback_rate = float(np.mean(y_tr))

        x_mat = self._scale(x_tr)
        y_pos = (y_tr > 0.0).astype(np.float64)

        if 0.0 < float(np.mean(y_pos)) < 1.0:
            binom_glm = sm.GLM(y_pos, x_mat, family=sm.families.Binomial())
            self._zero_res = binom_glm.fit_regularized(alpha=self._ridge_l2, L1_wt=0.0)
        else:
            self._zero_res = None

        nb_glm = sm.GLM(
            y_tr,
            x_mat,
            family=sm.families.NegativeBinomial(alpha=self._alpha_disp),
        )
        self._count_res = nb_glm.fit_regularized(alpha=self._ridge_l2, L1_wt=0.0)
        return self

    def predict_quantiles(self, df: pl.DataFrame) -> pl.DataFrame:
        if self._count_res is None:
            raise DataContractError("NegativeBinomialHurdleForecaster não foi ajustado.")
        x_ev = df.select(list(self._feature_cols)).to_numpy().astype(np.float64)
        x_mat = self._scale(x_ev)

        count_params = np.asarray(self._count_res.params, dtype=np.float64)
        eta_count = np.clip(x_mat @ count_params, -10.0, 9.0)
        mu_raw = np.exp(eta_count)
        if self._zero_res is not None:
            zero_params = np.asarray(self._zero_res.params, dtype=np.float64)
            eta_z = np.clip(x_mat @ zero_params, -10.0, 10.0)
            p_pos = 1.0 / (1.0 + np.exp(-eta_z))
            mu = np.maximum(1e-6, p_pos * mu_raw)
        else:
            mu = np.maximum(1e-6, mu_raw)

        # Parametrização scipy.stats.nbinom(n=1/alpha, p=n/(n+mu))
        n_param = 1.0 / max(self._alpha_disp, 1e-4)
        p_param = n_param / (n_param + mu)
        q10 = np.asarray(stats.nbinom.ppf(0.10, n_param, p_param), dtype=np.float64)
        q50 = np.asarray(stats.nbinom.ppf(0.50, n_param, p_param), dtype=np.float64)
        q90 = np.asarray(stats.nbinom.ppf(0.90, n_param, p_param), dtype=np.float64)
        q95 = np.asarray(stats.nbinom.ppf(0.95, n_param, p_param), dtype=np.float64)
        return _enforce_non_crossing_non_negative(q10, q50, q90, q95)


class PooledRidgeDeltaForecaster:
    """Baseline linear global (Ridge sobre delta) com quantis empíricos dos resíduos de treino."""

    def __init__(self, *, alpha: float = 100.0) -> None:
        self._alpha = alpha
        self._feature_cols: tuple[str, ...] = ()
        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None
        self._coef: np.ndarray | None = None
        self._res_quantiles: dict[float, float] = {}

    @property
    def model_name(self) -> str:
        return "PooledRidge (Linear)"

    def fit(
        self, train_df: pl.DataFrame, feature_cols: Sequence[str]
    ) -> PooledRidgeDeltaForecaster:
        self._feature_cols = tuple(feature_cols)
        x_tr = train_df.select(list(self._feature_cols)).to_numpy().astype(np.float64)
        y_delta = train_df["target_delta"].to_numpy().astype(np.float64)

        self._mean = np.mean(x_tr, axis=0)
        std = np.std(x_tr, axis=0)
        self._std = np.where(std < 1e-8, 1.0, std)
        z_tr = (x_tr - self._mean) / self._std
        a_tr = np.hstack([np.ones((z_tr.shape[0], 1), dtype=np.float64), z_tr])

        reg = np.eye(a_tr.shape[1], dtype=np.float64) * self._alpha
        reg[0, 0] = 0.0
        self._coef = np.linalg.solve(a_tr.T @ a_tr + reg, a_tr.T @ y_delta)
        residuals = y_delta - (a_tr @ self._coef)
        self._res_quantiles = {q: float(np.quantile(residuals, q)) for q in QUANTILE_LEVELS}
        return self

    def predict_quantiles(self, df: pl.DataFrame) -> pl.DataFrame:
        if self._coef is None or self._mean is None or self._std is None:
            raise DataContractError("PooledRidgeDeltaForecaster não foi ajustado.")
        x_ev = df.select(list(self._feature_cols)).to_numpy().astype(np.float64)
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
