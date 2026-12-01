"""Onda 2 (H2 e H3): detector causal de onset de surto e features SRAG não-UTI vintage.

- **H2 (`OnsetSurgeDetector`):** substitui o alvo `argmax` pós-pico de `SurgeTimingModel`
  por evento real de *onset* (região fora de surto em `t_0` entrando em surto em `t+1..t+3`),
  com avaliação em 6 folds (`train <= y-2`, `cal = y-1`, `eval = y`) sobre ocupação hospitalar
  e rótulo externo de onda viral SRAG (`B19`/`D11`).
- **H3 (`attach_srag_non_uti_vintage_features`):** integra estritamente features *vintage*
  (`DT_DIGITA <= fim(t_0)`) de `srag_non_uti_region_week_vintage.parquet` sem jamais ler 2026.

Fronteira obrigatória: Not for patient care or live clinical use.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

from previsao_leitos.domain import DataContractError
from previsao_leitos.geo import SplitPolicy

if TYPE_CHECKING:
    from previsao_leitos.demand.surge_calibration import RollingPlattCalibrator

SRAG_NON_UTI_VINTAGE_COLS: tuple[str, ...] = (
    "srag_nv_d0",
    "srag_nv_d1_lag1",
    "srag_nv_d2_lag2",
    "srag_nv_accel",
    "srag_nv_available",
)

ONSET_BASE_FEATURES: tuple[str, ...] = (
    "chuva_sem_mm",
    "chuva_montante_multihop",
    "api_max_sem",
    "remanso_lagunar_idx",
    "prob_enchente_f03_oof",
    "el_nino_intensity",
)


def attach_srag_non_uti_vintage_features(
    panel: pl.DataFrame,
    srag_vintage: pl.DataFrame | Path,
    *,
    entity_col: str = "nome_regiao_saude",
    holdout_year: int = 2026,
) -> pl.DataFrame:
    """Anexa features SRAG não-UTI estritamente vintage (`DT_DIGITA <= fim(t_0)`).

    Cada coluna usa apenas casos já digitados até o encerramento da semana de origem `t_0`:
    - `srag_nv_d0`: semana `t_0` digitada em `d0` (mesma semana);
    - `srag_nv_d1_lag1`: semana `t_0 - 1` digitada até `d1` (1 semana depois = `t_0`);
    - `srag_nv_d2_lag2`: semana `t_0 - 2` digitada até `d2` (2 semanas depois = `t_0`);
    - `srag_nv_accel`: `log1p(srag_nv_d0) - log1p(srag_nv_d2_lag2)`;
    - `srag_nv_available`: `1.0` para `ano_epi >= 2019`, `0.0` antes.
    """
    if isinstance(srag_vintage, Path):
        if "2026" in srag_vintage.name:
            raise DataContractError(f"Arquivo SRAG proibido (holdout 2026): {srag_vintage}")
        srag_df = pl.read_parquet(srag_vintage)
    else:
        srag_df = srag_vintage

    if "ano_epi" in srag_df.columns and srag_df.filter(pl.col("ano_epi") >= holdout_year).height:
        raise DataContractError(
            f"Tabela SRAG contém anos >= {holdout_year} (holdout lacrado)."
        )

    required = {
        "id_regiao_saude",
        "ano_epi",
        "semana_epi",
        "srag_non_uti_d0",
        "srag_non_uti_d1",
        "srag_non_uti_d2",
    }
    missing = sorted(required - set(srag_df.columns))
    if missing:
        raise DataContractError(f"Colunas ausentes na tabela SRAG vintage: {missing}")

    if "id_regiao_saude" not in panel.columns:
        raise DataContractError("Painel precisa conter 'id_regiao_saude' para join SRAG vintage.")

    srag_clean = srag_df.select(
        [
            pl.col("id_regiao_saude").cast(pl.String),
            pl.col("ano_epi").cast(pl.Int32),
            pl.col("semana_epi").cast(pl.Int8),
            pl.col("srag_non_uti_d0").cast(pl.Float64).fill_null(0.0),
            pl.col("srag_non_uti_d1").cast(pl.Float64).fill_null(0.0),
            pl.col("srag_non_uti_d2").cast(pl.Float64).fill_null(0.0),
        ]
    )

    drop_existing = [
        c
        for c in (
            "srag_non_uti_d0",
            "srag_non_uti_d1",
            "srag_non_uti_d2",
            *SRAG_NON_UTI_VINTAGE_COLS,
        )
        if c in panel.columns
    ]
    base = panel.drop(drop_existing) if drop_existing else panel
    orig_id_dtype = base["id_regiao_saude"].dtype

    joined = (
        base.with_row_index("_rid")
        .with_columns(
            pl.col("id_regiao_saude").cast(pl.String).alias("_id_join"),
            pl.col("ano_epi").cast(pl.Int32).alias("_ano_join"),
            pl.col("semana_epi").cast(pl.Int8).alias("_sem_join"),
        )
        .join(
            srag_clean,
            left_on=["_id_join", "_ano_join", "_sem_join"],
            right_on=["id_regiao_saude", "ano_epi", "semana_epi"],
            how="left",
        )
        .sort([entity_col, "ano_epi", "semana_epi"])
        .with_columns(
            pl.col("srag_non_uti_d0").fill_null(0.0).alias("srag_nv_d0"),
            pl.col("srag_non_uti_d1")
            .shift(1)
            .over(entity_col)
            .fill_null(0.0)
            .alias("srag_nv_d1_lag1"),
            pl.col("srag_non_uti_d2")
            .shift(2)
            .over(entity_col)
            .fill_null(0.0)
            .alias("srag_nv_d2_lag2"),
            (pl.col("ano_epi") >= 2019).cast(pl.Float64).alias("srag_nv_available"),
        )
        .with_columns(
            (pl.col("srag_nv_d0").log1p() - pl.col("srag_nv_d2_lag2").log1p()).alias(
                "srag_nv_accel"
            )
        )
        .sort("_rid")
        .drop(
            [
                "_rid",
                "_id_join",
                "_ano_join",
                "_sem_join",
                "srag_non_uti_d0",
                "srag_non_uti_d1",
                "srag_non_uti_d2",
            ]
        )
        .with_columns(pl.col("id_regiao_saude").cast(orig_id_dtype))
    )
    return joined


def build_causal_onset_frame(
    panel: pl.DataFrame,
    *,
    target_col: str,
    entity_col: str = "nome_regiao_saude",
    horizon_weeks: int = 3,
    calm_multiplier: float = 1.05,
    surge_multiplier: float = 1.15,
    min_baseline: float = 1.0,
) -> pl.DataFrame:
    """Constrói rótulo de *onset* real de surto (nunca rotula quedas pós-pico).

    Uma semana `t_0` é rotulada `onset_label = 1` se e somente se:
    1. A região está fora de surto em `t_0`: `y_{t_0} < calm_multiplier * y_roll12_{t_0}`; e
    2. Entra em surto em `1..horizon_weeks`: `max(y_{t+1..t+H}) >= surge_multiplier * y_roll12`.

    Também grava `onset_lead_weeks` (menor `k in 1..H` que cruza o limiar) e
    `label_max_year` (ano máximo usado no rótulo) para corte causal estrito sem vazamento.
    """
    if target_col not in panel.columns:
        raise DataContractError(f"Coluna '{target_col}' ausente em build_causal_onset_frame.")

    ordered = panel.sort([entity_col, "ano_epi", "semana_epi"]).with_columns(
        pl.col(target_col)
        .cast(pl.Float64)
        .rolling_mean(window_size=12, min_samples=4)
        .over(entity_col)
        .alias("_roll12"),
        (
            pl.col(target_col).cast(pl.Float64)
            - pl.col(target_col).cast(pl.Float64).shift(2).over(entity_col)
        )
        .fill_null(0.0)
        .alias("_slope_2w"),
        (2.0 * np.pi * pl.col("semana_epi").cast(pl.Float64) / 52.0).sin().alias("_week_sin"),
        (2.0 * np.pi * pl.col("semana_epi").cast(pl.Float64) / 52.0).cos().alias("_week_cos"),
    )

    future_cols: list[pl.Expr] = []
    for k in range(1, horizon_weeks + 1):
        future_cols.append(
            pl.col(target_col).cast(pl.Float64).shift(-k).over(entity_col).alias(f"_fut_{k}")
        )
    future_cols.append(
        pl.col("ano_epi").shift(-horizon_weeks).over(entity_col).alias("label_max_year")
    )
    frame = ordered.with_columns(future_cols)

    y0 = frame[target_col].cast(pl.Float64).to_numpy()
    r12 = frame["_roll12"].to_numpy().astype(np.float64)
    fut_mat = np.column_stack(
        [frame[f"_fut_{k}"].to_numpy().astype(np.float64) for k in range(1, horizon_weeks + 1)]
    )

    valid_base = (
        np.isfinite(y0)
        & np.isfinite(r12)
        & (r12 >= min_baseline)
        & np.all(np.isfinite(fut_mat), axis=1)
    )
    is_calm = valid_base & (y0 < calm_multiplier * r12)
    thresh = np.maximum(surge_multiplier * r12, min_baseline)

    onset = np.zeros(frame.height, dtype=np.float64)
    lead = np.full(frame.height, np.nan, dtype=np.float64)
    for k in range(1, horizon_weeks + 1):
        hit = is_calm & (onset == 0.0) & (fut_mat[:, k - 1] >= thresh)
        onset[hit] = 1.0
        lead[hit] = float(k)

    valid_r12 = np.isfinite(r12) & (r12 > 1e-6)
    dev = np.zeros(frame.height, dtype=np.float64)
    np.divide(y0 - r12, r12, out=dev, where=valid_r12)
    return frame.with_columns(
        pl.Series("_dev_roll12", dev, dtype=pl.Float64),
        pl.Series("onset_valid", valid_base, dtype=pl.Boolean),
        pl.Series("onset_label", onset, dtype=pl.Float64),
        pl.Series("onset_lead_weeks", lead, dtype=pl.Float64),
    ).drop([f"_fut_{k}" for k in range(1, horizon_weeks + 1)])


@dataclass(frozen=True)
class OnsetFoldMetrics:
    """Métricas de avaliação de uma fold do detector causal de onset (H2)."""

    eval_year: int
    n_valid: int
    prevalence: float
    pr_auc: float
    precision: float
    recall: float
    recall_lead_ge_2: float
    lead_time_median: float
    false_alarm_rate: float
    flagged: int
    true_onsets: int
    threshold: float


class OnsetSurgeDetector:
    """Classificador probabilístico calibrado de onset de surto (`train <= y-2`, `cal = y-1`)."""

    def __init__(
        self,
        *,
        feature_cols: Sequence[str] = ONSET_BASE_FEATURES,
        target_precision: float = 0.60,
        max_iter: int = 120,
        max_depth: int = 4,
        random_state: int = 42,
    ) -> None:
        if any(c.endswith("_final") for c in feature_cols):
            raise DataContractError(
                "OnsetSurgeDetector bloqueia colunas consolidadas '*_final' como features."
            )
        self._feature_cols = tuple(feature_cols)
        self._target_precision = float(target_precision)
        self._clf = HistGradientBoostingClassifier(
            max_iter=max_iter,
            max_depth=max_depth,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=random_state,
        )
        from previsao_leitos.demand.surge_calibration import RollingPlattCalibrator

        self._calibrator: RollingPlattCalibrator = RollingPlattCalibrator(l2_reg=1e-2)
        self._threshold: float = 0.5
        self._used_cols: tuple[str, ...] = ()
        self._fitted: bool = False

    def _design_cols(self, df: pl.DataFrame, target_col: str) -> tuple[str, ...]:
        cols: list[str] = []
        if not target_col.endswith("_final"):
            cols.extend([target_col, "_dev_roll12", "_slope_2w"])
        cols.extend(["_week_sin", "_week_cos"])
        cols.extend(
            c for c in self._feature_cols if c in df.columns and not c.endswith("_final")
        )
        return tuple(dict.fromkeys(cols))

    def fit(
        self,
        train_df: pl.DataFrame,
        cal_df: pl.DataFrame,
        *,
        target_col: str,
    ) -> OnsetSurgeDetector:
        tr = train_df.filter(pl.col("onset_valid"))
        cal = cal_df.filter(pl.col("onset_valid"))
        if tr.height < 20 or cal.height < 10:
            raise DataContractError("Dados insuficientes para ajustar OnsetSurgeDetector.")

        self._used_cols = self._design_cols(tr, target_col)
        x_tr = tr.select(list(self._used_cols)).fill_null(0.0).to_numpy().astype(np.float64)
        y_tr = tr["onset_label"].to_numpy().astype(int)
        if len(np.unique(y_tr)) < 2:
            raise DataContractError("Treino de onset contém apenas uma classe.")

        self._clf.fit(x_tr, y_tr)
        x_cal = cal.select(list(self._used_cols)).fill_null(0.0).to_numpy().astype(np.float64)
        y_cal = cal["onset_label"].to_numpy().astype(np.float64)
        raw_cal = np.asarray(self._clf.predict_proba(x_cal)[:, 1], dtype=np.float64)

        if len(np.unique(y_cal.astype(int))) >= 2:
            self._calibrator.fit(raw_cal, y_cal)
            p_cal = self._calibrator.transform(raw_cal)
        else:
            p_cal = raw_cal

        # Seleciona menor limiar que atinge target_precision em cal_df (maximiza recall)
        best_thr = 0.5
        best_rec = -1.0
        for thr in np.linspace(0.05, 0.95, 37):
            flag = p_cal >= thr
            n_flag = int(np.sum(flag))
            if n_flag == 0:
                continue
            tp = int(np.sum(flag & (y_cal > 0.5)))
            prec = tp / n_flag
            rec = tp / max(int(np.sum(y_cal > 0.5)), 1)
            if prec >= self._target_precision and rec > best_rec:
                best_rec = rec
                best_thr = float(thr)
        if best_rec < 0.0:
            # Fallback conservador: quantil 95 da probabilidade de calibração
            best_thr = float(np.quantile(p_cal, 0.95))

        self._threshold = best_thr
        self._fitted = True
        return self

    def predict_proba(self, df: pl.DataFrame) -> np.ndarray:
        if not self._fitted:
            raise DataContractError("OnsetSurgeDetector não foi ajustado.")
        x = df.select(list(self._used_cols)).fill_null(0.0).to_numpy().astype(np.float64)
        raw = np.asarray(self._clf.predict_proba(x)[:, 1], dtype=np.float64)
        if self._calibrator._fitted:
            return np.asarray(self._calibrator.transform(raw), dtype=np.float64)
        return raw

    def evaluate(self, eval_df: pl.DataFrame, *, eval_year: int) -> OnsetFoldMetrics:
        ev = eval_df.filter(pl.col("onset_valid"))
        y = ev["onset_label"].to_numpy().astype(np.float64)
        lead = ev["onset_lead_weeks"].to_numpy().astype(np.float64)
        probs = self.predict_proba(ev)
        flag = probs >= self._threshold

        y_bin = y > 0.5
        n_pos = int(np.sum(y_bin))
        n_neg = int(np.sum(~y_bin))
        tp = int(np.sum(flag & y_bin))
        fp = int(np.sum(flag & ~y_bin))
        pr_auc = (
            float(average_precision_score(y_bin.astype(int), probs)) if n_pos > 0 else float("nan")
        )
        prec = tp / max(tp + fp, 1)
        rec = tp / max(n_pos, 1)
        far = fp / max(n_neg, 1)

        lead_ge2_mask = y_bin & np.isfinite(lead) & (lead >= 2.0)
        n_ge2 = int(np.sum(lead_ge2_mask))
        rec_ge2 = int(np.sum(flag & lead_ge2_mask)) / max(n_ge2, 1) if n_ge2 > 0 else 0.0

        hit_leads = lead[flag & y_bin & np.isfinite(lead)]
        lead_med = float(np.median(hit_leads)) if hit_leads.size > 0 else float("nan")

        return OnsetFoldMetrics(
            eval_year=eval_year,
            n_valid=int(ev.height),
            prevalence=float(n_pos / max(ev.height, 1)),
            pr_auc=pr_auc,
            precision=prec,
            recall=rec,
            recall_lead_ge_2=rec_ge2,
            lead_time_median=lead_med,
            false_alarm_rate=far,
            flagged=int(np.sum(flag)),
            true_onsets=n_pos,
            threshold=self._threshold,
        )


def run_causal_onset_backtest(
    panel: pl.DataFrame,
    *,
    target_col: str,
    eval_years: Sequence[int] = (2019, 2020, 2021, 2022, 2023, 2024),
    feature_cols: Sequence[str] = ONSET_BASE_FEATURES,
    surge_multiplier: float = 1.15,
    min_baseline: float = 1.0,
    target_precision: float = 0.60,
    seed: int = 42,
    holdout_year: int | None = None,
) -> pl.DataFrame:
    """Executa backtest causal 6-fold (`train <= y-2`, `cal = y-1`, `eval = y`) para H2."""
    policy_holdout = SplitPolicy().holdout_year if holdout_year is None else holdout_year
    if any(yr >= policy_holdout for yr in eval_years):
        raise DataContractError(f"eval_years atinge o holdout ({policy_holdout}).")

    labeled = build_causal_onset_frame(
        panel.filter(pl.col("ano_epi") < policy_holdout),
        target_col=target_col,
        surge_multiplier=surge_multiplier,
        min_baseline=min_baseline,
    )
    rows: list[dict[str, object]] = []
    for yr in eval_years:
        # Corte causal estrito: rótulo não pode ler além do fim do respectivo split
        tr = labeled.filter(
            (pl.col("ano_epi") <= yr - 2) & (pl.col("label_max_year") <= yr - 2)
        )
        cal = labeled.filter(
            (pl.col("ano_epi") == yr - 1) & (pl.col("label_max_year") <= yr - 1)
        )
        ev = labeled.filter(
            (pl.col("ano_epi") == yr) & (pl.col("label_max_year") <= yr)
        )
        det = OnsetSurgeDetector(
            feature_cols=feature_cols,
            target_precision=target_precision,
            random_state=seed,
        ).fit(tr, cal, target_col=target_col)
        m = det.evaluate(ev, eval_year=yr)
        rows.append(m.__dict__)
    return pl.DataFrame(rows)
