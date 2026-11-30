"""Auditoria autograd fp32 de monotonicidade e gerador causal out-of-fold (F03.1)."""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass

import lightning as L
import numpy as np
import polars as pl
import torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from previsao_leitos.domain import DataContractError
from previsao_leitos.hydrology.calibration import TemperatureScaler
from previsao_leitos.hydrology.dataset import DatasetFreq, IndexedHydroSequenceDataset
from previsao_leitos.hydrology.device import (
    DeviceRequest,
    release_gpu_memory,
    resolve_accelerator,
)
from previsao_leitos.hydrology.model import HydroFiLMMonotonicNet, HydroLightningModule


@dataclass(frozen=True)
class NeuralHydroOofReport:
    """Metadados auditáveis da execução OOF causal real de HydroFiLM-ENSO."""

    backend: str
    device_name: str | None
    n_folds: int
    seeds: tuple[int, ...]
    autograd_violation_rate: float
    elapsed_seconds: float
    peak_vram_mb: float
    corr_rain_severity: float
    temperature: float


def audit_autograd_monotonicity(
    net: HydroFiLMMonotonicNet,
    *,
    x_dyn: torch.Tensor,
    x_ctx: torch.Tensor,
    x_mono_pos: torch.Tensor,
    x_mono_neg: torch.Tensor,
    x_enso: torch.Tensor | None = None,
) -> float:
    """Audita em fp32 via torch.autograd.grad a taxa de violação monotônica em ambas as cabeças.

    Move automaticamente todos os tensores para o dispositivo do modelo (`next(net.parameters())`)
    e desativa `autocast` para evitar underflow numérico em mixed precision.
    """
    was_training = net.training
    net.eval()
    param = next(net.parameters(), None)
    dev = param.device if param is not None else x_dyn.device

    dyn_in = x_dyn.detach().to(device=dev, dtype=torch.float32)
    ctx_in = x_ctx.detach().to(device=dev, dtype=torch.float32)
    pos_in = x_mono_pos.detach().to(device=dev, dtype=torch.float32).clone().requires_grad_(True)
    neg_in = x_mono_neg.detach().to(device=dev, dtype=torch.float32).clone().requires_grad_(True)
    enso_in = (
        x_enso.detach().to(device=dev, dtype=torch.float32) if x_enso is not None else None
    )

    device_type = "cuda" if dev.type == "cuda" else "cpu"
    with torch.amp.autocast(device_type=device_type, enabled=False):
        logits, sev = net(dyn_in, ctx_in, pos_in, neg_in, x_enso=enso_in)
        g_pos_l, g_neg_l = torch.autograd.grad(
            logits.sum(), (pos_in, neg_in), retain_graph=True
        )
        g_pos_s, g_neg_s = torch.autograd.grad(sev.sum(), (pos_in, neg_in))

    violations = (
        int((g_pos_l < -1e-7).sum().item())
        + int((g_pos_s < -1e-7).sum().item())
        + int((g_neg_l > 1e-7).sum().item())
        + int((g_neg_s > 1e-7).sum().item())
    )
    total = int(g_pos_l.numel() + g_pos_s.numel() + g_neg_l.numel() + g_neg_s.numel())
    if was_training:
        net.train()
    return float(violations / max(total, 1))


def audit_dataset_autograd_monotonicity(
    net: HydroFiLMMonotonicNet,
    dataset: IndexedHydroSequenceDataset,
    *,
    batch_size: int = 256,
) -> float:
    """Audita via autograd fp32 sobre 100% do dataset (nunca apenas batch0)."""
    if len(dataset) == 0:
        raise DataContractError("audit_dataset_autograd_monotonicity: dataset vazio.")
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    total_viol = 0.0
    total_samples = 0
    for batch in loader:
        n_b = int(batch["x_dyn"].shape[0])
        rate_b = audit_autograd_monotonicity(
            net,
            x_dyn=batch["x_dyn"],
            x_ctx=batch["x_ctx"],
            x_mono_pos=batch["x_mono_pos"],
            x_mono_neg=batch["x_mono_neg"],
            x_enso=batch.get("x_enso"),
        )
        total_viol += rate_b * n_b
        total_samples += n_b
    return float(total_viol / max(total_samples, 1))


def _predict_module_on_dataset(
    module: HydroLightningModule,
    dataset: IndexedHydroSequenceDataset,
    *,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Inferência determinística movendo tensores para `module.device`."""
    module.eval()
    dev = module.device
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    logits_all: list[np.ndarray] = []
    sev_all: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            x_dyn = batch["x_dyn"].to(dev)
            x_ctx = batch["x_ctx"].to(dev)
            x_pos = batch["x_mono_pos"].to(dev)
            x_neg = batch["x_mono_neg"].to(dev)
            x_enso = batch["x_enso"].to(dev) if "x_enso" in batch else None
            lg, sv = module(x_dyn, x_ctx, x_pos, x_neg, x_enso=x_enso)
            logits_all.append(lg.detach().cpu().numpy().astype(np.float64))
            sev_all.append(sv.detach().cpu().numpy().astype(np.float64))
    return np.concatenate(logits_all), np.concatenate(sev_all)


def derive_causal_hydro_fold_targets(
    panel_df: pl.DataFrame,
    *,
    fold_train_end_year: int,
    entity_col: str = "nome_regiao_saude",
    rain_col: str = "chuva_sem_mm",
    api_col: str = "api_max_sem",
    upstream_api_col: str = "api_montante_pond",
    remanso_col: str = "remanso_lagunar_idx",
    horizon_weeks: int = 2,
    freq: DatasetFreq = "weekly",
    date_col: str = "data",
) -> pl.DataFrame:
    """Deriva contexto pluviométrico, z-scores e alvo futuro em `<= fold_train_end_year`."""
    if horizon_weeks < 1:
        raise DataContractError(f"horizon_weeks deve ser >= 1 (recebido {horizon_weeks}).")
    required = [
        entity_col,
        "ano_epi",
        "semana_epi",
        rain_col,
        api_col,
        upstream_api_col,
        remanso_col,
    ]
    if freq == "daily":
        required.append(date_col)
    missing = [c for c in required if c not in panel_df.columns]
    if missing:
        raise DataContractError(
            f"Colunas ausentes para derivação causal de alvos hidrológicos: {missing}"
        )

    drop_existing = [
        c
        for c in (
            "ctx_rain_mean",
            "ctx_rain_std",
            "_hydro_sev_t",
            "y_sev_t2",
            "target_ano_epi",
            "y_event_t2",
        )
        if c in panel_df.columns
    ]
    clean = panel_df.drop(drop_existing) if drop_existing else panel_df
    sort_cols = (
        [entity_col, date_col]
        if freq == "daily" and date_col in clean.columns
        else [entity_col, "ano_epi", "semana_epi"]
    )
    ordered = clean.sort(sort_cols)

    fit_stats = ordered.filter(pl.col("ano_epi") <= fold_train_end_year)
    if fit_stats.is_empty():
        raise DataContractError(
            f"Nenhuma linha em ano_epi <= {fold_train_end_year} para derivar estatísticas causais."
        )

    ctx_stats = fit_stats.group_by(entity_col).agg(
        pl.col(rain_col).mean().alias("ctx_rain_mean"),
        pl.col(rain_col).std().fill_null(1.0).alias("ctx_rain_std"),
    )

    def _z_stats(col: str) -> tuple[float, float]:
        mu_raw = fit_stats.select(pl.col(col).mean()).item()
        sd_raw = fit_stats.select(pl.col(col).std()).item()
        mu = float(mu_raw) if mu_raw is not None and np.isfinite(float(mu_raw)) else 0.0
        sd_val = float(sd_raw) if sd_raw is not None and np.isfinite(float(sd_raw)) else 1.0
        return mu, sd_val if sd_val > 1e-8 else 1.0

    m_api, s_api = _z_stats(api_col)
    m_up, s_up = _z_stats(upstream_api_col)
    m_rem, s_rem = _z_stats(remanso_col)

    ordered = (
        ordered.join(ctx_stats, on=entity_col, how="left")
        .with_columns(
            pl.col("ctx_rain_mean").fill_null(0.0),
            pl.col("ctx_rain_std").fill_null(1.0),
            (
                (pl.col(api_col) - m_api) / s_api
                + (pl.col(upstream_api_col) - m_up) / s_up
                + 0.5 * (pl.col(remanso_col) - m_rem) / s_rem
            ).alias("_hydro_sev_t"),
        )
        .with_columns(
            pl.col("_hydro_sev_t").shift(-horizon_weeks).over(entity_col).alias("y_sev_t2"),
            pl.col("ano_epi").shift(-horizon_weeks).over(entity_col).alias("target_ano_epi"),
        )
    )

    train_targets = ordered.filter(
        (pl.col("target_ano_epi") <= fold_train_end_year) & pl.col("y_sev_t2").is_not_null()
    )
    if not train_targets.is_empty():
        p90_raw = train_targets.select(pl.col("y_sev_t2").quantile(0.90)).item()
    else:
        p90_raw = ordered.filter(pl.col("ano_epi") <= fold_train_end_year).select(
            pl.col("_hydro_sev_t").quantile(0.90)
        ).item()
    sev_p90_train = float(p90_raw) if p90_raw is not None else 0.0

    return ordered.with_columns(
        (pl.col("y_sev_t2") >= sev_p90_train).cast(pl.Float32).alias("y_event_t2")
    )


def generate_neural_hydro_oof_predictions(
    panel_df: pl.DataFrame,
    *,
    entity_col: str,
    dyn_cols: Sequence[str],
    ctx_cols: Sequence[str],
    mono_pos_cols: Sequence[str],
    mono_neg_cols: Sequence[str],
    event_col: str,
    severity_col: str,
    enso_cols: Sequence[str] = (),
    train_end_year: int = 2022,
    cal_year: int = 2023,
    seq_len: int = 8,
    freq: DatasetFreq = "weekly",
    date_col: str = "data",
    sample_mask_col: str | None = None,
    max_epochs: int = 8,
    batch_size: int = 128,
    hidden_dim: int = 32,
    num_heads: int = 4,
    learning_rate: float = 1.5e-3,
    seeds: Sequence[int] = (42, 137, 2024),
    requested_device: DeviceRequest = "auto",
    preload_vram: bool = False,
    rain_col_for_corr: str = "chuva_montante_multihop",
    log_progress: bool = False,
    target_year_col: str | None = "target_ano_epi",
    derive_targets_per_fold: bool = False,
    horizon_weeks: int = 2,
    holdout_year: int = 2026,
    allow_holdout: bool = False,
) -> tuple[pl.DataFrame, NeuralHydroOofReport]:
    """Treina `HydroFiLMMonotonicNet` em folds anuais expansivos estritamente causais (multi-seed).

    Agenda causal unificada por ano-alvo `yr`:
    - `yr == years[0]`: fallback inicial sem calibração futura (`sigmoid(-2.0)`, `sev = 0.0`).
    - `yr == years[1]`: treina em `target_ano_epi <= years[0]` e pontua `yr` sem escalador futuro.
    - `yr >= years[2]`: treina em `target_ano_epi <= yr - 2`, calibra `TemperatureScaler`
      exclusivamente sobre previsões out-of-sample em `target_ano_epi == yr - 1` desse fold,
      e pontua `ano_epi == yr` (incluindo semanas finais sem alvo realizado).
    """
    del train_end_year, cal_year
    t0 = time.perf_counter()

    years = sorted(int(y) for y in panel_df["ano_epi"].unique().to_list())
    if years and max(years) >= holdout_year and not allow_holdout:
        raise DataContractError(
            f"Acesso bloqueado ao holdout ({holdout_year}): painel contém ano {max(years)}."
        )
    if len(years) < 2:
        raise DataContractError("F03.1 OOF neural requer ao menos 2 anos distintos no painel.")

    if derive_targets_per_fold:
        required = [
            entity_col,
            "ano_epi",
            "semana_epi",
            "chuva_sem_mm",
            "api_max_sem",
            "api_montante_pond",
            "remanso_lagunar_idx",
            *dyn_cols,
            *enso_cols,
            *mono_pos_cols,
            *mono_neg_cols,
        ]
    else:
        required = [
            entity_col,
            "ano_epi",
            "semana_epi",
            event_col,
            severity_col,
            *dyn_cols,
            *ctx_cols,
            *enso_cols,
            *mono_pos_cols,
            *mono_neg_cols,
        ]
    missing = [c for c in required if c not in panel_df.columns]
    if missing:
        raise DataContractError(f"Colunas ausentes para OOF neural F03.1: {missing}")

    spec = resolve_accelerator(prefer_gpu=True, requested_device=requested_device)
    if spec.accelerator == "gpu" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    # Reduz banners repetitivos por fold sem suprimir warnings Python
    logging.getLogger("lightning.pytorch").setLevel(logging.WARNING)
    logging.getLogger("lightning.fabric").setLevel(logging.WARNING)
    logging.getLogger("lightning_fabric").setLevel(logging.WARNING)

    scale_cols = (*dyn_cols, *ctx_cols, *enso_cols)
    key_cols = [entity_col, "ano_epi", "semana_epi"]
    sort_cols = (
        [entity_col, date_col]
        if freq == "daily" and date_col in panel_df.columns
        else key_cols
    )
    ordered_base = panel_df.sort(sort_cols)

    pred_records: list[pl.DataFrame] = []
    max_autograd_viol = 0.0
    n_folds_run = 0
    temperatures: list[float] = []
    total_folds = len(years) - 1

    def _standardize_frames(
        fit_df: pl.DataFrame, *others: pl.DataFrame | None
    ) -> tuple[pl.DataFrame, list[pl.DataFrame | None]]:
        exprs: list[pl.Expr] = []
        for col in scale_cols:
            arr = fit_df[col].fill_null(0.0).to_numpy().astype(np.float64)
            finite = arr[np.isfinite(arr)]
            mu = float(np.mean(finite)) if finite.size > 0 else 0.0
            sd = float(np.std(finite)) if finite.size > 1 else 1.0
            sd = sd if sd > 1e-8 else 1.0
            exprs.append(((pl.col(col).fill_null(mu).cast(pl.Float64) - mu) / sd).alias(col))
        return fit_df.with_columns(exprs), [
            None if df is None else df.with_columns(exprs) for df in others
        ]

    def _fit_and_score_fold(
        fit_raw: pl.DataFrame,
        cal_raw: pl.DataFrame | None,
        score_raw: pl.DataFrame,
        *,
        target_year: int,
        fold_cal_year: int | None,
        cal_filter_col: str,
    ) -> pl.DataFrame | None:
        nonlocal max_autograd_viol, n_folds_run
        if fit_raw.is_empty() or score_raw.is_empty():
            return None

        fit_sc, [cal_sc, score_sc] = _standardize_frames(fit_raw, cal_raw, score_raw)
        assert score_sc is not None
        dev_preload = spec.device_str if (preload_vram and spec.accelerator == "gpu") else None

        ds_tr = IndexedHydroSequenceDataset(
            fit_sc,
            entity_col=entity_col,
            dyn_cols=dyn_cols,
            ctx_cols=ctx_cols,
            enso_cols=enso_cols,
            mono_pos_cols=mono_pos_cols,
            mono_neg_cols=mono_neg_cols,
            event_col=event_col,
            severity_col=severity_col,
            seq_len=seq_len,
            freq=freq,
            date_col=date_col,
            sample_mask_col=sample_mask_col,
            preload_device=dev_preload,
            require_finite_target=True,
        )
        ds_sc = IndexedHydroSequenceDataset(
            score_sc,
            entity_col=entity_col,
            dyn_cols=dyn_cols,
            ctx_cols=ctx_cols,
            enso_cols=enso_cols,
            mono_pos_cols=mono_pos_cols,
            mono_neg_cols=mono_neg_cols,
            event_col=event_col,
            severity_col=severity_col,
            seq_len=seq_len,
            freq=freq,
            date_col=date_col,
            sample_mask_col=sample_mask_col,
            preload_device=None,
            require_finite_target=False,
        )
        if len(ds_tr) < 16 or len(ds_sc) == 0:
            return None

        sc_meta = ds_sc.sample_metadata
        sc_yr_mask = (sc_meta["ano_epi"] == target_year).to_numpy()
        if not np.any(sc_yr_mask):
            return None

        ds_cal: IndexedHydroSequenceDataset | None = None
        cal_idx_mask = np.zeros(0, dtype=bool)
        cal_y_sel = np.zeros(0, dtype=np.float64)
        use_cal_scaler = False
        if cal_sc is not None and not cal_sc.is_empty() and fold_cal_year is not None:
            ds_cal = IndexedHydroSequenceDataset(
                cal_sc,
                entity_col=entity_col,
                dyn_cols=dyn_cols,
                ctx_cols=ctx_cols,
                enso_cols=enso_cols,
                mono_pos_cols=mono_pos_cols,
                mono_neg_cols=mono_neg_cols,
                event_col=event_col,
                severity_col=severity_col,
                seq_len=seq_len,
                freq=freq,
                date_col=date_col,
                sample_mask_col=sample_mask_col,
                preload_device=None,
                require_finite_target=True,
            )
            if len(ds_cal) > 0:
                cal_meta = ds_cal.sample_metadata
                cal_idx_mask = (cal_meta[cal_filter_col] == fold_cal_year).to_numpy()
                cal_y_sel = ds_cal.valid_y_event[cal_idx_mask].astype(np.float64)
                use_cal_scaler = (
                    int(np.sum(cal_idx_mask)) >= 10
                    and len(np.unique((cal_y_sel > 0.5).astype(int))) >= 2
                )

        logits_sc_seeds: list[np.ndarray] = []
        sev_sc_seeds: list[np.ndarray] = []
        logits_cal_seeds: list[np.ndarray] = []

        fold_t0 = time.perf_counter()
        for seed in seeds:
            L.seed_everything(int(seed), workers=True, verbose=False)
            module = HydroLightningModule(
                dyn_dim=len(dyn_cols),
                ctx_dim=len(ctx_cols),
                enso_dim=len(enso_cols),
                mono_pos_dim=len(mono_pos_cols),
                mono_neg_dim=len(mono_neg_cols),
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                learning_rate=learning_rate,
                pos_weight=1.0,
            )
            trainer = L.Trainer(
                max_epochs=max_epochs,
                accelerator=spec.accelerator,
                devices=1,
                precision=spec.precision,
                logger=False,
                enable_checkpointing=False,
                enable_progress_bar=False,
                enable_model_summary=False,
                deterministic="warn" if spec.deterministic_mode == "warn" else True,
            )
            trainer.fit(
                module,
                train_dataloaders=DataLoader(ds_tr, batch_size=batch_size, shuffle=True),
            )

            module.to(torch.device(spec.device_str))
            lg_s, sv_s = _predict_module_on_dataset(module, ds_sc, batch_size=256)
            viol = audit_dataset_autograd_monotonicity(module.net, ds_sc, batch_size=256)
            max_autograd_viol = max(max_autograd_viol, viol)

            logits_sc_seeds.append(lg_s)
            sev_sc_seeds.append(np.maximum(0.0, sv_s))
            if use_cal_scaler and ds_cal is not None:
                lg_c, _ = _predict_module_on_dataset(module, ds_cal, batch_size=256)
                logits_cal_seeds.append(lg_c)

            del trainer, module
            release_gpu_memory()

        logits_sc_mean = np.mean(logits_sc_seeds, axis=0)[sc_yr_mask]
        sev_sc_mean = np.mean(sev_sc_seeds, axis=0)[sc_yr_mask]

        if use_cal_scaler and logits_cal_seeds:
            logits_cal_mean = np.mean(logits_cal_seeds, axis=0)[cal_idx_mask]
            scaler = TemperatureScaler().fit(logits_cal_mean, cal_y_sel)
            probs_yr = scaler.predict_proba(logits_sc_mean)
            temperatures.append(float(scaler.temperature))
        else:
            probs_yr = 1.0 / (1.0 + np.exp(-np.clip(logits_sc_mean, -30.0, 30.0)))

        n_folds_run += 1
        if log_progress:
            fold_dt = time.perf_counter() - fold_t0
            t_str = f"{temperatures[-1]:.3f}" if temperatures and use_cal_scaler else "raw"
            print(
                f"[F03.1 OOF] Fold {n_folds_run}/{total_folds} "
                f"(alvo={target_year}, cal={fold_cal_year}, tr={len(ds_tr):,}, "
                f"sc={int(np.sum(sc_yr_mask)):,}, T={t_str}) "
                f"ok em {fold_dt:.1f}s (viol={max_autograd_viol:.4f})",
                flush=True,
            )

        return (
            sc_meta.filter(pl.col("ano_epi") == target_year)
            .select(key_cols)
            .with_columns(
                pl.Series("_oof_prob", probs_yr, dtype=pl.Float64),
                pl.Series("_oof_sev", sev_sc_mean, dtype=pl.Float64),
            )
        )

    for yr in years[1:]:
        if yr == years[1]:
            fold_train_end = years[0]
            fold_cal_year: int | None = None
        else:
            fold_train_end = yr - 2
            fold_cal_year = yr - 1

        fold_base = ordered_base.filter(pl.col("ano_epi") <= yr)
        if derive_targets_per_fold:
            fold_base = derive_causal_hydro_fold_targets(
                fold_base,
                fold_train_end_year=fold_train_end,
                entity_col=entity_col,
                horizon_weeks=horizon_weeks,
                freq=freq,
                date_col=date_col,
            )

        has_target_yr = target_year_col is not None and target_year_col in fold_base.columns
        yr_filter_col = (
            target_year_col if (has_target_yr and target_year_col is not None) else "ano_epi"
        )

        fit_raw = fold_base.filter(pl.col(yr_filter_col) <= fold_train_end)
        cal_raw = (
            fold_base.filter(
                (pl.col("ano_epi") >= fold_train_end) & (pl.col(yr_filter_col) <= fold_cal_year)
            )
            if fold_cal_year is not None
            else None
        )
        ctx_start_year = fold_cal_year if fold_cal_year is not None else fold_train_end
        score_raw = fold_base.filter(
            (pl.col("ano_epi") >= ctx_start_year) & (pl.col("ano_epi") <= yr)
        )

        fold_out = _fit_and_score_fold(
            fit_raw,
            cal_raw,
            score_raw,
            target_year=yr,
            fold_cal_year=fold_cal_year,
            cal_filter_col=yr_filter_col,
        )
        if fold_out is not None and not fold_out.is_empty():
            pred_records.append(fold_out)

    target_base = (
        ordered_base.filter(pl.col(sample_mask_col).fill_null(False))
        if (freq == "daily" and sample_mask_col is not None)
        else ordered_base
    )

    fallback_prob = float(1.0 / (1.0 + np.exp(2.0)))
    if pred_records:
        all_preds = pl.concat(pred_records).unique(subset=key_cols, keep="last")
        merged = target_base.join(all_preds, on=key_cols, how="left")
    else:
        merged = target_base.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("_oof_prob"),
            pl.lit(None, dtype=pl.Float64).alias("_oof_sev"),
        )

    probs = merged["_oof_prob"].fill_null(fallback_prob).to_numpy().astype(np.float64)
    sev_arr = np.maximum(0.0, merged["_oof_sev"].fill_null(0.0).to_numpy().astype(np.float64))

    corr_val = 0.0
    if rain_col_for_corr in merged.columns:
        rain_arr = merged[rain_col_for_corr].fill_null(0.0).to_numpy().astype(np.float64)
        valid_c = merged["_oof_sev"].is_not_null().to_numpy() & np.isfinite(rain_arr)
        if (
            int(np.sum(valid_c)) > 5
            and np.std(rain_arr[valid_c]) > 1e-8
            and np.std(sev_arr[valid_c]) > 1e-8
        ):
            corr_val = float(np.corrcoef(rain_arr[valid_c], sev_arr[valid_c])[0, 1])

    peak_vram_mb = 0.0
    if spec.accelerator == "gpu" and torch.cuda.is_available():
        peak_vram_mb = float(torch.cuda.max_memory_allocated() / (1024 * 1024))

    temp_val = float(temperatures[-1]) if temperatures else 1.0
    enriched = merged.drop(["_oof_prob", "_oof_sev"]).with_columns(
        pl.Series("prob_enchente_f03_oof", probs, dtype=pl.Float64),
        pl.Series("severidade_hidro_f03_oof", sev_arr, dtype=pl.Float64),
    )
    report = NeuralHydroOofReport(
        backend=spec.backend,
        device_name=spec.device_name,
        n_folds=n_folds_run,
        seeds=tuple(int(s) for s in seeds),
        autograd_violation_rate=round(max_autograd_viol, 8),
        elapsed_seconds=round(time.perf_counter() - t0, 3),
        peak_vram_mb=round(peak_vram_mb, 2),
        corr_rain_severity=round(corr_val, 6),
        temperature=round(temp_val, 4),
    )
    return enriched, report


def generate_causal_hydro_oof_predictions(
    panel_df: pl.DataFrame,
    *,
    feature_cols: Sequence[str],
    event_col: str,
    severity_col: str,
    train_end_year: int = 2022,
    cal_year: int = 2023,
    target_year_col: str | None = "target_ano_epi",
    holdout_year: int = 2026,
    allow_holdout: bool = False,
) -> pl.DataFrame:
    """Baseline rápido linear out-of-fold estritamente causal por fold (sem calibração futura)."""
    del train_end_year, cal_year
    required = ["ano_epi", event_col, severity_col, *feature_cols]
    missing = [c for c in required if c not in panel_df.columns]
    if missing:
        raise DataContractError(f"Colunas ausentes para OOF hidrológico F03.1: {missing}")

    years = sorted(int(y) for y in panel_df["ano_epi"].unique().to_list())
    if years and max(years) >= holdout_year and not allow_holdout:
        raise DataContractError(
            f"Acesso bloqueado ao holdout ({holdout_year}): painel contém ano {max(years)}."
        )
    if len(years) < 2:
        raise DataContractError("F03.1 OOF requer ao menos 2 anos distintos no painel.")

    x_all = (
        panel_df.select(list(feature_cols))
        .fill_null(0.0)
        .to_numpy()
        .astype(np.float64, copy=False)
    )
    y_ev_all = panel_df[event_col].fill_null(0.0).to_numpy().astype(np.float64, copy=False)
    y_sev_all = panel_df[severity_col].fill_null(0.0).to_numpy().astype(np.float64, copy=False)
    yr_all = panel_df["ano_epi"].to_numpy()
    has_target_yr = target_year_col is not None and target_year_col in panel_df.columns
    target_yr_all = (
        panel_df[target_year_col].fill_null(999_999).to_numpy()
        if (has_target_yr and target_year_col is not None)
        else yr_all
    )

    oof_probs = np.full(panel_df.height, 1.0 / (1.0 + np.exp(2.0)), dtype=np.float64)
    oof_sev = np.zeros(panel_df.height, dtype=np.float64)

    def _fit_fold_models(
        fit_mask: np.ndarray,
    ) -> tuple[Pipeline | float, Pipeline]:
        x_tr = x_all[fit_mask]
        y_ev_tr = (y_ev_all[fit_mask] > 0.5).astype(int)
        y_sev_tr = y_sev_all[fit_mask]

        if len(np.unique(y_ev_tr)) < 2:
            p_const = float(np.clip(np.mean(y_ev_tr), 1e-4, 1.0 - 1e-4))
            clf_or_const: Pipeline | float = float(np.log(p_const / (1.0 - p_const)))
        else:
            clf = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("lr", LogisticRegression(C=1.0, max_iter=500)),
                ]
            )
            clf.fit(x_tr, y_ev_tr)
            clf_or_const = clf

        reg = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=5.0))])
        reg.fit(x_tr, y_sev_tr)
        return clf_or_const, reg

    def _score_models(
        clf_or_const: Pipeline | float, reg: Pipeline, mask: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        x_te = x_all[mask]
        if isinstance(clf_or_const, float):
            logits_te = np.full(x_te.shape[0], clf_or_const, dtype=np.float64)
        else:
            logits_te = np.asarray(clf_or_const.decision_function(x_te), dtype=np.float64)
        sev_te = np.maximum(0.0, np.asarray(reg.predict(x_te), dtype=np.float64))
        return logits_te, sev_te

    for yr in years[1:]:
        pred_m = yr_all == yr
        if not np.any(pred_m):
            continue
        if yr == years[1]:
            fit_m = target_yr_all <= years[0]
            if not np.any(fit_m):
                continue
            clf_m, reg_m = _fit_fold_models(fit_m)
            logits_pred, sev_pred = _score_models(clf_m, reg_m, pred_m)
            oof_probs[pred_m] = 1.0 / (1.0 + np.exp(-np.clip(logits_pred, -30.0, 30.0)))
            oof_sev[pred_m] = sev_pred
        else:
            fold_train_end = yr - 2
            fold_cal_year = yr - 1
            fit_m = target_yr_all <= fold_train_end
            cal_m = target_yr_all == fold_cal_year
            if not np.any(fit_m):
                continue
            clf_m, reg_m = _fit_fold_models(fit_m)
            logits_pred, sev_pred = _score_models(clf_m, reg_m, pred_m)
            if (
                int(np.sum(cal_m)) >= 10
                and len(np.unique((y_ev_all[cal_m] > 0.5).astype(int))) >= 2
            ):
                logits_cal, _ = _score_models(clf_m, reg_m, cal_m)
                scaler = TemperatureScaler().fit(logits_cal, y_ev_all[cal_m])
                oof_probs[pred_m] = scaler.predict_proba(logits_pred)
            else:
                oof_probs[pred_m] = 1.0 / (1.0 + np.exp(-np.clip(logits_pred, -30.0, 30.0)))
            oof_sev[pred_m] = sev_pred

    return panel_df.with_columns(
        pl.Series("prob_enchente_f03_oof", oof_probs, dtype=pl.Float64),
        pl.Series("severidade_hidro_f03_oof", oof_sev, dtype=pl.Float64),
    )
