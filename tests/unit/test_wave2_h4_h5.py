"""Testes unitários e Prove-It para H4 (Ridge monotônico) e H5 (CUSUM/EWMA causal)."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from previsao_leitos.audit.model_benchmark import _count_shock_response_violations
from previsao_leitos.demand.modeling import make_modeling_splits
from previsao_leitos.demand.registry import get_candidate
from previsao_leitos.demand.wave2_models import (
    ChangePointStackedAgaciForecaster,
    ConstrainedMonotonicRidgeForecaster,
)
from previsao_leitos.domain import DataContractError
from previsao_leitos.geo import SplitPolicy


def _synthetic_panel() -> pl.DataFrame:
    rng = np.random.default_rng(123)
    rows: list[dict[str, object]] = []
    for ent_idx, (reg, bacia, cap) in enumerate(
        [("RegA", "guaiba", 120.0), ("RegB", "taquari", 80.0)]
    ):
        base = 200.0 + 50.0 * ent_idx
        for yr in range(2020, 2025):
            for wk in range(1, 53):
                rain = float(rng.uniform(0.0, 120.0))
                prob = float(np.clip(rain / 150.0, 0.0, 1.0))
                # Sinal propositalmente negativo para testar que a restrição monotônica bloqueia
                y = max(
                    10.0,
                    base + 20.0 * np.sin(2 * np.pi * wk / 52.0) - 8.0 * prob + rng.normal(0, 5),
                )
                rows.append(
                    {
                        "nome_regiao_saude": reg,
                        "bacia_id": bacia,
                        "ano_epi": yr,
                        "semana_epi": wk,
                        "chuva_sem_mm": rain,
                        "chuva_montante_multihop": rain * 1.1,
                        "api_max_sem": rain * 0.8,
                        "remanso_lagunar_idx": prob * 0.5,
                        "exposicao_aterro_ativa": prob * 0.4,
                        "prob_enchente_f03_oof": prob,
                        "severidade_hidro_f03_oof": prob * 2.0,
                        "el_nino_intensity": 0.5 if yr == 2024 else 0.0,
                        "enso_regime": "el_nino" if yr == 2024 else "neutro",
                        "frac_urbano": 0.3 + 0.1 * ent_idx,
                        "frac_floresta": 0.4 - 0.1 * ent_idx,
                        "indice_aterro_varzea": 0.2,
                        "cnes_uti_sus_leitos": cap,
                        "cnes_uti_exist_leitos": cap * 1.2,
                        "cnes_total_sus_leitos": cap * 4.0,
                        "uti_adulto_diarias": y,
                        "diarias_uti_total_ativas": y * 1.1,
                        "clinico_pacientes_dia": y * 3.0,
                        "respiratorio_pacientes_dia": y * 0.3,
                        "uti_adulto_internacoes": max(1.0, y / 10.0),
                        "clinico_internacoes": max(1.0, y / 4.0),
                        "respiratorio_internacoes": max(1.0, y / 20.0),
                    }
                )
    return pl.DataFrame(rows)


def test_h4_constrained_ridge_enforces_exact_monotonicity_even_on_adversarial_data() -> None:
    panel = _synthetic_panel()
    splits = make_modeling_splits(
        panel,
        target="uti_adulto",
        eval_year=2024,
        policy=SplitPolicy(
            train_end_year=2022, cal_year=2023, dev_audit_year=2024, holdout_year=2026
        ),
    )
    model = ConstrainedMonotonicRidgeForecaster(alpha=10.0).fit(
        splits.train_df, splits.feature_cols
    )
    assert _count_shock_response_violations(model, splits.eval_df, bump=0.25) == 0

    # Verifica coeficientes individuais >= 0 nas colunas positivas e <= 0 nas negativas
    coef = model.coef_[1:]
    for col, w in zip(splits.feature_cols, coef, strict=True):
        if col.startswith(("prob_enchente_f03", "chuva_montante_multihop", "api_max_sem")):
            assert w >= -1e-12, f"Coeficiente negativo indevido em {col}: {w}"
        if col.startswith("frac_floresta"):
            assert w <= 1e-12, f"Coeficiente positivo indevido em {col}: {w}"

    preds = model.predict_quantiles(splits.eval_df)
    assert (preds["pred_p10"] <= preds["pred_p50"]).all()
    assert (preds["pred_p50"] <= preds["pred_p90"]).all()
    assert (preds["pred_p90"] <= preds["pred_p95"]).all()
    assert (preds["pred_p10"] >= 0.0).all()


def test_h4_validation_errors() -> None:
    with pytest.raises(DataContractError, match="alpha"):
        ConstrainedMonotonicRidgeForecaster(alpha=-1.0)
    with pytest.raises(DataContractError, match="não foi ajustado"):
        _ = ConstrainedMonotonicRidgeForecaster().coef_


def test_h5_changepoint_stacked_is_strictly_causal_prove_it() -> None:
    """Prove-It C-09: perturbar semanas futuras de eval_df não altera previsões anteriores."""
    panel = _synthetic_panel()
    splits = make_modeling_splits(
        panel,
        target="uti_adulto",
        eval_year=2024,
        policy=SplitPolicy(
            train_end_year=2022, cal_year=2023, dev_audit_year=2024, holdout_year=2026
        ),
    )
    model = ChangePointStackedAgaciForecaster(
        weights=(0.0, 0.3, 0.6), thresholds=(0.1, 1.0), max_iter=30, max_depth=3, random_state=42
    )
    model.fit(splits.train_df, splits.feature_cols)
    model.fit_calibration(cal_df=splits.cal_df)
    # Força peso ativo para exercitar o caminho de blend causal no Prove-It
    model._w_max = 0.5
    model._tau = 0.2

    base = model.predict_quantiles_online(splits.eval_df)
    perturbed_eval = splits.eval_df.with_columns(
        pl.when(pl.col("target_semana_epi") >= 30)
        .then(pl.col("y_origin") * 5.0)
        .otherwise(pl.col("y_origin"))
        .alias("y_origin"),
        pl.when(pl.col("target_semana_epi") >= 30)
        .then(pl.col("target_y") * 5.0)
        .otherwise(pl.col("target_y"))
        .alias("target_y"),
    )
    pert = model.predict_quantiles_online(perturbed_eval)

    early_mask = (splits.eval_df["target_semana_epi"] <= 25).to_numpy()
    np.testing.assert_allclose(
        base["pred_p50"].to_numpy()[early_mask],
        pert["pred_p50"].to_numpy()[early_mask],
        rtol=0.0,
        atol=1e-12,
    )
    assert _count_shock_response_violations(model, splits.eval_df, bump=0.25) == 0


def test_h4_and_h5_registered_as_online_candidates() -> None:
    h4 = get_candidate("ridge_monotone_agaci")
    h5 = get_candidate("bocpd_stacked_agaci")
    assert h4.online is True
    assert h5.online is True
    assert h4.is_champion is False
    assert h5.is_champion is False
