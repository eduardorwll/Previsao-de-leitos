"""Testes da Task 1.3.x — registro de candidatos, splits e benchmark multi-modelo."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from previsao_leitos.audit.model_benchmark import run_benchmark
from previsao_leitos.demand.baselines import PersistenceForecaster
from previsao_leitos.demand.modeling import (
    TARGET_SPECS,
    make_modeling_splits,
    resolve_targets,
)
from previsao_leitos.demand.registry import (
    champion_spec,
    get_candidate,
    list_candidates,
    resolve_selection,
)
from previsao_leitos.domain import DataContractError


def _synthetic_panel(
    n_regions: int = 5,
    years: tuple[int, ...] = (2020, 2021, 2022, 2023, 2024),
) -> pl.DataFrame:
    """Painel sintético com todas as colunas exigidas pelo pipeline de modelagem."""
    rng = np.random.default_rng(11)
    rows: list[dict[str, object]] = []
    for i in range(n_regions):
        entity = f"Regiao_{i}"
        basin = f"Bacia_{i % 2}"
        cap = 300.0 if i % 2 == 0 else 80.0
        for year in years:
            for week in range(1, 53):
                season = 0.70 + 0.05 * np.sin(2.0 * np.pi * week / 52.0)
                rain = float(rng.uniform(0.0, 120.0))
                shock = float(min(1.0, rain / 200.0))
                rate = season + 0.10 * shock
                rows.append(
                    {
                        "nome_regiao_saude": entity,
                        "bacia_id": basin,
                        "ano_epi": year,
                        "semana_epi": week,
                        "uti_adulto_diarias": cap * 7.0 * rate,
                        "diarias_uti_total_ativas": cap * 7.0 * rate * 1.1,
                        "clinico_pacientes_dia": cap * 3.0 * rate,
                        "respiratorio_pacientes_dia": cap * 2.0 * rate,
                        "chuva_sem_mm": rain,
                        "chuva_montante_multihop": rain * 1.2,
                        "api_max_sem": rain * 0.8,
                        "remanso_lagunar_idx": shock * 0.5,
                        "exposicao_aterro_ativa": float(i % 3),
                        "prob_enchente_f03_oof": shock,
                        "severidade_hidro_f03_oof": shock * 2.0,
                        "el_nino_intensity": float(rng.normal(0.0, 0.5)),
                        "enso_regime": "neutro" if week % 3 else "el_nino",
                        "frac_urbano": 0.4 + 0.1 * i,
                        "frac_floresta": 0.2,
                        "indice_aterro_varzea": 0.1 * i,
                        "cnes_uti_sus_leitos": cap,
                        "cnes_total_sus_leitos": cap * 3.0,
                    }
                )
    return pl.DataFrame(rows)


def test_registry_exposes_all_candidates_and_champion() -> None:
    names = [spec.name for spec in list_candidates()]
    assert names[0] == "persistencia"
    assert "f041_mondrian" in names
    assert champion_spec().name == "gbdt_agaci"
    assert get_candidate("hierarchical_bayes").requires == ("pymc", "arviz")


def test_resolve_selection_supports_all_champion_baselines_and_list() -> None:
    assert len(resolve_selection("all")) == len(list_candidates())
    assert [s.name for s in resolve_selection("champion")] == ["gbdt_agaci"]
    assert all(s.family == "baseline" for s in resolve_selection("baselines"))
    assert [s.name for s in resolve_selection("persistencia,ridge_pooled")] == [
        "persistencia",
        "ridge_pooled",
    ]
    with pytest.raises(DataContractError):
        resolve_selection("modelo_inexistente")


def test_resolve_targets_covers_four_bed_targets() -> None:
    assert set(TARGET_SPECS) == {"uti_adulto", "uti_total", "clinico", "respiratorio"}
    assert len(resolve_targets("all")) == 4
    with pytest.raises(DataContractError):
        resolve_targets("uti_neonatal")


def test_baseline_predicts_ordered_quantiles_anchored_on_origin() -> None:
    panel = _synthetic_panel()
    splits = make_modeling_splits(panel, target="uti_adulto", eval_year=2024)
    model = PersistenceForecaster().fit(splits.train_df, splits.feature_cols)
    preds = model.predict_quantiles(splits.eval_df)

    assert preds.columns == ["pred_p10", "pred_p50", "pred_p90", "pred_p95"]
    p10 = preds["pred_p10"].to_numpy()
    p95 = preds["pred_p95"].to_numpy()
    assert np.all(p10 <= p95)
    assert np.all(p10 >= 0.0)
    origin = splits.eval_df["y_origin"].to_numpy()
    p50 = preds["pred_p50"].to_numpy()
    # A persistência em P50 é exatamente a âncora pura (y_origin), sem deslocamento residual.
    assert np.allclose(p50, np.maximum(origin, 0.0), atol=1e-9)


def test_splits_block_holdout_year() -> None:
    panel = _synthetic_panel(years=(2020, 2021, 2022, 2023, 2024, 2025, 2026))
    with pytest.raises(DataContractError, match="holdout"):
        make_modeling_splits(panel, target="uti_adulto", eval_year=2026)

    # 2025 exige truncamento obrigatório <= 44 enquanto G4 > 10% (ADR-0011 Emenda Opção A).
    with pytest.raises(DataContractError, match="44"):
        make_modeling_splits(panel, target="uti_adulto", eval_year=2025)
    with pytest.raises(DataContractError, match="44"):
        make_modeling_splits(panel, target="uti_adulto", eval_year=2025, eval_max_week=48)

    splits_25 = make_modeling_splits(panel, target="uti_adulto", eval_year=2025, eval_max_week=44)
    assert splits_25.eval_df.height > 0
    assert splits_25.eval_df["target_ano_epi"].max() == 2025
    assert splits_25.eval_df["target_semana_epi"].max() <= 44
    assert splits_25.cal_df["target_ano_epi"].max() == 2024
    assert 2023 in splits_25.train_df["target_ano_epi"].unique().to_list()


def test_splits_join_origin_metadata_for_conformal_grouping() -> None:
    panel = _synthetic_panel()
    splits = make_modeling_splits(panel, target="clinico", eval_year=2024)
    for frame in (splits.cal_df, splits.eval_df):
        assert "porte_regional" in frame.columns
        assert "enso_regime" in frame.columns
        assert "bacia_id" in frame.columns
    assert splits.eval_df["target_ano_epi"].max() == 2024
    assert splits.cal_df["target_ano_epi"].max() == 2023
    assert splits.train_df["target_ano_epi"].max() <= 2022


def test_benchmark_produces_metrics_predictions_and_decisions() -> None:
    panel = _synthetic_panel()
    splits = make_modeling_splits(panel, target="uti_adulto", eval_year=2024)
    result = run_benchmark(
        splits,
        run_id="unit-test",
        candidates="persistencia,sazonal_ingenuo,ridge_pooled,f041_core,gbdt_conformal,gbdt_agaci",
        n_boot=20,
        seed=7,
    )

    assert set(result.metrics["candidate"].to_list()) == {
        "persistencia",
        "sazonal_ingenuo",
        "ridge_pooled",
        "f041_core",
        "gbdt_conformal",
        "gbdt_agaci",
    }
    assert (result.metrics.filter(pl.col("status") == "ok").height) >= 3
    for column in ("mase_vs_pers", "pinball_p95", "cobertura_p10_p90", "monotonic_violations"):
        assert column in result.metrics.columns

    assert result.predictions.height > 0
    assert set(result.predictions.columns) >= {
        "entity",
        "target_week",
        "model",
        "observed",
        "pred_p50",
    }
    assert result.predictions["observed"].null_count() == 0
    assert result.predictions["pred_p50"].null_count() == 0

    # LGPD: nenhuma região publicada com menos de 5 semanas.
    if result.comparison.height:
        assert result.comparison["n_obs"].min() >= 5

    assert result.decisions.height >= 1
    assert set(result.decisions["decision"].to_list()) <= {
        "PROMOTE",
        "REJECT",
        "KEEP_CHAMPION",
    }


def test_benchmark_is_deterministic_for_same_seed() -> None:
    panel = _synthetic_panel()
    splits = make_modeling_splits(panel, target="uti_adulto", eval_year=2024)
    kwargs = {
        "run_id": "det",
        "candidates": "persistencia,f041_core",
        "n_boot": 10,
        "seed": 3,
    }
    first = run_benchmark(splits, **kwargs)
    second = run_benchmark(splits, **kwargs)
    key = ["candidate", "mae_p50", "mase_vs_pers", "pinball_p95"]
    assert first.metrics.select(key).equals(second.metrics.select(key))


def test_benchmark_marks_unavailable_candidate_instead_of_dropping_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataclasses import replace

    import previsao_leitos.demand.registry as registry

    panel = _synthetic_panel()
    splits = make_modeling_splits(panel, target="uti_adulto", eval_year=2024)
    unavailable = replace(
        get_candidate("hierarchical_bayes"), requires=("modulo_inexistente_xyz",)
    )
    monkeypatch.setitem(registry._BY_NAME, "hierarchical_bayes", unavailable)

    result = run_benchmark(
        splits,
        run_id="unavail",
        candidates=["persistencia", "hierarchical_bayes"],
        n_boot=10,
        seed=5,
    )
    status = result.metrics.filter(pl.col("candidate") == "hierarchical_bayes")["status"]
    assert status.to_list() == ["unavailable"]


def test_eligibility_requires_coverage_and_monotonicity() -> None:
    from previsao_leitos.audit.model_benchmark import summarize_eligibility

    metrics = pl.DataFrame(
        {
            "candidate": ["a", "b", "c"],
            "status": ["ok", "ok", "ok"],
            "mase_vs_pers": [0.99, 0.95, 1.10],
            "cobertura_p10_p90": [0.85, 0.70, 0.90],
            "monotonic_violations": [0, 0, 3],
            "delta_r2": [0.30, 0.10, 0.50],
            "sign_hit": [0.65, 0.55, 0.70],
        }
    )
    table = summarize_eligibility(metrics)
    flags = dict(zip(table["candidate"].to_list(), table["eligible"].to_list(), strict=True))
    assert flags == {"a": True, "b": False, "c": False}
    skill = dict(
        zip(table["candidate"].to_list(), table["predictive_skill"].to_list(), strict=True)
    )
    assert skill == {"a": True, "b": False, "c": True}
    # Elegíveis primeiro, depois por MASE.
    assert table["candidate"].to_list()[0] == "a"


def test_online_candidate_keeps_point_and_widens_intervals() -> None:
    panel = _synthetic_panel()
    splits = make_modeling_splits(panel, target="uti_adulto", eval_year=2024)
    result = run_benchmark(
        splits,
        run_id="online",
        candidates="gbdt_v1,gbdt_agaci",
        n_boot=10,
        seed=4,
    )
    preds = result.predictions.sort(["model", "entity", "target_week"])
    base = preds.filter(pl.col("model") == "gbdt_v1")
    online = preds.filter(pl.col("model") == "gbdt_agaci")
    assert base.height == online.height
    # P50 não é alterado pela calibração online; a meia-largura sim.
    assert np.allclose(base["pred_p50"].to_numpy(), online["pred_p50"].to_numpy(), atol=1e-9)
    width_base = (base["pred_p90"] - base["pred_p10"]).to_numpy()
    width_online = (online["pred_p90"] - online["pred_p10"]).to_numpy()
    assert not np.allclose(width_base, width_online)


def test_rolling_backtest_ranks_by_fold_median() -> None:
    from previsao_leitos.audit.backtest import run_rolling_backtest

    panel = _synthetic_panel()
    result = run_rolling_backtest(
        panel,
        target="uti_adulto",
        eval_years=(2023, 2024),
        candidates="persistencia,ridge_pooled,gbdt_v1",
        n_boot=5,
        seed=2,
    )
    assert result.summary.height == 3
    assert set(result.summary["candidate"].to_list()) == {
        "persistencia",
        "ridge_pooled",
        "gbdt_v1",
    }
    assert result.summary["mase_median"].is_finite().all()
    assert result.summary["mase_median"].to_list() == sorted(
        result.summary["mase_median"].to_list()
    )
    assert result.summary["n_folds"].to_list() == [2, 2, 2]
    assert set(result.fold_metrics["eval_year"].unique().to_list()) == {2023, 2024}
    for column in ("mase_macro", "peak_abs_weeks", "event_mae", "shape_corr"):
        assert column in result.fold_metrics.columns


def test_rolling_backtest_blocks_holdout_years() -> None:
    from previsao_leitos.audit.backtest import run_rolling_backtest

    panel = _synthetic_panel(years=(2020, 2021, 2022, 2023, 2024, 2025, 2026))
    with pytest.raises(DataContractError, match="holdout"):
        run_rolling_backtest(
            panel,
            target="uti_adulto",
            eval_years=(2026,),
            candidates="persistencia",
            n_boot=5,
        )
    with pytest.raises(DataContractError, match="44"):
        run_rolling_backtest(
            panel,
            target="uti_adulto",
            eval_years=(2025,),
            candidates="persistencia",
            n_boot=5,
        )

    res_25 = run_rolling_backtest(
        panel,
        target="uti_adulto",
        eval_years=(2024, 2025),
        candidates="persistencia",
        eval_max_week=44,
        n_boot=5,
    )
    p24 = res_25.predictions.filter(pl.col("eval_year") == 2024)
    p25 = res_25.predictions.filter(pl.col("eval_year") == 2025)
    assert p24["target_week"].max() == 52
    assert p25["target_week"].max() <= 44
    assert {"mase_pooled", "xcorr_lag", "event_mae"}.issubset(set(res_25.summary.columns))


def test_local_level_stage1_improves_over_harmonics_only() -> None:
    """O nível local deve reduzir o erro no treino, sem violar monotonicidade."""
    from previsao_leitos.audit.model_benchmark import _count_shock_response_violations
    from previsao_leitos.demand.two_stage import OrthogonalTwoStageOccupancyForecaster

    panel = _synthetic_panel()
    splits = make_modeling_splits(panel, target="uti_adulto", eval_year=2024)
    common = {
        "capacity_col": "capacidade_sem",
        "basal_cols": ("target_week_sin", "target_week_cos"),
        "min_samples_leaf": 8,
        "random_state": 42,
    }
    base = OrthogonalTwoStageOccupancyForecaster(**common).fit(
        splits.train_df, splits.feature_cols
    )
    local = OrthogonalTwoStageOccupancyForecaster(
        **common, use_local_level=True
    ).fit(splits.train_df, splits.feature_cols)

    observed = splits.eval_df["target_y"].to_numpy()
    base_p50 = base.predict_quantiles(splits.eval_df)["pred_p50"].to_numpy()
    local_p50 = local.predict_quantiles(splits.eval_df)["pred_p50"].to_numpy()
    mae_base = float(np.mean(np.abs(base_p50 - observed)))
    mae_local = float(np.mean(np.abs(local_p50 - observed)))
    assert mae_local < mae_base
    assert _count_shock_response_violations(local, splits.eval_df) == 0
    components = local.predict_stage_components(splits.eval_df)
    assert components.shock_matrix.shape[0] == splits.eval_df.height


def test_percentage_error_metrics_are_robust_to_small_observations() -> None:
    from previsao_leitos.audit.metrics import percentage_error_summary

    y = np.array([100.0, 100.0, 2.0, 0.0])
    p = np.array([110.0, 90.0, 2.1, 0.1])
    summary = percentage_error_summary(y, p, event_mask=np.array([True, False, False, False]))
    assert 0.0 <= summary["wmape"] <= 100.0
    assert np.isfinite(summary["erro_pct_mediana"])
    assert summary["erro_pct_p90"] >= summary["erro_pct_mediana"]
    assert 0.0 <= summary["subestimacao_pct"] <= 1.0
    assert np.isfinite(summary["erro_pct_evento"])
    # Observação minúscula não domina: sem piso, o erro de 0.1/0 seria infinito.
    assert summary["erro_pct_p90"] < 1000.0


def test_benchmark_exposes_percentage_error_columns() -> None:
    from previsao_leitos.audit.model_benchmark import run_benchmark

    panel = _synthetic_panel()
    splits = make_modeling_splits(panel, target="uti_adulto", eval_year=2024)
    result = run_benchmark(
        splits, run_id="pct", candidates="persistencia,f041_core", n_boot=5, seed=1
    )
    ok = result.metrics.filter(pl.col("status") == "ok")
    for column in ("wmape", "erro_pct_mediana", "erro_pct_p90", "subestimacao_pct"):
        assert column in ok.columns
        assert ok[column].is_finite().all()




def test_delta_skill_rewards_real_change_prediction() -> None:
    from previsao_leitos.audit.model_benchmark import delta_skill

    y0 = [10.0, 20.0, 30.0, 40.0]
    obs = [11.0, 22.0, 33.0, 44.0]
    r2, hit = delta_skill(y0, obs, [11.0, 22.0, 33.0, 44.0])
    assert r2 == pytest.approx(1.0)
    assert hit == pytest.approx(1.0)

    # Prever "não mudar" é exatamente a persistência: R² = 0.
    r2_flat, _ = delta_skill(y0, obs, y0)
    assert r2_flat == pytest.approx(0.0)

    # Previsão invertida é pior que não prever.
    r2_bad, _ = delta_skill(y0, obs, [9.0, 18.0, 27.0, 36.0])
    assert r2_bad < 0.0

    r2_nan, hit_nan = delta_skill([1.0], [1.0], [1.0])
    assert np.isnan(r2_nan) and np.isnan(hit_nan)


def test_backtest_summary_exposes_delta_skill_columns() -> None:
    from previsao_leitos.audit.backtest import run_rolling_backtest

    panel = _synthetic_panel(n_regions=4, years=(2022, 2023, 2024))
    result = run_rolling_backtest(
        panel, target="uti_adulto", eval_years=(2024,), candidates=["persistencia"], n_boot=5
    )
    assert {"delta_r2_median", "sign_hit_median"}.issubset(set(result.summary.columns))
    assert "delta_r2" in result.fold_metrics.columns
    assert "sign_hit" in result.fold_metrics.columns


def _decision_metrics(challenger_delta: float) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "candidate": ["gbdt_agaci", "challenger"],
            "status": ["ok", "ok"],
            "mase_vs_pers": [0.95, 0.90],
            "pinball_p95": [1.0, 1.0],
            "cobertura_p10_p90": [0.81, 0.81],
            "peak_timing_error_weeks": [4.0, 4.0],
            "monotonic_violations": [0, 0],
            "delta_r2": [0.08, challenger_delta],
            "sign_hit": [0.63, 0.60],
        }
    )


def test_delta_gate_blocks_challenger_that_only_mirrors_anchor() -> None:
    from previsao_leitos.audit.model_benchmark import _evaluate_decisions

    table = _evaluate_decisions(_decision_metrics(0.05))
    row = table.filter(pl.col("candidate") == "challenger").row(0, named=True)
    assert row["decision"] == "REJECT"
    assert "delta_r2" in row["summary"]


def test_delta_gate_allows_challenger_with_real_change_skill() -> None:
    from previsao_leitos.audit.model_benchmark import _evaluate_decisions

    table = _evaluate_decisions(_decision_metrics(0.30))
    row = table.filter(pl.col("candidate") == "challenger").row(0, named=True)
    assert row["decision"] == "PROMOTE"
