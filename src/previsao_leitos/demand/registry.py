"""Registro único de candidatos de demanda (baselines, campeões e challengers).

Evita que cada script instancie modelos com hiperparâmetros divergentes. Cada
candidato declara família, modo de calibração (`plain`, `train_cal`, `cal_only`)
e dependências opcionais; o ambiente decide se ele está disponível.

Fronteira obrigatória: Not for patient care or live clinical use.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from previsao_leitos.demand.baselines import (
    PersistenceForecaster,
    SeasonalNaiveForecaster,
)
from previsao_leitos.demand.calibration import ConformalFloodCalibrator
from previsao_leitos.demand.models import (
    DemandForecaster,
    ExogenousDeltaForecaster,
    NegativeBinomialHurdleForecaster,
    PooledRidgeDeltaForecaster,
    QuantileGBDTForecaster,
    RegimeStackedAgaciForecaster,
    StackedDeltaForecaster,
)
from previsao_leitos.demand.neural_quantile import NeuralQuantileForecaster
from previsao_leitos.demand.quantiles import MONOTONE_POSITIVE_PREFIXES as _GBDT_MONO_POS
from previsao_leitos.demand.two_stage import OrthogonalTwoStageOccupancyForecaster
from previsao_leitos.demand.wave2_models import (
    ChangePointStackedAgaciForecaster,
    ConstrainedMonotonicRidgeForecaster,
)
from previsao_leitos.demand.wave4_models import (
    ConvexMonotonicBlendForecaster,
    OnlineDriftAgACIForecaster,
    UtilMondrianAgACICalibrator,
)
from previsao_leitos.domain import DataContractError


class CandidateFactory(Protocol):
    """Fábrica determinística de modelos parametrizada por `seed`."""

    def __call__(self, *, seed: int = 42) -> DemandForecaster: ...


@dataclass(frozen=True)
class CandidateSpec:
    """Metadados auditáveis de um candidato do benchmark."""

    name: str
    family: str
    fit_mode: str
    factory: CandidateFactory
    requires: tuple[str, ...] = ()
    is_champion: bool = False
    online: bool = False
    description: str = ""

    @property
    def available(self) -> bool:
        return all(importlib.util.find_spec(mod) is not None for mod in self.requires)


def _persistence(*, seed: int = 42) -> PersistenceForecaster:
    del seed
    return PersistenceForecaster()


def _seasonal_naive(*, seed: int = 42) -> SeasonalNaiveForecaster:
    del seed
    return SeasonalNaiveForecaster()


def _negbin_hurdle(*, seed: int = 42) -> NegativeBinomialHurdleForecaster:
    del seed
    return NegativeBinomialHurdleForecaster()


def _neural_quantile(*, seed: int = 42) -> NeuralQuantileForecaster:
    return NeuralQuantileForecaster(seed=seed)


def _two_stage(*, seed: int = 42) -> OrthogonalTwoStageOccupancyForecaster:
    return OrthogonalTwoStageOccupancyForecaster(
        capacity_col="capacidade_sem",
        basal_cols=("target_week_sin", "target_week_cos"),
        min_samples_leaf=8,
        random_state=seed,
    )


def _two_stage_local_level(*, seed: int = 42) -> OrthogonalTwoStageOccupancyForecaster:
    return OrthogonalTwoStageOccupancyForecaster(
        capacity_col="capacidade_sem",
        basal_cols=("target_week_sin", "target_week_cos"),
        min_samples_leaf=8,
        random_state=seed,
        use_local_level=True,
    )


def _ridge_pooled(*, seed: int = 42) -> PooledRidgeDeltaForecaster:
    del seed
    return PooledRidgeDeltaForecaster()


def _ridge_monotone_agaci(*, seed: int = 42) -> DemandForecaster:
    del seed
    from previsao_leitos.demand.adaptive_conformal import AgACIConformalCalibrator

    base = ConstrainedMonotonicRidgeForecaster(
        alpha=100.0,
        monotone_positive_prefixes=_GBDT_MONO_POS,
        monotone_negative_prefixes=("frac_floresta",),
    )
    return AgACIConformalCalibrator(base_model=base)


def _bocpd_stacked_agaci(*, seed: int = 42) -> ChangePointStackedAgaciForecaster:
    return ChangePointStackedAgaciForecaster(max_iter=120, max_depth=5, random_state=seed)


def _ensemble_top3(*, seed: int = 42) -> DemandForecaster:
    from previsao_leitos.demand.ensemble import EnsembleForecaster

    return EnsembleForecaster(
        members=(
            ("gbdt_v1", lambda: _gbdt_v1(seed=seed)),
            ("ridge_pooled", lambda: _ridge_pooled(seed=seed)),
            ("f041_local_level", lambda: _two_stage_local_level(seed=seed)),
        )
    )


def _stacked_delta_agaci(*, seed: int = 42) -> RegimeStackedAgaciForecaster:
    return RegimeStackedAgaciForecaster(max_iter=120, max_depth=5, random_state=seed)


def _stacked_delta(*, seed: int = 42) -> StackedDeltaForecaster:
    return StackedDeltaForecaster(max_iter=120, max_depth=5, random_state=seed)


def _delta_first(*, seed: int = 42) -> ExogenousDeltaForecaster:
    return ExogenousDeltaForecaster(
        monotone_positive_prefixes=_GBDT_MONO_POS,
        monotone_negative_prefixes=("frac_floresta",),
        max_iter=120,
        max_depth=5,
        random_state=seed,
    )


def _gbdt_v1(*, seed: int = 42) -> QuantileGBDTForecaster:
    return QuantileGBDTForecaster(
        monotone_positive_prefixes=_GBDT_MONO_POS,
        monotone_negative_prefixes=("frac_floresta",),
        max_iter=120,
        max_depth=5,
        random_state=seed,
    )


def _gbdt_conformal(*, seed: int = 42) -> ConformalFloodCalibrator:
    return ConformalFloodCalibrator(base_model=_gbdt_v1(seed=seed))


def _mondrian(*, seed: int = 42) -> DemandForecaster:
    from previsao_leitos.demand.extreme_uncertainty import MondrianEnsoConformalCalibrator

    return MondrianEnsoConformalCalibrator(
        base_model=_two_stage_local_level(seed=seed),
        group_cols=("porte_regional", "enso_regime"),
        use_evt_p95=True,
    )


def _agaci(*, seed: int = 42) -> DemandForecaster:
    from previsao_leitos.demand.adaptive_conformal import AgACIConformalCalibrator

    return AgACIConformalCalibrator(base_model=_two_stage_local_level(seed=seed))


def _gbdt_agaci(*, seed: int = 42) -> DemandForecaster:
    from previsao_leitos.demand.adaptive_conformal import AgACIConformalCalibrator

    return AgACIConformalCalibrator(base_model=_gbdt_v1(seed=seed))


def _gbdt_spci(*, seed: int = 42) -> DemandForecaster:
    from previsao_leitos.demand.adaptive_conformal import SPCIConformalCalibrator

    return SPCIConformalCalibrator(base_model=_gbdt_v1(seed=seed), seed=seed)


def _spci(*, seed: int = 42) -> DemandForecaster:
    from previsao_leitos.demand.adaptive_conformal import SPCIConformalCalibrator

    return SPCIConformalCalibrator(base_model=_two_stage_local_level(seed=seed), seed=seed)


def _hierarchical(*, seed: int = 42) -> DemandForecaster:
    from previsao_leitos.demand.hierarchical_forecaster import HierarchicalBayesForecaster

    return HierarchicalBayesForecaster(seed=seed)


def _gbdt_drift_agaci(*, seed: int = 42) -> OnlineDriftAgACIForecaster:
    return OnlineDriftAgACIForecaster(
        candidate_windows=(4, 8),
        horizon_weeks=2,
        max_iter=120,
        max_depth=5,
        random_state=seed,
    )


def _gbdt_util_mondrian(*, seed: int = 42) -> UtilMondrianAgACICalibrator:
    return UtilMondrianAgACICalibrator(
        base_model=_gbdt_v1(seed=seed),
        horizon_weeks=2,
        random_state=seed,
    )


def _convex_gbdt_ridge_agaci(*, seed: int = 42) -> ConvexMonotonicBlendForecaster:
    return ConvexMonotonicBlendForecaster(
        horizon_weeks=2,
        max_iter=120,
        max_depth=5,
        ridge_alpha=100.0,
        random_state=seed,
    )


_CANDIDATES: tuple[CandidateSpec, ...] = (
    CandidateSpec(
        name="persistencia",
        family="baseline",
        fit_mode="plain",
        factory=_persistence,
        description="Repete a ocupação da semana de origem (t_0).",
    ),
    CandidateSpec(
        name="sazonal_ingenuo",
        family="baseline",
        fit_mode="plain",
        factory=_seasonal_naive,
        description="Repete a mesma semana do ano anterior (lag 52).",
    ),
    CandidateSpec(
        name="ridge_pooled",
        family="linear",
        fit_mode="plain",
        factory=_ridge_pooled,
        description="Ridge global sobre delta com quantis empíricos.",
    ),
    CandidateSpec(
        name="negbin_hurdle",
        family="contagem",
        fit_mode="plain",
        factory=_negbin_hurdle,
        description="Hurdle + Binomial Negativa para agravos esparsos.",
    ),
    CandidateSpec(
        name="gbdt_v1",
        family="gbdt",
        fit_mode="plain",
        factory=_gbdt_v1,
        description="Campeão V1: GBDT monotônico location-scale.",
    ),
    CandidateSpec(
        name="gbdt_conformal",
        family="gbdt+conformal",
        fit_mode="train_cal",
        factory=_gbdt_conformal,
        description="Challenger: GBDT monotônico + conformal estático (2023).",
    ),
    CandidateSpec(
        name="stacked_delta_agaci",
        family="gbdt+delta-stack-agaci",
        fit_mode="cal_only",
        factory=_stacked_delta_agaci,
        online=True,
        description=(
            "F37b: P50 empilhado (campeao x delta) com gate de volatilidade; "
            "intervalos do AgACI preservados."
        ),
    ),
    CandidateSpec(
        name="stacked_delta",
        family="gbdt+delta-stack",
        fit_mode="train_cal",
        factory=_stacked_delta,
        description=(
            "F37: empilhamento campeao x delta-first, peso escolhido na calibracao."
        ),
    ),
    CandidateSpec(
        name="delta_first",
        family="gbdt+delta-exo",
        fit_mode="plain",
        factory=_delta_first,
        description=(
            "F36: mesma arquitetura do campeão, sem features de âncora; "
            "força o uso de chuva/API para prever a mudança."
        ),
    ),
    CandidateSpec(
        name="gbdt_agaci",
        family="gbdt+conformal-online",
        fit_mode="cal_only",
        factory=_gbdt_agaci,
        online=True,
        is_champion=True,
        description=(
            "Campeão: GBDT + AgACI adaptativo (intervalos online, causal h=2). "
            "P50 idêntico ao conformal estático; cobertura ~80% em todos os regimes."
        ),
    ),
    CandidateSpec(
        name="gbdt_spci",
        family="gbdt+conformal-online",
        fit_mode="cal_only",
        factory=_gbdt_spci,
        online=True,
        description="Campeão V1 + SPCI (QRF em resíduos, recalibra em 2024 com lag 2).",
    ),
    CandidateSpec(
        name="f041_core",
        family="2-estagios",
        fit_mode="plain",
        factory=_two_stage,
        description="Núcleo ortogonal F04.1 (basal + choque monotônico).",
    ),
    CandidateSpec(
        name="ensemble_top3",
        family="ensemble",
        fit_mode="train_cal",
        factory=_ensemble_top3,
        description="Média ponderada (pesos do ano de calibração) de GBDT, Ridge e F04.1.",
    ),
    CandidateSpec(
        name="f041_local_level",
        family="2-estagios+nivel-local",
        fit_mode="plain",
        factory=_two_stage_local_level,
        description="F04.1 com nível local suavizado (y_roll12/capacidade) no Estágio 1.",
    ),
    CandidateSpec(
        name="f041_mondrian",
        family="2-estagios+conformal",
        fit_mode="cal_only",
        factory=_mondrian,
        description="Challenger V1.2: F04.1 + Mondrian ENSO/porte com cauda EVT.",
    ),
    CandidateSpec(
        name="f041_agaci",
        family="2-estagios+conformal",
        fit_mode="cal_only",
        factory=_agaci,
        online=True,
        description="Challenger 1.2.4: F04.1 + AgACI adaptativo normalizado por CNES.",
    ),
    CandidateSpec(
        name="f041_spci",
        family="2-estagios+conformal",
        fit_mode="cal_only",
        factory=_spci,
        online=True,
        description="Challenger 1.2.4: F04.1 + SPCI (QRF em resíduos defasados).",
    ),
    CandidateSpec(
        name="hierarchical_bayes",
        family="bayes",
        fit_mode="plain",
        factory=_hierarchical,
        requires=("pymc", "arviz"),
        description="Challenger 1.2.6: pooling parcial Região ⊂ Bacia (Negative Binomial).",
    ),
    CandidateSpec(
        name="neural_quantile",
        family="neural",
        fit_mode="plain",
        factory=_neural_quantile,
        requires=("torch",),
        description="Spike V2: MLP quantílico (P10-P95) treinado com pinball loss.",
    ),
    CandidateSpec(
        name="ridge_monotone_agaci",
        family="linear+conformal-online",
        fit_mode="cal_only",
        factory=_ridge_monotone_agaci,
        online=True,
        description=(
            "Onda 2 (H4): Ridge sobre delta com restrição monotônica convexa exata "
            "(ADR-0001) + AgACI adaptativo online."
        ),
    ),
    CandidateSpec(
        name="bocpd_stacked_agaci",
        family="gbdt+changepoint-agaci",
        fit_mode="cal_only",
        factory=_bocpd_stacked_agaci,
        online=True,
        description=(
            "Onda 2 (H5): detector causal online CUSUM/EWMA de mudança de regime "
            "modulando blend P50 com intervalos AgACI."
        ),
    ),
    CandidateSpec(
        name="gbdt_drift_agaci",
        family="gbdt+drift-agaci",
        fit_mode="cal_only",
        factory=_gbdt_drift_agaci,
        online=True,
        description=(
            "Onda 4 (H9): GBDT monotônico + rastreador causal de deriva em P50 "
            "(lag>=2, W in {4,8}, theta em cal_df) + AgACI online."
        ),
    ),
    CandidateSpec(
        name="gbdt_util_mondrian",
        family="gbdt+util-mondrian-agaci",
        fit_mode="cal_only",
        factory=_gbdt_util_mondrian,
        online=True,
        description=(
            "Onda 4 (H11): GBDT monotônico + calibração conformal Mondrian "
            "por regime de utilização CNES SUS na origem (low/nominal/overflow) + AgACI."
        ),
    ),
    CandidateSpec(
        name="convex_gbdt_ridge_agaci",
        family="ensemble-convex+agaci",
        fit_mode="cal_only",
        factory=_convex_gbdt_ridge_agaci,
        online=True,
        description=(
            "Onda 4 (H13): combinação convexa ex-ante w*GBDT + (1-w)*RidgeMonotone "
            "(w em cal_df) com 0 violações ADR-0001 + AgACI online."
        ),
    ),
)

_BY_NAME: dict[str, CandidateSpec] = {spec.name: spec for spec in _CANDIDATES}

_CHAMPION = next(spec for spec in _CANDIDATES if spec.is_champion)


def list_candidates() -> tuple[CandidateSpec, ...]:
    """Todos os candidatos declarados, na ordem canônica do relatório."""
    return _CANDIDATES


def get_candidate(name: str) -> CandidateSpec:
    if name not in _BY_NAME:
        raise DataContractError(
            f"Candidato desconhecido: '{name}'. Disponíveis: {sorted(_BY_NAME)}."
        )
    return _BY_NAME[name]


def resolve_selection(
    selection: str | Sequence[str] = "all",
) -> tuple[CandidateSpec, ...]:
    """Resolve `all`, `champion`, `baselines` ou uma lista explícita de nomes."""
    if isinstance(selection, str):
        if selection == "all":
            return _CANDIDATES
        if selection == "champion":
            return (_CHAMPION,)
        if selection == "baselines":
            return tuple(spec for spec in _CANDIDATES if spec.family == "baseline")
        names = tuple(part.strip() for part in selection.split(",") if part.strip())
    else:
        names = tuple(selection)
    if not names:
        raise DataContractError("Seleção de candidatos vazia.")
    return tuple(get_candidate(name) for name in names)


def champion_spec() -> CandidateSpec:
    """Campeão registrado (usado pela catraca Champion-Challenger)."""
    return _CHAMPION
