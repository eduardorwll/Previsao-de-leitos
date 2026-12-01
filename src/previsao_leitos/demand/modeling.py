"""Montagem do painel de modelagem e partições causais por alvo de leitos.

Centraliza o que antes vivia apenas em scripts: unidade de cada alvo, capacidade
semanal correspondente, porte regional causal e as três partições
(`train <= 2022`, `cal = eval_year - 1`, `eval = eval_year`).

Fronteira obrigatória: Not for patient care or live clinical use.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import polars as pl

from previsao_leitos.demand.datasets import prepare_global_demand_splits
from previsao_leitos.demand.onset_detector import (
    SRAG_NON_UTI_VINTAGE_COLS,
    attach_srag_non_uti_vintage_features,
)
from previsao_leitos.domain import DataContractError
from previsao_leitos.geo import SplitPolicy

DEFAULT_SRAG_VINTAGE_PATH: Path = Path(
    "data/processed/srag_non_uti_region_week_vintage.parquet"
)

#: Colunas dinâmicas ex-ante usadas por todos os modelos de demanda.
DYNAMIC_FEATURE_COLS: tuple[str, ...] = (
    "chuva_sem_mm",
    "chuva_montante_multihop",
    "api_max_sem",
    "remanso_lagunar_idx",
    "exposicao_aterro_ativa",
    "prob_enchente_f03_oof",
    "severidade_hidro_f03_oof",
    "el_nino_intensity",
)

#: Colunas estáticas (atributos estruturais da região).
STATIC_FEATURE_COLS: tuple[str, ...] = (
    "frac_urbano",
    "frac_floresta",
    "indice_aterro_varzea",
    "capacidade_sem",
)

#: Internações por causa (momentum assistencial), opcional via `admissions_momentum=True`.
#: Mantido por ter ganho parcial documentado (F23, respiratório) — os demais experimentos
#: opcionais (dengue, memória do choque, RONI/SOI/BOM, temperatura) foram removidos como
#: redundantes/rejeitados (ver docs/features/RESULTADOS-NEGATIVOS.md).
ADMISSIONS_MOMENTUM_COLS: tuple[str, ...] = (
    "internacoes_total",
    "respiratorio_internacoes",
    "leptospirose_internacoes",
    "trauma_internacoes",
)

#: Colunas que precisam existir no painel montado antes do split.
REQUIRED_MODELING_COLS: tuple[str, ...] = (
    "nome_regiao_saude",
    "bacia_id",
    "ano_epi",
    "semana_epi",
    *DYNAMIC_FEATURE_COLS,
    "cnes_uti_sus_leitos",
    "cnes_total_sus_leitos",
    "enso_regime",
)


@dataclass(frozen=True)
class TargetSpec:
    """Metadados de um alvo de leitos: coluna, unidade e capacidade correspondente."""

    key: str
    column: str
    label: str
    unit: str
    capacity_column: str
    capacity_scale: float
    large_region_threshold: float
    capacity_column_alt: str | None = None


#: Base de capacidade: SUS declarado (`sus`) ou todos os leitos existentes (`existing`).
CapacityBasis = Literal["sus", "existing"]

#: Origem do fallback quando a capacidade é nula/zero no treino.
CapacityFallback = Literal["demand_mean", "capacity_median"]


TARGET_SPECS: dict[str, TargetSpec] = {
    "uti_adulto": TargetSpec(
        key="uti_adulto",
        capacity_column_alt="cnes_uti_exist_leitos",
        column="uti_adulto_diarias",
        label="UTI adulto",
        unit="leitos-dia/semana",
        capacity_column="cnes_uti_sus_leitos",
        capacity_scale=7.0,
        large_region_threshold=250.0,
    ),
    "uti_total": TargetSpec(
        key="uti_total",
        capacity_column_alt="cnes_uti_exist_leitos",
        column="diarias_uti_total_ativas",
        label="UTI total",
        unit="leitos-dia/semana",
        capacity_column="cnes_uti_sus_leitos",
        capacity_scale=7.0,
        large_region_threshold=250.0,
    ),
    "clinico": TargetSpec(
        key="clinico",
        column="clinico_pacientes_dia",
        label="Clínico",
        unit="pacientes-dia/dia",
        capacity_column="cnes_total_sus_leitos",
        capacity_scale=1.0,
        large_region_threshold=800.0,
    ),
    "respiratorio": TargetSpec(
        key="respiratorio",
        column="respiratorio_pacientes_dia",
        label="Respiratório",
        unit="pacientes-dia/dia",
        capacity_column="cnes_total_sus_leitos",
        capacity_scale=1.0,
        large_region_threshold=800.0,
    ),
}


#: Alvos de **necessidade** (pré-registro v3), derivados dos alvos de ocupação.
NEED_TARGET_SPECS: dict[str, TargetSpec] = {
    f"need_{key}": TargetSpec(
        key=f"need_{key}",
        column=f"need_{key}",
        label=f"Necessidade — {spec.label}",
        unit=spec.unit,
        capacity_column=spec.capacity_column,
        capacity_scale=spec.capacity_scale,
        large_region_threshold=spec.large_region_threshold,
        capacity_column_alt=spec.capacity_column_alt,
    )
    for key, spec in TARGET_SPECS.items()
}

#: Catálogo completo (ocupação + necessidade).
ALL_TARGET_SPECS: dict[str, TargetSpec] = {**TARGET_SPECS, **NEED_TARGET_SPECS}


@dataclass(frozen=True)
class ModelingSplits:
    """Partições causais prontas para treino, calibração conformal e avaliação."""

    train_df: pl.DataFrame
    cal_df: pl.DataFrame
    eval_df: pl.DataFrame
    feature_cols: tuple[str, ...]
    entity_col: str
    target_col: str
    target_key: str
    eval_year: int
    horizon_weeks: int


def resolve_targets(selection: str | Sequence[str]) -> tuple[TargetSpec, ...]:
    """Resolve `all`, uma chave ou uma lista de chaves de alvo."""
    if isinstance(selection, str):
        keys = tuple(TARGET_SPECS) if selection == "all" else (selection,)
    else:
        keys = tuple(selection)
    unknown = [k for k in keys if k not in ALL_TARGET_SPECS]
    if unknown:
        raise DataContractError(
            f"Alvos desconhecidos: {unknown}. Disponíveis: {sorted(ALL_TARGET_SPECS)}."
        )
    return tuple(ALL_TARGET_SPECS[k] for k in keys)


#: Limite provisório de semanas para 2025 enquanto o gate G4 de censura estiver > 10% (ADR-0011).
PROVISIONAL_2025_MAX_WEEK: int = 44


def attach_capacity(
    panel: pl.DataFrame,
    spec: TargetSpec,
    *,
    train_end_year: int = 2022,
    capacity_basis: CapacityBasis = "sus",
    capacity_fallback: CapacityFallback = "demand_mean",
) -> pl.DataFrame:
    """Deriva `capacidade_sem` na unidade do alvo, com fallback causal (`<= train_end_year`).

    `capacity_basis="existing"` usa todos os leitos existentes (SUS ou não) e só
    está disponível para alvos que declaram `capacity_column_alt`.

    `capacity_fallback` define o valor usado quando a capacidade é nula/zero:
    `demand_mean` (histórico) usa a média do alvo no treino — o que iguala
    capacidade à demanda média e mascara déficits; `capacity_median` usa a
    mediana da própria capacidade positiva no treino. Defaults preservam o
    comportamento histórico.
    """
    column = spec.capacity_column if capacity_basis == "sus" else spec.capacity_column_alt
    if column is None:
        raise DataContractError(
            f"Alvo '{spec.key}' não declara capacidade '{capacity_basis}'. "
            "Use capacity_basis='sus' ou restrinja os alvos."
        )
    if column not in panel.columns:
        raise DataContractError(
            f"Coluna de capacidade '{column}' ausente para o alvo '{spec.key}'."
        )
    train = panel.filter(pl.col("ano_epi") <= train_end_year)
    fallback = (
        train.group_by("nome_regiao_saude")
        .agg(
            pl.col(spec.column).mean().alias("_mean_tr"),
            pl.col(column).filter(pl.col(column) > 0.0).median().alias("_cap_med"),
        )
        .with_columns(
            pl.when(pl.col("_mean_tr") >= spec.large_region_threshold)
            .then(pl.lit("grande"))
            .otherwise(pl.lit("interior"))
            .alias("porte_regional"),
        )
    )
    if capacity_fallback == "capacity_median":
        fallback = fallback.with_columns(
            pl.when(pl.col("_cap_med").is_not_null() & (pl.col("_cap_med") > 0.0))
            .then(pl.col("_cap_med") * spec.capacity_scale)
            .otherwise(pl.col("_mean_tr"))
            .clip(lower_bound=1.0)
            .alias("_fallback_cap")
        )
    else:
        fallback = fallback.with_columns(
            pl.col("_mean_tr").clip(lower_bound=1.0).alias("_fallback_cap")
        )
    fallback = fallback.select(["nome_regiao_saude", "porte_regional", "_fallback_cap"])
    return panel.join(fallback, on="nome_regiao_saude", how="left").with_columns(
        pl.when(
            pl.col(column).is_not_null() & (pl.col(column) > 0.0)
        )
        .then(pl.col(column) * spec.capacity_scale)
        .otherwise(pl.col("_fallback_cap"))
        .alias("capacidade_sem")
    )


def validate_modeling_panel(panel: pl.DataFrame, spec: TargetSpec) -> None:
    """Falha cedo e com mensagem acionável se o painel montado estiver incompleto."""
    missing = [c for c in REQUIRED_MODELING_COLS if c not in panel.columns]
    if spec.column not in panel.columns:
        missing.append(spec.column)
    if missing:
        raise DataContractError(
            f"Painel de modelagem incompleto para '{spec.key}': faltam {sorted(set(missing))}. "
            "Gere-o com `scripts/build_rs_modeling_panel.py`."
        )


def make_modeling_splits(
    panel: pl.DataFrame,
    *,
    target: str | TargetSpec = "uti_adulto",
    eval_year: int = 2024,
    horizon_weeks: int = 2,
    policy: SplitPolicy | None = None,
    allow_holdout: bool = False,
    admissions_momentum: bool = False,
    srag_non_uti_vintage: bool = False,
    srag_vintage_path: Path | None = None,
    capacity_basis: CapacityBasis = "sus",
    capacity_fallback: CapacityFallback = "demand_mean",
    eval_max_week: int | None = None,
) -> ModelingSplits:
    """Constrói `train`/`cal`/`eval` causais para um alvo, sem tocar no holdout."""
    spec = ALL_TARGET_SPECS[target] if isinstance(target, str) else target
    active_policy = policy or SplitPolicy()
    if eval_year >= active_policy.holdout_year and not allow_holdout:
        raise DataContractError(
            f"eval_year={eval_year} atinge o holdout ({active_policy.holdout_year}); "
            "reservado ao Marco M2 com `--allow-holdout`."
        )
    if eval_year == 2025:
        if eval_max_week is None or eval_max_week > PROVISIONAL_2025_MAX_WEEK:
            raise DataContractError(
                "Avaliação de 2025 é provisória (G4 > 10%) e exige truncamento "
                f"explícito com eval_max_week <= {PROVISIONAL_2025_MAX_WEEK}."
            )
        panel = panel.filter(
            (pl.col("ano_epi") != 2025) | (pl.col("semana_epi") <= eval_max_week)
        )
    validate_modeling_panel(panel, spec)

    cal_year = eval_year - 1
    if eval_year <= active_policy.train_end_year + 2:
        effective_train_end_year = min(active_policy.train_end_year, eval_year - 2)
    else:
        effective_train_end_year = eval_year - 2
    effective_policy = SplitPolicy(
        train_end_year=effective_train_end_year,
        cal_year=cal_year,
        dev_audit_year=eval_year,
        holdout_year=active_policy.holdout_year,
    )

    enriched = attach_capacity(
        panel,
        spec,
        train_end_year=effective_train_end_year,
        capacity_basis=capacity_basis,
        capacity_fallback=capacity_fallback,
    )
    dynamic_cols: tuple[str, ...] = DYNAMIC_FEATURE_COLS
    if admissions_momentum:
        missing_adm = [c for c in ADMISSIONS_MOMENTUM_COLS if c not in enriched.columns]
        if missing_adm:
            raise DataContractError(
                f"Momentum de internações pedido, mas faltam {missing_adm} no painel."
            )
        dynamic_cols = (*DYNAMIC_FEATURE_COLS, *ADMISSIONS_MOMENTUM_COLS)
    extra_cols: tuple[str, ...] = ()
    if srag_non_uti_vintage:
        srag_src = srag_vintage_path or DEFAULT_SRAG_VINTAGE_PATH
        if not srag_src.exists():
            raise DataContractError(
                f"Artefato SRAG não-UTI vintage ausente: {srag_src}. "
                "Execute `scripts/build_srag_region_week.py`."
            )
        enriched = attach_srag_non_uti_vintage_features(
            enriched, srag_src, holdout_year=active_policy.holdout_year
        )
        extra_cols = (*extra_cols, *SRAG_NON_UTI_VINTAGE_COLS)
    origin_meta = enriched.select(
        ["nome_regiao_saude", "ano_epi", "semana_epi", "porte_regional", "enso_regime", "bacia_id"]
    )

    splits_cal = prepare_global_demand_splits(
        enriched,
        entity_col="nome_regiao_saude",
        target_col=spec.column,
        dynamic_feature_cols=dynamic_cols,
        static_feature_cols=STATIC_FEATURE_COLS,
        extra_feature_cols=extra_cols,
        horizon_weeks=horizon_weeks,
        lag_weeks=(0, 1, 2),
        eval_year=cal_year,
        policy=effective_policy,
        allow_holdout=allow_holdout,
    )
    splits_eval = prepare_global_demand_splits(
        enriched,
        entity_col="nome_regiao_saude",
        target_col=spec.column,
        dynamic_feature_cols=dynamic_cols,
        static_feature_cols=STATIC_FEATURE_COLS,
        extra_feature_cols=extra_cols,
        horizon_weeks=horizon_weeks,
        lag_weeks=(0, 1, 2),
        eval_year=eval_year,
        policy=effective_policy,
        allow_holdout=allow_holdout,
    )

    join_keys = ["nome_regiao_saude", "ano_epi", "semana_epi"]
    cal_df = splits_cal.eval_df.join(origin_meta, on=join_keys, how="left")
    eval_df = splits_eval.eval_df.join(origin_meta, on=join_keys, how="left")

    # Fronteira causal h semanas entre calibração e avaliação: remove alvos de `cal_df`
    # que ainda não maturararam na origem mais antiga de `eval_df` (ex.: sem. 52 de cal_year
    # quando a semana 1 de eval_year tem origem em cal_year sem. 51 com h=2).
    if not eval_df.is_empty():
        min_orig_year, min_orig_week = (
            eval_df.select(["ano_epi", "semana_epi"])
            .sort(["ano_epi", "semana_epi"])
            .row(0)
        )
        cal_df = cal_df.filter(
            (pl.col("target_ano_epi") < int(min_orig_year))
            | (
                (pl.col("target_ano_epi") == int(min_orig_year))
                & (pl.col("target_semana_epi") <= int(min_orig_week))
            )
        )

    return ModelingSplits(
        train_df=splits_eval.train_df,
        cal_df=cal_df,
        eval_df=eval_df,
        feature_cols=splits_eval.feature_cols,
        entity_col="nome_regiao_saude",
        target_col=spec.column,
        target_key=spec.key,
        eval_year=eval_year,
        horizon_weeks=horizon_weeks,
    )


def summarise_unavailable(reason: str) -> str:
    """Mensagem padronizada para candidatos que não podem rodar no ambiente."""
    return f"indisponível: {reason}"


def is_finite(value: float) -> bool:
    return isinstance(value, float) and math.isfinite(value)
