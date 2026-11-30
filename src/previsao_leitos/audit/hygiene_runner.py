"""Runner reprodutível da higienização do painel RS (F33).

Motivação
---------
O scorecard de higiene vinha sendo gerado por *wrappers* ad-hoc, com listas de
features escolhidas à mão. Isso produziu um falso positivo: incluir
`chuva_montante_pond` **e** `chuva_montante_multihop` (que são a mesma coluna,
ver `geo/v3_panel.py`) eleva o VIF ao teto sentinela `1e6`, embora o campeão
`gbdt_conformal` consuma apenas `chuva_montante_multihop`.

Este módulo fixa a fonte da verdade:

- o conjunto de features do G1 é **derivado** de `demand.modeling`
  (`DYNAMIC_FEATURE_COLS` + `STATIC_FEATURE_COLS`), não escrito à mão;
- o G3 audita a ocupação na unidade do alvo (`uti_adulto_diarias`) contra a
  capacidade CNES do `TargetSpec` correspondente;
- o holdout é protegido por contrato (`max_year < HOLDOUT_YEAR`).

A função é pura (sem I/O) para ser testável; o CLI em
`scripts/run_hygiene_rs.py` apenas lê o parquet e grava o JSON.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import polars as pl

from previsao_leitos.audit.data_hygiene import (
    HygieneGateResult,
    check_g1_collinearity_vif,
    check_g3_census_capacity_conservation,
    check_g4_right_censoring,
    compile_hygiene_scorecard,
)
from previsao_leitos.demand.modeling import (
    DYNAMIC_FEATURE_COLS,
    STATIC_FEATURE_COLS,
    TARGET_SPECS,
)
from previsao_leitos.geo import SplitPolicy

#: Ano lacrado. Nenhuma linha `>= HOLDOUT_YEAR` pode ser lida por este runner.
HOLDOUT_YEAR: int = SplitPolicy().holdout_year

#: Alvo cuja ocupação/capacidade o G3 audita.
AUDIT_TARGET_KEY: str = "uti_adulto"

#: Gates que exigem insumos externos ao painel modelado.
NOT_COMPUTED_STANDALONE: dict[str, str] = {
    "G2": "join loss exige o join bruto (CNES/ENSO) do pipeline de dossiê",
    "G5": "MAUP exige o par raw_area_index/weighted_index externo ao painel",
    "G6": "colisão de grid exige grid_key_col municipal",
    "G7": "SUTVA exige tabela de doadores (bacia montante) com shock_col",
}


def champion_feature_columns() -> tuple[str, ...]:
    """Features declaradas pelos modelos de demanda, sem duplicatas e em ordem estável."""
    return tuple(dict.fromkeys((*DYNAMIC_FEATURE_COLS, *STATIC_FEATURE_COLS)))


def _require_holdout_safe(max_year: int) -> None:
    if max_year >= HOLDOUT_YEAR:
        raise ValueError(
            f"max_year={max_year} alcança o holdout lacrado ({HOLDOUT_YEAR}). "
            f"Use max_year <= {HOLDOUT_YEAR - 1}."
        )


_STATUS_RANK: dict[str, int] = {"PASS": 0, "WARN": 1, "FAIL": 2}


def _resolve_hygiene_targets(
    scoped: pl.DataFrame, targets: Sequence[str] | str | None
) -> tuple[str, ...]:
    if targets is None:
        resolved = tuple(
            key
            for key, sp in TARGET_SPECS.items()
            if sp.column in scoped.columns and sp.capacity_column in scoped.columns
        )
        if not resolved:
            raise ValueError(
                "Nenhum alvo de TARGET_SPECS possui demanda e capacidade no painel."
            )
    elif targets == "all":
        resolved = tuple(TARGET_SPECS.keys())
    else:
        resolved = (
            tuple(t.strip() for t in targets.split(",") if t.strip())
            if isinstance(targets, str)
            else tuple(targets)
        )
        if not resolved:
            raise ValueError("Lista de alvos vazia para higiene.")

    for key in resolved:
        if key not in TARGET_SPECS:
            raise ValueError(f"Alvo desconhecido para higiene: {key!r}.")
        sp = TARGET_SPECS[key]
        if sp.column not in scoped.columns:
            raise ValueError(f"Coluna do alvo '{sp.column}' ausente no painel (alvo={key}).")
        if sp.capacity_column not in scoped.columns:
            raise ValueError(
                f"Coluna de capacidade '{sp.capacity_column}' ausente no painel (alvo={key})."
            )
    return resolved


def run_panel_hygiene(
    panel: pl.DataFrame,
    *,
    max_year: int = HOLDOUT_YEAR - 1,
    targets: Sequence[str] | str | None = None,
) -> dict[str, Any]:
    """Computa o scorecard de higiene sobre as linhas `ano_epi <= max_year`.

    Args:
        panel: painel semanal com `ano_epi`, `semana_epi` e as colunas dos alvos.
        max_year: último ano incluído; deve ser `< HOLDOUT_YEAR`.
        targets: `None` (todos os alvos presentes no painel), `"all"` (todos os 4 alvos
            de `TARGET_SPECS`), ou subconjunto explícito de chaves.

    Returns:
        Dicionário serializável com `scorecard` (alvo primário para compatibilidade
        `hygiene.run.v1`), `by_target`, `overall_status_all_targets`, `scope` e
        `feature_columns`.
    """
    _require_holdout_safe(max_year)

    scoped = panel.filter(pl.col("ano_epi") <= max_year)
    if scoped.is_empty():
        raise ValueError(f"Nenhuma linha com ano_epi <= {max_year}.")
    observed_max_raw = scoped["ano_epi"].max()
    observed_max_year = int(str(observed_max_raw)) if observed_max_raw is not None else -1
    if observed_max_year < max_year:
        raise ValueError(
            f"Painel cobre apenas até ano_epi={observed_max_year}, "
            f"insuficiente para max_year={max_year}."
        )

    declared = champion_feature_columns()
    present = tuple(c for c in declared if c in scoped.columns)
    absent = tuple(c for c in declared if c not in scoped.columns)

    resolved_targets = _resolve_hygiene_targets(scoped, targets)
    timed = scoped.with_columns(
        (pl.col("ano_epi") * 100 + pl.col("semana_epi")).alias("_t_idx")
    )

    g1 = check_g1_collinearity_vif(scoped, present)
    by_target: dict[str, dict[str, Any]] = {}
    for key in resolved_targets:
        sp = TARGET_SPECS[key]
        gates: list[HygieneGateResult] = [
            g1,
            check_g3_census_capacity_conservation(
                scoped,
                occupied_col=sp.column,
                capacity_col=sp.capacity_column,
                days_per_period=sp.capacity_scale,
            ),
            check_g4_right_censoring(timed, time_col="_t_idx", value_col=sp.column),
        ]
        by_target[key] = {
            "target": key,
            "label": sp.label,
            "column": sp.column,
            "capacity_column": sp.capacity_column,
            "scorecard": compile_hygiene_scorecard(gates).to_dict(),
        }

    primary_key = AUDIT_TARGET_KEY if AUDIT_TARGET_KEY in by_target else resolved_targets[0]
    primary_scorecard = by_target[primary_key]["scorecard"]
    overall_all = max(
        (entry["scorecard"]["overall_status"] for entry in by_target.values()),
        key=lambda status: _STATUS_RANK.get(str(status), -1),
    )

    return {
        "schema": "hygiene.run.v1",
        "scorecard": primary_scorecard,
        "by_target": by_target,
        "overall_status_all_targets": overall_all,
        "scope": {
            "max_ano_epi": max_year,
            "rows": scoped.height,
            "regions": scoped["nome_regiao_saude"].n_unique()
            if "nome_regiao_saude" in scoped.columns
            else None,
            "target": primary_key,
            "targets": list(resolved_targets),
            "holdout_year": HOLDOUT_YEAR,
        },
        "feature_columns": {
            "declared": declared,
            "used_in_g1": present,
            "excluded_missing": absent,
        },
        "not_computed_standalone": NOT_COMPUTED_STANDALONE,
    }
