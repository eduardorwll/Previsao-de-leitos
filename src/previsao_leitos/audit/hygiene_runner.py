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


def run_panel_hygiene(panel: pl.DataFrame, *, max_year: int = HOLDOUT_YEAR - 1) -> dict[str, Any]:
    """Computa o scorecard de higiene sobre as linhas `ano_epi <= max_year`.

    Args:
        panel: painel semanal com `ano_epi`, `semana_epi` e as colunas do alvo.
        max_year: último ano incluído; deve ser `< HOLDOUT_YEAR`.

    Returns:
        Dicionário serializável com `scorecard`, `scope`, `diagnostics` e
        `feature_columns`.
    """
    _require_holdout_safe(max_year)

    scoped = panel.filter(pl.col("ano_epi") <= max_year)
    if scoped.is_empty():
        raise ValueError(f"Nenhuma linha com ano_epi <= {max_year}.")

    declared = champion_feature_columns()
    present = tuple(c for c in declared if c in scoped.columns)
    absent = tuple(c for c in declared if c not in scoped.columns)

    spec = TARGET_SPECS[AUDIT_TARGET_KEY]
    if spec.capacity_column not in scoped.columns:
        raise ValueError(f"Coluna de capacidade '{spec.capacity_column}' ausente no painel.")

    timed = scoped.with_columns(
        (pl.col("ano_epi") * 100 + pl.col("semana_epi")).alias("_t_idx")
    )

    gates: list[HygieneGateResult] = [
        check_g1_collinearity_vif(scoped, present),
        check_g3_census_capacity_conservation(
            scoped,
            occupied_col=spec.column,
            capacity_col=spec.capacity_column,
            days_per_period=spec.capacity_scale,
        ),
        check_g4_right_censoring(timed, time_col="_t_idx", value_col=spec.column),
    ]

    scorecard = compile_hygiene_scorecard(gates).to_dict()
    return {
        "schema": "hygiene.run.v1",
        "scorecard": scorecard,
        "scope": {
            "max_ano_epi": max_year,
            "rows": scoped.height,
            "regions": scoped["nome_regiao_saude"].n_unique()
            if "nome_regiao_saude" in scoped.columns
            else None,
            "target": AUDIT_TARGET_KEY,
            "holdout_year": HOLDOUT_YEAR,
        },
        "feature_columns": {
            "declared": declared,
            "used_in_g1": present,
            "excluded_missing": absent,
        },
        "not_computed_standalone": NOT_COMPUTED_STANDALONE,
    }
