"""Testes da base de capacidade por alvo (F33 etapa 5)."""

from __future__ import annotations

import polars as pl
import pytest

from previsao_leitos.demand.modeling import TARGET_SPECS, attach_capacity
from previsao_leitos.domain import DataContractError


def _panel() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "nome_regiao_saude": ["R1", "R1", "R2", "R2"],
            "ano_epi": [2021, 2022, 2021, 2022],
            "cnes_uti_sus_leitos": [8.0, 10.0, 0.0, 20.0],
            "uti_adulto_diarias": [20.0, 20.0, 10.0, 10.0],
            "cnes_uti_exist_leitos": [12.0, 10.0, 30.0, 20.0],
            "cnes_total_sus_leitos": [100.0, 110.0, 50.0, 60.0],
        }
    )


def test_attach_capacity_default_is_sus() -> None:
    out = attach_capacity(_panel(), TARGET_SPECS["uti_adulto"])
    # capacity_scale=7.0; R2/2021 tem SUS=0 -> fallback = media do alvo (10)
    assert out["capacidade_sem"].to_list() == [56.0, 70.0, 10.0, 140.0]


def test_attach_capacity_existing_uses_all_beds() -> None:
    out = attach_capacity(_panel(), TARGET_SPECS["uti_adulto"], capacity_basis="existing")
    assert out["capacidade_sem"].to_list() == [84.0, 70.0, 210.0, 140.0]


def test_attach_capacity_existing_falls_back_to_training_mean_when_zero() -> None:
    panel = _panel().with_columns(
        pl.when(pl.col("ano_epi") == 2022)
        .then(pl.lit(0.0))
        .otherwise(pl.col("cnes_uti_exist_leitos"))
        .alias("cnes_uti_exist_leitos")
    )
    out = attach_capacity(panel, TARGET_SPECS["uti_adulto"], capacity_basis="existing")
    # R1: existente 2022 = 0 -> fallback = media do alvo em R1 (<=2022) = 20
    r1 = out.filter(pl.col("nome_regiao_saude") == "R1")["capacidade_sem"].to_list()
    assert r1 == [84.0, 20.0]


def test_attach_capacity_existing_rejects_target_without_alternative() -> None:
    with pytest.raises(DataContractError, match="não declara capacidade"):
        attach_capacity(_panel(), TARGET_SPECS["clinico"], capacity_basis="existing")


def test_attach_capacity_fallback_capacity_median() -> None:
    # R2 tem uma unica capacidade positiva no treino (20) -> fallback = 20*7 = 140
    # (em vez de 10, a media do alvo usada pelo default historico)
    out = attach_capacity(
        _panel(), TARGET_SPECS["uti_adulto"], capacity_fallback="capacity_median"
    )
    r2 = out.filter(pl.col("nome_regiao_saude") == "R2")["capacidade_sem"].to_list()
    assert r2 == [140.0, 140.0]
