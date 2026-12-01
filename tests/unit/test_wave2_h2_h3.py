"""Testes unitários e Prove-It para Onda 2 (H2 onset detector e H3 SRAG não-UTI vintage)."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from previsao_leitos.demand.onset_detector import (
    SRAG_NON_UTI_VINTAGE_COLS,
    OnsetSurgeDetector,
    attach_srag_non_uti_vintage_features,
    build_causal_onset_frame,
    run_causal_onset_backtest,
)
from previsao_leitos.domain import DataContractError


def test_h2_onset_label_never_flags_post_peak_decline() -> None:
    """Corrige o bug fatal de F40: trajetória em queda pós-pico nunca é onset."""
    # 12 semanas calmas (100), pico (150) na sem. 13, depois queda monotônica 145..110
    vals = [100.0] * 12 + [150.0, 145.0, 138.0, 130.0, 122.0, 115.0, 110.0, 100.0, 100.0, 100.0]
    df = pl.DataFrame(
        {
            "nome_regiao_saude": ["RegA"] * len(vals),
            "ano_epi": [2022] * len(vals),
            "semana_epi": list(range(1, len(vals) + 1)),
            "uti_adulto_diarias": vals,
        }
    )
    out = build_causal_onset_frame(df, target_col="uti_adulto_diarias", horizon_weeks=3)
    labels = out["onset_label"].to_numpy()
    leads = out["onset_lead_weeks"].to_numpy()
    # Semanas 10, 11, 12 (índices 9, 10, 11) antecedem o pico da semana 13 com lead 3, 2, 1
    assert labels[9] == 1.0 and leads[9] == 3.0
    assert labels[10] == 1.0 and leads[10] == 2.0
    assert labels[11] == 1.0 and leads[11] == 1.0
    # Semanas 13..18 (pico e queda pós-pico) NÃO podem ser rotuladas como onset
    assert np.all(labels[12:18] == 0.0)


def test_h3_srag_vintage_join_is_strictly_causal_and_blocks_2026() -> None:
    panel = pl.DataFrame(
        {
            "id_regiao_saude": ["43001"] * 6,
            "nome_regiao_saude": ["RegA"] * 6,
            "ano_epi": [2023] * 6,
            "semana_epi": [1, 2, 3, 4, 5, 6],
        }
    )
    srag = pl.DataFrame(
        {
            "id_regiao_saude": ["43001"] * 6,
            "ano_epi": [2023] * 6,
            "semana_epi": [1, 2, 3, 4, 5, 6],
            "srag_non_uti_d0": [10, 12, 15, 20, 30, 50],
            "srag_non_uti_d1": [15, 18, 22, 28, 40, 60],
            "srag_non_uti_d2": [20, 24, 30, 35, 50, 70],
        }
    )
    joined = attach_srag_non_uti_vintage_features(panel, srag)
    for col in SRAG_NON_UTI_VINTAGE_COLS:
        assert col in joined.columns
    # Na semana 4 (índice 3): d0=20 (sem 4), d1_lag1=22 (sem 3), d2_lag2=24 (sem 2)
    row4 = joined.filter(pl.col("semana_epi") == 4).to_dicts()[0]
    assert row4["srag_nv_d0"] == 20.0
    assert row4["srag_nv_d1_lag1"] == 22.0
    assert row4["srag_nv_d2_lag2"] == 24.0
    assert row4["srag_nv_accel"] == pytest.approx(np.log1p(20.0) - np.log1p(24.0))

    # Prove-It: perturbar semanas 5 e 6 no SRAG não pode alterar semanas 1..4
    srag_pert = srag.with_columns(
        pl.when(pl.col("semana_epi") >= 5)
        .then(pl.lit(9999))
        .otherwise(pl.col("srag_non_uti_d0"))
        .alias("srag_non_uti_d0"),
        pl.when(pl.col("semana_epi") >= 5)
        .then(pl.lit(9999))
        .otherwise(pl.col("srag_non_uti_d1"))
        .alias("srag_non_uti_d1"),
        pl.when(pl.col("semana_epi") >= 5)
        .then(pl.lit(9999))
        .otherwise(pl.col("srag_non_uti_d2"))
        .alias("srag_non_uti_d2"),
    )
    joined_pert = attach_srag_non_uti_vintage_features(panel, srag_pert)
    early_a = joined.filter(pl.col("semana_epi") <= 4).select(list(SRAG_NON_UTI_VINTAGE_COLS))
    early_b = joined_pert.filter(pl.col("semana_epi") <= 4).select(list(SRAG_NON_UTI_VINTAGE_COLS))
    assert early_a.equals(early_b)

    # Guarda contra 2026
    srag_2026 = srag.with_columns(pl.lit(2026, dtype=pl.Int32).alias("ano_epi"))
    with pytest.raises(DataContractError, match="holdout"):
        attach_srag_non_uti_vintage_features(panel, srag_2026)


def test_h2_onset_backtest_blocks_holdout_2026() -> None:
    df = pl.DataFrame(
        {
            "nome_regiao_saude": ["RegA"] * 10,
            "ano_epi": [2024] * 10,
            "semana_epi": list(range(1, 11)),
            "uti_adulto_diarias": [100.0] * 10,
        }
    )
    with pytest.raises(DataContractError, match="holdout"):
        run_causal_onset_backtest(df, target_col="uti_adulto_diarias", eval_years=(2026,))


def test_h2_onset_detector_blocks_final_columns_as_features() -> None:
    """Prove-It (C-09): colunas consolidadas *_final nunca podem entrar na matriz X."""
    with pytest.raises(DataContractError, match="_final"):
        OnsetSurgeDetector(feature_cols=("srag_nv_d0", "srag_non_uti_final"))

    n_weeks = 52
    rows: list[dict[str, object]] = []
    for yr in (2021, 2022):
        for w in range(1, n_weeks + 1):
            base = 20.0 + (25.0 if 18 <= w <= 22 else 0.0)
            rows.append(
                {
                    "nome_regiao_saude": "RegA",
                    "ano_epi": yr,
                    "semana_epi": w,
                    "srag_non_uti_final": base,
                    "srag_nv_d0": base * 0.6,
                }
            )
    frame = build_causal_onset_frame(
        pl.DataFrame(rows), target_col="srag_non_uti_final", min_baseline=5.0
    )
    tr = frame.filter(pl.col("ano_epi") == 2021)
    cal = frame.filter(pl.col("ano_epi") == 2022)
    det = OnsetSurgeDetector(feature_cols=("srag_nv_d0",)).fit(
        tr, cal, target_col="srag_non_uti_final"
    )
    assert all(not c.endswith("_final") for c in det._used_cols)
    assert "_dev_roll12" not in det._used_cols
    assert "_slope_2w" not in det._used_cols
    assert "srag_nv_d0" in det._used_cols
