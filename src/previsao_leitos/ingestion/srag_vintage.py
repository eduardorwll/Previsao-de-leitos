"""Agregação SRAG (SIVEP-Gripe) com calendário ISO, corte vintage DT_DIGITA e LGPD (D1/D3/D4).

Gera duas tabelas regionais semanais sem microdados nem PII:
1. `srag_uti_region_week`: admissões SRAG em UTI (`srag_uti_adm`, `srag_covid_uti`).
2. `srag_non_uti_region_week_vintage`: admissões SRAG não-UTI com triângulo causal de
   digitação (`srag_non_uti_d0..d4` para `DT_DIGITA <= domingo(DT_SIN_PRI) + 7*k`) e
   contagens finais (`srag_non_uti_final`, `srag_non_uti_viral_final`, `srag_non_uti_covid_final`).

Regras de governança (ADR-0005 Opção B e ADR-0011 Opção A):
- Calendário ISO consistente (`dt.iso_year()` + `dt.week()`).
- Zero leitura ou emissão de linhas `ano_epi >= 2026` ou `DT_DIGITA > 2025-12-31`.
- Truncamento provisório de 2025 em `semana_epi <= 44`.
- Supressão primária e complementar LGPD (`0 < n < 5` -> `null`, preservando `0` verdadeiro).

Fronteira obrigatória: Not for patient care or live clinical use.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import polars as pl

from previsao_leitos.domain import DataContractError
from previsao_leitos.ingestion.lgpd import (
    count_suppressed_cells,
    suppress_small_cells,
    validate_no_pii_columns,
)

UTI_COUNT_COLS: tuple[str, ...] = ("srag_uti_adm", "srag_covid_uti")
NON_UTI_COUNT_COLS: tuple[str, ...] = (
    "srag_non_uti_d0",
    "srag_non_uti_d1",
    "srag_non_uti_d2",
    "srag_non_uti_d3",
    "srag_non_uti_d4",
    "srag_non_uti_final",
    "srag_non_uti_viral_final",
    "srag_non_uti_covid_final",
)
_REQUIRED_SRAG_COLS: tuple[str, ...] = (
    "DT_SIN_PRI",
    "DT_DIGITA",
    "UTI",
    "CO_MUN_RES",
    "CLASSI_FIN",
)
_ALLOWED_SRAG_COLS: tuple[str, ...] = (*_REQUIRED_SRAG_COLS, "HOSPITAL")


def _col_int_extreme(series: pl.Series, *, use_max: bool) -> int:
    val = series.max() if use_max else series.min()
    if val is None:
        raise DataContractError(f"Coluna '{series.name}' sem valores válidos.")
    return int(str(val))


def _assert_no_small_cells(
    df: pl.DataFrame, *, count_cols: Sequence[str], min_cell_count: int, table_name: str
) -> None:
    for col in count_cols:
        if col not in df.columns:
            raise DataContractError(f"{table_name}: coluna esperada ausente: {col}.")
        bad = df.filter(
            pl.col(col).is_not_null()
            & (pl.col(col) > 0)
            & (pl.col(col) < min_cell_count)
        )
        if bad.height > 0:
            raise DataContractError(
                f"{table_name}: {bad.height} célula(s) com 0 < {col} < {min_cell_count} "
                "após supressão LGPD."
            )


def _normalize_ibge_map(ibge_map: pl.DataFrame) -> pl.DataFrame:
    if "id_regiao_saude" not in ibge_map.columns:
        raise DataContractError("ibge_map deve conter a coluna 'id_regiao_saude'.")
    if "mun6" in ibge_map.columns:
        norm = ibge_map.select(
            pl.col("mun6").cast(pl.String).str.slice(0, 6).alias("mun6"),
            pl.col("id_regiao_saude").cast(pl.String).alias("id_regiao_saude"),
        )
    elif "id_municipio" in ibge_map.columns:
        norm = ibge_map.select(
            pl.col("id_municipio").cast(pl.String).str.slice(0, 6).alias("mun6"),
            pl.col("id_regiao_saude").cast(pl.String).alias("id_regiao_saude"),
        )
    else:
        raise DataContractError("ibge_map deve conter 'mun6' ou 'id_municipio'.")
    clean = norm.drop_nulls(["mun6", "id_regiao_saude"]).unique(subset=["mun6"])
    if clean.is_empty():
        raise DataContractError("ibge_map vazio após normalização.")
    return clean


def _build_complete_region_iso_grid(
    *,
    regions: Sequence[str],
    min_year: int,
    max_year: int,
    max_2025_week: int,
) -> pl.DataFrame:
    start_monday = date.fromisocalendar(min_year, 1, 1)
    end_week = max_2025_week if max_year == 2025 else date(max_year, 12, 28).isocalendar().week
    end_monday = date.fromisocalendar(max_year, end_week, 1)

    iso_pairs: list[tuple[int, int]] = []
    cur = start_monday
    while cur <= end_monday:
        iso = cur.isocalendar()
        iso_pairs.append((int(iso.year), int(iso.week)))
        cur += timedelta(days=7)

    weeks_df = pl.DataFrame(
        {
            "ano_epi": pl.Series([p[0] for p in iso_pairs], dtype=pl.Int32),
            "semana_epi": pl.Series([p[1] for p in iso_pairs], dtype=pl.Int8),
        }
    )
    regions_df = pl.DataFrame(
        {"id_regiao_saude": pl.Series(sorted(set(regions)), dtype=pl.String)}
    )
    return regions_df.join(weeks_df, how="cross").sort(
        ["id_regiao_saude", "ano_epi", "semana_epi"]
    )


def aggregate_srag_region_weeks(
    frames: Sequence[pl.DataFrame],
    ibge_map: pl.DataFrame,
    *,
    min_year: int | None = None,
    max_year: int = 2025,
    max_2025_week: int = 44,
    max_digita_date: date = date(2025, 12, 31),
    holdout_year: int = 2026,
    min_cell_count: int = 5,
) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, Any]]:
    """Agrega microdados SRAG por região x semana ISO com corte vintage e supressão LGPD."""
    if max_year >= holdout_year:
        raise DataContractError(
            f"Acesso bloqueado ao holdout ({holdout_year}): max_year={max_year}."
        )
    if max_digita_date >= date(holdout_year, 1, 1):
        raise DataContractError(
            f"Corte DT_DIGITA={max_digita_date.isoformat()} alcança o holdout ({holdout_year})."
        )
    if not frames:
        raise DataContractError("Nenhum DataFrame SRAG fornecido para agregação.")

    checked_frames: list[pl.DataFrame] = []
    for frame in frames:
        validate_no_pii_columns(frame, allowed_columns=_ALLOWED_SRAG_COLS)
        missing = [c for c in _REQUIRED_SRAG_COLS if c not in frame.columns]
        if missing:
            raise DataContractError(f"Colunas SRAG obrigatórias ausentes: {missing}")
        checked_frames.append(
            frame.select(
                [
                    pl.col("DT_SIN_PRI").cast(pl.Date, strict=False),
                    pl.col("DT_DIGITA").cast(pl.Date, strict=False),
                    pl.col("UTI").cast(pl.String),
                    pl.col("CO_MUN_RES").cast(pl.String),
                    pl.col("CLASSI_FIN").cast(pl.Int32, strict=False),
                ]
            )
        )

    srag = pl.concat(checked_frames, how="diagonal_relaxed")
    ibge = _normalize_ibge_map(ibge_map)

    srag = (
        srag.filter(pl.col("CO_MUN_RES").str.starts_with("43"))
        .filter(pl.col("DT_SIN_PRI").is_not_null())
        .with_columns(
            pl.col("DT_SIN_PRI").dt.iso_year().cast(pl.Int32).alias("ano_epi"),
            pl.col("DT_SIN_PRI").dt.week().cast(pl.Int8).alias("semana_epi"),
            (
                pl.col("DT_SIN_PRI")
                + pl.duration(days=7 - pl.col("DT_SIN_PRI").dt.weekday())
            ).alias("_sin_sunday"),
            pl.col("CO_MUN_RES").str.slice(0, 6).alias("mun6"),
            pl.col("UTI").str.strip_chars().is_in(["1", "1.0"]).fill_null(False).alias("_is_uti"),
        )
        .filter(pl.col("ano_epi") < holdout_year)
        .filter(pl.col("ano_epi") <= max_year)
        .filter((pl.col("ano_epi") < 2025) | (pl.col("semana_epi") <= max_2025_week))
        .filter(pl.col("DT_DIGITA").is_null() | (pl.col("DT_DIGITA") <= max_digita_date))
    )
    if min_year is not None:
        srag = srag.filter(pl.col("ano_epi") >= min_year)

    srag = srag.join(ibge, on="mun6", how="left")
    unmapped_count = int(srag["id_regiao_saude"].null_count())
    srag_valid = srag.drop_nulls(["ano_epi", "semana_epi", "id_regiao_saude"])
    if srag_valid.is_empty():
        raise DataContractError("Nenhum registro SRAG do RS válido após filtros temporais.")

    grid_start_year = (
        min_year if min_year is not None else _col_int_extreme(srag_valid["ano_epi"], use_max=False)
    )
    regions = ibge["id_regiao_saude"].unique().to_list()
    grid = _build_complete_region_iso_grid(
        regions=[str(r) for r in regions],
        min_year=grid_start_year,
        max_year=max_year,
        max_2025_week=max_2025_week,
    )

    uti_raw = (
        srag_valid.filter(pl.col("_is_uti"))
        .group_by(["id_regiao_saude", "ano_epi", "semana_epi"])
        .agg(
            pl.len().cast(pl.Int64).alias("srag_uti_adm"),
            (pl.col("CLASSI_FIN") == 5).fill_null(False).sum().cast(pl.Int64).alias(
                "srag_covid_uti"
            ),
        )
    )
    uti_grid = (
        grid.join(uti_raw, on=["id_regiao_saude", "ano_epi", "semana_epi"], how="left")
        .with_columns([pl.col(c).fill_null(0).cast(pl.Int64) for c in UTI_COUNT_COLS])
        .sort(["id_regiao_saude", "ano_epi", "semana_epi"])
    )
    uti_suppressed = suppress_small_cells(
        uti_grid,
        count_columns=UTI_COUNT_COLS,
        stratum_columns=("ano_epi", "semana_epi"),
        min_cell_count=min_cell_count,
    )

    has_dig = pl.col("DT_DIGITA").is_not_null()
    non_uti_raw = (
        srag_valid.filter(~pl.col("_is_uti"))
        .with_columns(
            (has_dig & (pl.col("DT_DIGITA") <= pl.col("_sin_sunday"))).alias("_d0"),
            (has_dig & (pl.col("DT_DIGITA") <= pl.col("_sin_sunday") + pl.duration(days=7))).alias(
                "_d1"
            ),
            (
                has_dig & (pl.col("DT_DIGITA") <= pl.col("_sin_sunday") + pl.duration(days=14))
            ).alias("_d2"),
            (
                has_dig & (pl.col("DT_DIGITA") <= pl.col("_sin_sunday") + pl.duration(days=21))
            ).alias("_d3"),
            (
                has_dig & (pl.col("DT_DIGITA") <= pl.col("_sin_sunday") + pl.duration(days=28))
            ).alias("_d4"),
            pl.col("CLASSI_FIN").is_in([1, 2, 5]).fill_null(False).alias("_is_viral"),
            (pl.col("CLASSI_FIN") == 5).fill_null(False).alias("_is_covid"),
        )
        .group_by(["id_regiao_saude", "ano_epi", "semana_epi"])
        .agg(
            pl.col("_d0").sum().cast(pl.Int64).alias("srag_non_uti_d0"),
            pl.col("_d1").sum().cast(pl.Int64).alias("srag_non_uti_d1"),
            pl.col("_d2").sum().cast(pl.Int64).alias("srag_non_uti_d2"),
            pl.col("_d3").sum().cast(pl.Int64).alias("srag_non_uti_d3"),
            pl.col("_d4").sum().cast(pl.Int64).alias("srag_non_uti_d4"),
            pl.len().cast(pl.Int64).alias("srag_non_uti_final"),
            pl.col("_is_viral").sum().cast(pl.Int64).alias("srag_non_uti_viral_final"),
            pl.col("_is_covid").sum().cast(pl.Int64).alias("srag_non_uti_covid_final"),
        )
    )
    non_uti_grid = (
        grid.join(non_uti_raw, on=["id_regiao_saude", "ano_epi", "semana_epi"], how="left")
        .with_columns([pl.col(c).fill_null(0).cast(pl.Int64) for c in NON_UTI_COUNT_COLS])
        .sort(["id_regiao_saude", "ano_epi", "semana_epi"])
    )
    non_uti_suppressed = suppress_small_cells(
        non_uti_grid,
        count_columns=NON_UTI_COUNT_COLS,
        stratum_columns=("ano_epi", "semana_epi"),
        min_cell_count=min_cell_count,
    )

    # Validação pós-supressão e zero-2026
    for table_name, df_out, cols in (
        ("srag_uti_region_week", uti_suppressed, UTI_COUNT_COLS),
        ("srag_non_uti_region_week_vintage", non_uti_suppressed, NON_UTI_COUNT_COLS),
    ):
        _assert_no_small_cells(
            df_out, count_cols=cols, min_cell_count=min_cell_count, table_name=table_name
        )
        obs_max_yr = _col_int_extreme(df_out["ano_epi"], use_max=True)
        if obs_max_yr >= holdout_year or obs_max_yr > max_year:
            raise DataContractError(
                f"{table_name}: ano_epi máximo={obs_max_yr} viola "
                f"limite {max_year} (<{holdout_year})."
            )
        rows_2025 = df_out.filter(pl.col("ano_epi") == 2025)
        if (
            not rows_2025.is_empty()
            and _col_int_extreme(rows_2025["semana_epi"], use_max=True) > max_2025_week
        ):
            raise DataContractError(
                f"{table_name}: 2025 excede semana_epi <= {max_2025_week}."
            )

    lag_df = (
        srag_valid.select((pl.col("DT_DIGITA") - pl.col("DT_SIN_PRI")).dt.total_days().alias("lag"))
        .drop_nulls()
    )
    lag_med_raw = lag_df["lag"].median() if not lag_df.is_empty() else None
    lag_p90_raw = lag_df["lag"].quantile(0.9) if not lag_df.is_empty() else None
    profile: dict[str, Any] = {
        "registros_rs_total": srag_valid.height,
        "registros_rs_uti": int(srag_valid.filter(pl.col("_is_uti")).height),
        "registros_rs_non_uti": int(srag_valid.filter(~pl.col("_is_uti")).height),
        "semanas_regiao_grade": uti_suppressed.height,
        "sem_regiao": unmapped_count,
        "min_ano_epi": _col_int_extreme(uti_suppressed["ano_epi"], use_max=False),
        "max_ano_epi": _col_int_extreme(uti_suppressed["ano_epi"], use_max=True),
        "max_2025_week": max_2025_week,
        "max_digita_date": max_digita_date.isoformat(),
        "lag_mediana_dias": float(str(lag_med_raw)) if lag_med_raw is not None else None,
        "lag_p90_dias": float(str(lag_p90_raw)) if lag_p90_raw is not None else None,
        "lgpd_min_cell_count": min_cell_count,
        "suppressed_cells_uti": count_suppressed_cells(
            uti_grid, uti_suppressed, count_columns=UTI_COUNT_COLS
        ),
        "suppressed_cells_non_uti": count_suppressed_cells(
            non_uti_grid, non_uti_suppressed, count_columns=NON_UTI_COUNT_COLS
        ),
        "zero_2026_verified": True,
        "disclaimer": "Not for patient care or live clinical use.",
    }
    return uti_suppressed, non_uti_suppressed, profile


def validate_srag_outputs_for_raw_cleanup(
    uti_path: Path,
    non_uti_path: Path,
    *,
    max_year: int = 2025,
    max_2025_week: int = 44,
    holdout_year: int = 2026,
    min_cell_count: int = 5,
) -> None:
    """Verifica ambos os Parquets SRAG antes de autorizar remoção dos microdados brutos."""
    for label, path, cols in (
        ("srag_uti_region_week", uti_path, UTI_COUNT_COLS),
        ("srag_non_uti_region_week_vintage", non_uti_path, NON_UTI_COUNT_COLS),
    ):
        if not path.exists():
            raise DataContractError(f"Artefato SRAG ausente antes da limpeza: {path}")
        df = pl.read_parquet(path)
        if df.is_empty():
            raise DataContractError(f"Artefato SRAG vazio antes da limpeza: {path}")
        obs_max = _col_int_extreme(df["ano_epi"], use_max=True)
        if obs_max >= holdout_year or obs_max > max_year:
            raise DataContractError(
                f"{label}: max(ano_epi)={obs_max} viola <= {max_year} (< {holdout_year})."
            )
        rows_2025 = df.filter(pl.col("ano_epi") == 2025)
        if (
            not rows_2025.is_empty()
            and _col_int_extreme(rows_2025["semana_epi"], use_max=True) > max_2025_week
        ):
            raise DataContractError(
                f"{label}: semana_epi de 2025 excede <= {max_2025_week}."
            )
        _assert_no_small_cells(
            df, count_cols=cols, min_cell_count=min_cell_count, table_name=label
        )
