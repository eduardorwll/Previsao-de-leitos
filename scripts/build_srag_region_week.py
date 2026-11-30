"""Constrói a série semanal de SRAG com UTI por região de saúde (RS).

Fonte aberta: SIVEP-Gripe (microdados anonimizados), OpenDataSUS.
Baixe os Parquet anuais para `data/raw/srag/INFLUD<yy>.parquet`:

    https://s3.sa-east-1.amazonaws.com/ckan.saude.gov.br/SRAG/<ano>/INFLUD<yy>-23-03-2026.parquet

Uso:
    uv run --no-sync python scripts/build_srag_region_week.py

Saída: `data/processed/srag_uti_region_week.parquet` (gitignored) + perfil de lag.
LGPD: agregação na fronteira (região x semana); nenhum microdado é persistido.
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/srag"
OUT = ROOT / "data/processed/srag_uti_region_week.parquet"


def main() -> int:
    files = sorted(glob.glob(str(RAW / "INFLUD*.parquet")))
    if not files:
        print("[erro] nenhum INFLUD*.parquet em data/raw/srag")
        return 1

    frames = []
    for path in files:
        frames.append(
            pl.scan_parquet(path)
            .select(
                [
                    pl.col("DT_SIN_PRI"),
                    pl.col("DT_DIGITA"),
                    pl.col("UTI").cast(pl.String),
                    pl.col("CO_MUN_RES").cast(pl.String),
                    pl.col("CLASSI_FIN").cast(pl.Int32, strict=False),
                ]
            )
            .filter(pl.col("CO_MUN_RES").str.starts_with("43"))
            .filter(pl.col("UTI").is_in(["1", "1.0"]))
            .collect()
        )
    srag = pl.concat(frames, how="diagonal_relaxed")

    srag = srag.with_columns(
        pl.col("DT_SIN_PRI").dt.year().alias("ano"),
        pl.col("DT_SIN_PRI").dt.week().alias("semana"),
        pl.col("CO_MUN_RES").str.slice(0, 6).alias("mun6"),
    )

    ibge = (
        pl.read_parquet(next((ROOT / "data/raw").glob("ibge_municipios_rs_v1_*.parquet")))
        .select(["id_municipio", "id_regiao_saude"])
        .with_columns(pl.col("id_municipio").str.slice(0, 6).alias("mun6"))
        .unique(subset=["mun6"])
    )
    srag = srag.join(ibge.select(["mun6", "id_regiao_saude"]), on="mun6", how="left")

    weekly = (
        srag.drop_nulls(["ano", "semana", "id_regiao_saude"])
        .group_by(["id_regiao_saude", "ano", "semana"])
        .agg(
            pl.len().alias("srag_uti_adm"),
            pl.col("CLASSI_FIN").eq(5).sum().alias("srag_covid_uti"),
        )
        .sort(["id_regiao_saude", "ano", "semana"])
    )
    weekly.write_parquet(OUT)

    lag = (
        srag.select((pl.col("DT_DIGITA") - pl.col("DT_SIN_PRI")).dt.total_days().alias("lag"))
        .drop_nulls()
    )
    profile = {
        "registros_rs_uti": srag.height,
        "semanas_regiao": weekly.height,
        "sem_regiao": int(srag["id_regiao_saude"].null_count()),
        "lag_mediana_dias": float(lag["lag"].median()),
        "lag_p90_dias": float(lag["lag"].quantile(0.9)),
    }
    Path(OUT).with_suffix(".profile.json").write_text(json.dumps(profile, indent=2))
    print(json.dumps(profile, indent=2))
    print(f"saída: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
