"""Constrói as séries semanais SRAG (UTI e não-UTI vintage) por região de saúde (RS).

Fonte aberta: SIVEP-Gripe (microdados anonimizados), OpenDataSUS (`INFLUD19..25`).
- Calendário ISO consistente (`dt.iso_year()` + `dt.week()`).
- Zero leitura/emissão de 2026 (`ano_epi < 2026`, `DT_DIGITA <= 2025-12-31`).
- Truncamento provisório de 2025 em `semana_epi <= 44`.
- Supressão primária e complementar LGPD (`n < 5`) antes da gravação em disco.

Uso:
    uv run --no-sync python scripts/build_srag_region_week.py [--download-2025] [--delete-raw]

Fronteira obrigatória: Not for patient care or live clinical use.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import sys
import urllib.request
from datetime import date
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from previsao_leitos.domain import DataContractError
from previsao_leitos.ingestion.srag_vintage import (
    aggregate_srag_region_weeks,
    validate_srag_outputs_for_raw_cleanup,
)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/srag"
OUT_UTI = ROOT / "data/processed/srag_uti_region_week.parquet"
OUT_NON_UTI = ROOT / "data/processed/srag_non_uti_region_week_vintage.parquet"
INFLUD25_URL = (
    "https://s3.sa-east-1.amazonaws.com/ckan.saude.gov.br/SRAG/2025/INFLUD25-23-03-2026.parquet"
)
MAX_YEAR_ALLOWED = 2025
MAX_2025_WEEK = 44
MAX_DIGITA_DATE = date(2025, 12, 31)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_influd25(dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / "INFLUD25.parquet"
    if target.exists():
        print(f"[SRAG] INFLUD25 já presente em {target}")
        return target
    if "INFLUD26" in INFLUD25_URL.upper():
        raise DataContractError("URL de 2026 proibida pela política de holdout.")
    print(f"[SRAG] Baixando INFLUD25 de {INFLUD25_URL} ...")
    tmp = target.with_suffix(".parquet.tmp")
    with (
        urllib.request.urlopen(INFLUD25_URL, timeout=120) as resp,
        tmp.open("wb") as handle,
    ):
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            handle.write(chunk)
    tmp.replace(target)
    print(f"[SRAG] INFLUD25 salvo em {target} ({target.stat().st_size:,} bytes)")
    return target


def _scan_srag_file_filtered(
    path: Path,
    *,
    max_year: int = MAX_YEAR_ALLOWED,
    max_2025_week: int = MAX_2025_WEEK,
    max_digita_date: date = MAX_DIGITA_DATE,
) -> pl.DataFrame:
    name_upper = path.name.upper()
    if "INFLUD26" in name_upper or "2026" in name_upper:
        raise DataContractError(f"Arquivo de 2026 estritamente proibido: {path}")

    return (
        pl.scan_parquet(path)
        .select(
            [
                pl.col("DT_SIN_PRI").cast(pl.Date, strict=False),
                pl.col("DT_DIGITA").cast(pl.Date, strict=False),
                pl.col("UTI").cast(pl.String),
                pl.col("HOSPITAL").cast(pl.String),
                pl.col("CO_MUN_RES").cast(pl.String),
                pl.col("CLASSI_FIN").cast(pl.Int32, strict=False),
            ]
        )
        .filter(pl.col("CO_MUN_RES").str.starts_with("43"))
        .filter(pl.col("DT_SIN_PRI").is_not_null())
        .with_columns(
            pl.col("DT_SIN_PRI").dt.iso_year().cast(pl.Int32).alias("_ano_epi"),
            pl.col("DT_SIN_PRI").dt.week().cast(pl.Int8).alias("_semana_epi"),
        )
        .filter(pl.col("_ano_epi") <= max_year)
        .filter(pl.col("_ano_epi") < 2026)
        .filter((pl.col("_ano_epi") < 2025) | (pl.col("_semana_epi") <= max_2025_week))
        .filter(pl.col("DT_DIGITA").is_null() | (pl.col("DT_DIGITA") <= max_digita_date))
        .drop(["_ano_epi", "_semana_epi"])
        .collect()
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Agrega SRAG (UTI + não-UTI vintage) por região/semana ISO com LGPD."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=RAW,
        help="Diretório com INFLUD*.parquet.",
    )
    parser.add_argument(
        "--out-uti",
        type=Path,
        default=OUT_UTI,
        help="Parquet de saída UTI (padrão: data/processed/srag_uti_region_week.parquet).",
    )
    parser.add_argument(
        "--out-non-uti",
        type=Path,
        default=OUT_NON_UTI,
        help="Parquet de saída não-UTI vintage.",
    )
    parser.add_argument(
        "--download-2025",
        action="store_true",
        help="Baixa INFLUD25-23-03-2026.parquet para data/raw/srag/INFLUD25.parquet.",
    )
    parser.add_argument(
        "--delete-raw",
        action="store_true",
        help="Remove data/raw/srag/INFLUD*.parquet SOMENTE após validar os dois Parquets.",
    )
    args = parser.parse_args(argv)

    raw_dir: Path = args.raw_dir
    if args.download_2025:
        _download_influd25(raw_dir)

    files = sorted(Path(p) for p in glob.glob(str(raw_dir / "INFLUD*.parquet")))
    if not files:
        print(f"[erro] nenhum INFLUD*.parquet em {raw_dir}", file=sys.stderr)
        return 1

    for path in files:
        if "INFLUD26" in path.name.upper() or "2026" in path.name.upper():
            print(f"[erro] arquivo de 2026 bloqueado pelo contrato: {path}", file=sys.stderr)
            return 2

    frames = [_scan_srag_file_filtered(path) for path in files]

    ibge = pl.read_parquet(next((ROOT / "data/raw").glob("ibge_municipios_rs_v1_*.parquet")))
    uti_df, non_uti_df, profile = aggregate_srag_region_weeks(
        frames,
        ibge,
        min_year=2019,
        max_year=MAX_YEAR_ALLOWED,
        max_2025_week=MAX_2025_WEEK,
        max_digita_date=MAX_DIGITA_DATE,
        min_cell_count=5,
    )

    for out_path, df_out in ((args.out_uti, uti_df), (args.out_non_uti, non_uti_df)):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_path.with_suffix(".parquet.tmp")
        df_out.write_parquet(tmp_p)
        tmp_p.replace(out_path)

    args.out_uti.with_suffix(".profile.json").write_text(
        json.dumps(profile, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    manifest = {
        "schema": "srag.vintage.v1",
        "uti_artifact": args.out_uti.name,
        "uti_sha256": _sha256(args.out_uti),
        "uti_rows": uti_df.height,
        "non_uti_artifact": args.out_non_uti.name,
        "non_uti_sha256": _sha256(args.out_non_uti),
        "non_uti_rows": non_uti_df.height,
        "source_files": [p.name for p in files],
        "profile": profile,
    }
    args.out_non_uti.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    if args.delete_raw:
        validate_srag_outputs_for_raw_cleanup(
            args.out_uti,
            args.out_non_uti,
            max_year=MAX_YEAR_ALLOWED,
            max_2025_week=MAX_2025_WEEK,
            min_cell_count=5,
        )
        deleted: list[str] = []
        for path in files:
            path.unlink()
            deleted.append(path.name)
        print(f"[SRAG] Microdados brutos removidos após validação LGPD: {deleted}")

    print(json.dumps(profile, indent=2, ensure_ascii=False))
    print(f"saída UTI: {args.out_uti}")
    print(f"saída não-UTI vintage: {args.out_non_uti}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
