"""Monta o painel de modelagem do RS (v3 + OOF F03.1 + ENSO + capacidade CNES).

Grava `data/processed/rs_modeling_panel_v3.parquet` com **apenas anos <= 2024**
(histórico imutável), e `data/processed/rs_modeling_panel_v3_2025.parquet` para
a avaliação provisória de `2025` (`holdout_year = 2026`, ADR-0011 Opção A).

Fronteira obrigatória: Not for patient care or live clinical use.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import polars as pl

from previsao_leitos.geo import build_causal_enso_weekly_features
from previsao_leitos.ingestion import fetch_noaa_enso_monthly

DATA_RAW = Path("data/raw")
DATA_PROCESSED = Path("data/processed")
_HOLDOUT_YEAR = 2026  # 2025 é avaliação; 2026 é o holdout (ADR-0011)

_REQUIRED_PANEL_COLS = (
    "nome_regiao_saude",
    "bacia_id",
    "ano_epi",
    "semana_epi",
    "cnes_uti_sus_leitos",
    "cnes_total_sus_leitos",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_panel_io_paths(
    max_year: int,
    *,
    oof_path: str | Path | None = None,
    out_path: str | Path | None = None,
    holdout_year: int = _HOLDOUT_YEAR,
) -> tuple[Path, Path]:
    """Resolve caminhos mantendo `rs_modeling_panel_v3.parquet` imutável em <= 2024."""
    if max_year >= holdout_year:
        raise ValueError(
            f"max_year={max_year} atinge o holdout {holdout_year}; use <= {holdout_year - 1}."
        )
    resolved_oof = (
        Path(oof_path)
        if oof_path is not None
        else (
            DATA_PROCESSED / "rs_f03_hydro_oof_v3.parquet"
            if max_year <= 2024
            else DATA_PROCESSED / f"rs_f03_hydro_oof_v3_{max_year}.parquet"
        )
    )
    resolved_out = (
        Path(out_path)
        if out_path is not None
        else (
            DATA_PROCESSED / "rs_modeling_panel_v3.parquet"
            if max_year <= 2024
            else DATA_PROCESSED / f"rs_modeling_panel_v3_{max_year}.parquet"
        )
    )
    if resolved_out.name == "rs_modeling_panel_v3.parquet" and max_year > 2024:
        raise ValueError(
            "Proibido sobrescrever o painel histórico imutável rs_modeling_panel_v3.parquet "
            f"com max_year={max_year} > 2024."
        )
    return resolved_oof, resolved_out


def build_modeling_panel(
    *,
    panel_path: Path,
    oof_path: Path,
    enso_cache_dir: Path = DATA_RAW / "wave2a",
    max_year: int = 2024,
    holdout_year: int = _HOLDOUT_YEAR,
) -> pl.DataFrame:
    """Combina painel v3, OOF hidrológico e ENSO sem jamais carregar o holdout."""
    if max_year >= holdout_year:
        raise ValueError(
            f"max_year={max_year} atinge o holdout {holdout_year}; use <= {holdout_year - 1}."
        )
    if not panel_path.exists():
        raise FileNotFoundError(f"Painel v3 ausente: {panel_path}")
    if not oof_path.exists():
        raise FileNotFoundError(
            f"OOF hidrológico ausente: {oof_path}. "
            "Rode `scripts/run_rs_f03_hydrology.py --run-oof`."
        )

    panel = pl.read_parquet(panel_path).filter(pl.col("ano_epi") <= max_year)
    if panel.is_empty() or int(panel["ano_epi"].max()) < max_year:
        obs_max = panel["ano_epi"].max() if not panel.is_empty() else "vazio"
        raise ValueError(
            f"Painel {panel_path} cobre apenas até {obs_max}, "
            f"insuficiente para max_year={max_year}."
        )
    missing = [col for col in _REQUIRED_PANEL_COLS if col not in panel.columns]
    if missing:
        raise ValueError(f"Painel v3 sem colunas obrigatórias: {sorted(missing)}")

    oof = pl.read_parquet(oof_path).filter(pl.col("ano_epi") <= max_year)
    if oof.is_empty() or int(oof["ano_epi"].max()) < max_year:
        oof_max = oof["ano_epi"].max() if not oof.is_empty() else "vazio"
        raise ValueError(
            f"OOF hidrológico {oof_path} cobre apenas até {oof_max}, "
            f"insuficiente para max_year={max_year}."
        )
    panel = panel.join(
        oof.select(
            [
                "nome_regiao_saude",
                "ano_epi",
                "semana_epi",
                "prob_enchente_f03_oof",
                "severidade_hidro_f03_oof",
            ]
        ),
        on=["nome_regiao_saude", "ano_epi", "semana_epi"],
        how="left",
    ).with_columns(
        pl.col("prob_enchente_f03_oof").fill_null(0.05),
        pl.col("severidade_hidro_f03_oof").fill_null(0.0),
    )

    monthly, _ = fetch_noaa_enso_monthly(
        cache_dir=enso_cache_dir, include_mei_v2=True, max_year=max_year
    )
    enso_weekly = build_causal_enso_weekly_features(monthly, lags=(4, 12)).select(
        ["ano_epi", "semana_epi", "el_nino_intensity", "enso_regime", "oni_c_lag4"]
    )
    panel = panel.join(enso_weekly, on=["ano_epi", "semana_epi"], how="left").with_columns(
        pl.col("el_nino_intensity").fill_null(0.0),
        pl.col("oni_c_lag4").fill_null(0.0),
        pl.col("enso_regime").fill_null("neutro"),
    )
    panel = panel.sort(["nome_regiao_saude", "ano_epi", "semana_epi"])
    return panel


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Monta o painel de modelagem imutável do RS (<=2024 ou 2025)."
    )
    parser.add_argument(
        "--panel-path", default=str(DATA_PROCESSED / "rs_painel_semanal_regioes_v3.parquet")
    )
    parser.add_argument(
        "--oof-path",
        default=None,
        help="Parquet OOF F03.1 (default automático por --max-year).",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Parquet de saída (default automático: v3 para <=2024, v3_<max_year> para >2024).",
    )
    parser.add_argument("--max-year", type=int, default=2024)
    parser.add_argument(
        "--holdout-year",
        type=int,
        default=_HOLDOUT_YEAR,
        help="Ano lacrado (2026 por ADR-0011 Opção A).",
    )
    args = parser.parse_args(argv)

    panel_path = Path(args.panel_path)
    oof_path, out_path = resolve_panel_io_paths(
        args.max_year,
        oof_path=args.oof_path,
        out_path=args.out,
        holdout_year=args.holdout_year,
    )
    panel = build_modeling_panel(
        panel_path=panel_path,
        oof_path=oof_path,
        max_year=args.max_year,
        holdout_year=args.holdout_year,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    panel.write_parquet(out_path)

    manifest = {
        "artifact": out_path.name,
        "sha256": _sha256(out_path),
        "rows": panel.height,
        "regions": panel["nome_regiao_saude"].n_unique(),
        "years": [int(v) for v in sorted(panel["ano_epi"].unique().to_list())],
        "inputs": {
            "panel_v3_sha256": _sha256(panel_path),
            "oof_sha256": _sha256(oof_path),
        },
        "holdout_policy": f"max_year={args.max_year} < {args.holdout_year}",
        "disclaimer": "Not for patient care or live clinical use.",
    }
    manifest_path = out_path.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"Painel de modelagem: {out_path} ({panel.height:,} linhas, "
        f"{manifest['regions']} regiões, anos {manifest['years']})"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
