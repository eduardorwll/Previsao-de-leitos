"""CLI fino para o runner reprodutível de higienização (F33).

Uso:
    uv run --no-sync python scripts/run_hygiene_rs.py \
        [--panel data/processed/rs_modeling_panel_v3.parquet] \
        [--max-year 2024] [--output reports/hygiene/rs_v3_2024.json]

O holdout (`ano_epi >= 2025`) nunca é lido: o runner levanta erro se
`--max-year` alcançá-lo.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from previsao_leitos.audit.hygiene_runner import HOLDOUT_YEAR, run_panel_hygiene


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Higienização reprodutível do painel RS.")
    parser.add_argument(
        "--panel",
        default="data/processed/rs_modeling_panel_v3.parquet",
        help="Painel modelado (parquet).",
    )
    parser.add_argument(
        "--max-year",
        type=int,
        default=HOLDOUT_YEAR - 1,
        help=f"Último ano incluído (deve ser < {HOLDOUT_YEAR}).",
    )
    parser.add_argument(
        "--output",
        default="reports/hygiene/rs_v3_2024.json",
        help="Caminho do JSON de saída.",
    )
    args = parser.parse_args(argv)

    panel_path = Path(args.panel)
    if not panel_path.exists():
        print(f"[ERRO] Painel não encontrado: {panel_path}", file=sys.stderr)
        return 1

    panel = pl.read_parquet(panel_path)
    try:
        result = run_panel_hygiene(panel, max_year=args.max_year)
    except ValueError as exc:
        print(f"[ERRO] {exc}", file=sys.stderr)
        return 2

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")

    cage = result["scorecard"]
    print(f"painel: {panel_path} | <= {args.max_year} | {result['scope']['rows']} linhas")
    print(f"overall: {cage['overall_status']}")
    for gate in cage["gates"]:
        print(f"  {gate['gate_id']} {gate['status']:<5} {gate['observed_value']} {gate['unit']}")
    print(f"json: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
