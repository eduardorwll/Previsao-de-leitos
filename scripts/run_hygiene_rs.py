"""CLI fino para o runner reprodutível de higienização (F33).

Uso:
    uv run --no-sync python scripts/run_hygiene_rs.py \
        [--panel data/processed/rs_modeling_panel_v3.parquet] \
        [--max-year 2024] [--target all] [--output reports/hygiene/rs_v3_2024.json]

O holdout (`ano_epi >= 2026`) nunca é lido: o runner levanta erro se
`--max-year` alcançá-lo, e proíbe sobrescrever `rs_v3_2024.json` quando `--max-year != 2024`.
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
        default=None,
        help="Painel modelado (default automático: v3 para <=2024, v3_<max_year> para >2024).",
    )
    parser.add_argument(
        "--max-year",
        type=int,
        default=2024,
        help=f"Último ano incluído (deve ser < {HOLDOUT_YEAR}; default=2024).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Caminho do JSON de saída (default: reports/hygiene/rs_v3_<max_year>.json).",
    )
    parser.add_argument(
        "--target",
        default="all",
        help="all | uti_adulto | uti_total | clinico | respiratorio (ou lista por vírgula).",
    )
    args = parser.parse_args(argv)

    if args.max_year >= HOLDOUT_YEAR:
        print(
            f"[ERRO] max_year={args.max_year} alcança o holdout lacrado ({HOLDOUT_YEAR}).",
            file=sys.stderr,
        )
        return 2

    default_panel = (
        Path("data/processed/rs_modeling_panel_v3.parquet")
        if args.max_year <= 2024
        else Path(f"data/processed/rs_modeling_panel_v3_{args.max_year}.parquet")
    )
    panel_path = Path(args.panel) if args.panel is not None else default_panel

    default_output = Path(f"reports/hygiene/rs_v3_{args.max_year}.json")
    output = Path(args.output) if args.output is not None else default_output
    if output.name == "rs_v3_2024.json" and args.max_year != 2024:
        print(
            f"[ERRO] Proibido sobrescrever {output} com --max-year={args.max_year}.",
            file=sys.stderr,
        )
        return 2

    if not panel_path.exists():
        print(f"[ERRO] Painel não encontrado: {panel_path}", file=sys.stderr)
        return 1

    panel = pl.read_parquet(panel_path)
    try:
        result = run_panel_hygiene(panel, max_year=args.max_year, targets=args.target)
    except ValueError as exc:
        print(f"[ERRO] {exc}", file=sys.stderr)
        return 2

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        f"painel: {panel_path} | <= {args.max_year} | {result['scope']['rows']} linhas | "
        f"overall_all={result['overall_status_all_targets']}"
    )
    for key, entry in result["by_target"].items():
        cage = entry["scorecard"]
        print(f"  [{key}] overall={cage['overall_status']}")
        for gate in cage["gates"]:
            print(
                f"    {gate['gate_id']} {gate['status']:<5} "
                f"{gate['observed_value']} {gate['unit']}"
            )
    print(f"json: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
