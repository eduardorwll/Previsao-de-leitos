"""CLI do modelo de timing de surto (B3).

Uso:
    uv run --no-sync python scripts/run_surge_timing.py \
        --target uti_adulto --train-end 2023 --eval-year 2024

Treina até `--train-end`, avalia em `--eval-year` e grava a tabela de flags em
`reports/runs/<run-id>/`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from previsao_leitos.demand.surge_timing import SurgeTimingModel, summarize_surge_timing


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Modelo de timing de surto (B3).")
    parser.add_argument("--target", default="uti_adulto")
    parser.add_argument("--panel", default="data/processed/rs_modeling_panel_v3.parquet")
    parser.add_argument("--train-end", type=int, default=2023)
    parser.add_argument("--eval-year", type=int, default=2024)
    parser.add_argument("--output-dir", default="reports/runs")
    parser.add_argument("--run-id", default="surge_timing")
    args = parser.parse_args(argv)

    panel = pl.read_parquet(args.panel)
    target_col = {
        "uti_adulto": "uti_adulto_diarias",
        "clinico": "clinico_pacientes_dia",
        "respiratorio": "respiratorio_pacientes_dia",
    }.get(args.target)
    if target_col is None:
        print(f"[erro] alvo desconhecido: {args.target}", file=sys.stderr)
        return 2

    train = panel.filter(pl.col("ano_epi") <= args.train_end)
    eval_df = panel.filter(pl.col("ano_epi") == args.eval_year)

    model = SurgeTimingModel().fit(train, target_col=target_col)
    pred = model.predict(eval_df)

    # rótulos reais para avaliação (só no ano histórico de avaliação)
    from previsao_leitos.demand.surge_timing import _weeks_to_peak

    labeled = _weeks_to_peak(panel, target_col, "nome_regiao_saude").filter(
        pl.col("ano_epi") == args.eval_year
    )
    pred = pred.join(
        labeled.select(["nome_regiao_saude", "ano_epi", "semana_epi", "weeks_to_peak"]),
        on=["nome_regiao_saude", "ano_epi", "semana_epi"],
        how="left",
    )

    summary = summarize_surge_timing(pred)
    out_dir = Path(args.output_dir) / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    pred.select(
        [
            "nome_regiao_saude",
            "ano_epi",
            "semana_epi",
            "weeks_to_peak",
            "weeks_to_peak_pred",
            "surge_flag",
        ]
    ).write_csv(out_dir / "surge_flags.csv")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"flags: {out_dir / 'surge_flags.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
