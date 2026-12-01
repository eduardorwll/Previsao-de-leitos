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

from previsao_leitos.cli.main import _resolve_panel_path
from previsao_leitos.demand.modeling import PROVISIONAL_2025_MAX_WEEK
from previsao_leitos.demand.surge_timing import (
    SurgeTimingModel,
    _weeks_to_peak,
    summarize_surge_timing,
)
from previsao_leitos.domain import DataContractError
from previsao_leitos.geo import SplitPolicy

_TARGET_COL_MAP: dict[str, str] = {
    "uti_adulto": "uti_adulto_diarias",
    "clinico": "clinico_pacientes_dia",
    "respiratorio": "respiratorio_pacientes_dia",
}


def run_surge_timing_eval(
    panel: pl.DataFrame,
    *,
    target: str,
    train_end: int,
    eval_year: int,
    allow_holdout: bool = False,
    eval_max_week: int | None = None,
) -> tuple[pl.DataFrame, dict[str, float]]:
    """Executa treino e avaliação do detector de timing sob guardas de holdout e fronteira anual."""
    target_col = _TARGET_COL_MAP.get(target)
    if target_col is None:
        raise DataContractError(f"alvo desconhecido: {target}")

    holdout_year = SplitPolicy().holdout_year
    if eval_year >= holdout_year and not allow_holdout:
        raise DataContractError(
            f"eval_year={eval_year} atinge o holdout ({holdout_year}); use `--allow-holdout`."
        )
    if train_end >= eval_year:
        raise DataContractError(
            f"train_end={train_end} deve ser estritamente menor que eval_year={eval_year}."
        )
    if eval_year == 2025 and (eval_max_week is None or eval_max_week > PROVISIONAL_2025_MAX_WEEK):
        raise DataContractError(
            "Avaliação de 2025 é provisória (G4 > 10%) e exige `--eval-max-week <= "
            f"{PROVISIONAL_2025_MAX_WEEK}`."
        )

    guarded = panel.filter(pl.col("ano_epi") <= eval_year)
    if not allow_holdout:
        guarded = guarded.filter(pl.col("ano_epi") < holdout_year)
    if eval_year == 2025 and eval_max_week is not None:
        guarded = guarded.filter(
            (pl.col("ano_epi") != 2025) | (pl.col("semana_epi") <= eval_max_week)
        )

    train = guarded.filter(pl.col("ano_epi") <= train_end)
    eval_df = guarded.filter(pl.col("ano_epi") == eval_year)
    if train.is_empty() or eval_df.is_empty():
        raise DataContractError(
            "Amostras insuficientes para surge_timing "
            f"(train={train.height}, eval={eval_df.height})."
        )

    model = SurgeTimingModel().fit(train, target_col=target_col)
    pred = model.predict(eval_df)

    # Rótulos reais computados estritamente até `eval_year` (nunca espiam `eval_year + 1`).
    labeled = _weeks_to_peak(guarded, target_col, "nome_regiao_saude").filter(
        pl.col("ano_epi") == eval_year
    )
    pred = pred.join(
        labeled.select(["nome_regiao_saude", "ano_epi", "semana_epi", "weeks_to_peak"]),
        on=["nome_regiao_saude", "ano_epi", "semana_epi"],
        how="left",
    )
    return pred, summarize_surge_timing(pred)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Modelo de timing de surto (B3).")
    parser.add_argument("--target", default="uti_adulto")
    parser.add_argument("--panel", default=None)
    parser.add_argument("--train-end", type=int, default=2023)
    parser.add_argument("--eval-year", type=int, default=2024)
    parser.add_argument("--eval-max-week", type=int, default=None)
    parser.add_argument("--allow-holdout", action="store_true", default=False)
    parser.add_argument("--output-dir", default="reports/runs")
    parser.add_argument("--run-id", default="surge_timing")
    args = parser.parse_args(argv)

    panel_path = _resolve_panel_path(args.panel, (args.eval_year,))
    panel = pl.read_parquet(panel_path)
    try:
        pred, summary = run_surge_timing_eval(
            panel,
            target=args.target,
            train_end=args.train_end,
            eval_year=args.eval_year,
            allow_holdout=args.allow_holdout,
            eval_max_week=args.eval_max_week,
        )
    except DataContractError as exc:
        print(f"[erro] {exc}", file=sys.stderr)
        return 2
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
