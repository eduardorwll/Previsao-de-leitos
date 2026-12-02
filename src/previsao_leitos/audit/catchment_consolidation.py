"""Consolidação Funcional Automática via Grafo de Referência W_ref (Feature F56 — H12).

Generaliza o achado conservativo da Norte (`F55`) para todo o estado (e para V2 Brasil):
qualquer micro-região identificada *ex-ante* em `train_df` (`zero_cap_rate > 5%` ou
`volume_beds < 5,0` leitos/dia) cujo polo receptor principal em `W_ref` absorva `>= 55%`
das diárias externas de UTI é consolidada funcionalmente a esse polo, conservando
exatamente 100% da massa estadual de leitos e internações (`max_abs_diff == 0.0`).

Fronteira obrigatória: Not for patient care or live clinical use.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from previsao_leitos.audit.tier_analysis import TARGET_COL_MAP
from previsao_leitos.domain import DataContractError, SplitPolicy

_SUM_PREFIXES: tuple[str, ...] = (
    "internacoes_",
    "pacientes_dia_",
    "uti_adulto_",
    "diarias_uti_",
    "hu_uti_",
    "clinico_",
    "respiratorio_",
    "leptospirose_",
    "trauma_",
    "cnes_",
)


@dataclass(frozen=True)
class CatchmentConsolidationCriteria:
    """Critérios determinísticos *ex-ante* para consolidação funcional via `W_ref` (H12)."""

    max_zero_cap_rate: float = 0.05
    min_volume_beds: float = 5.0
    min_referral_dominance: float = 0.55
    holdout_year: int = SplitPolicy().holdout_year


class CatchmentGraphConsolidator:
    """Consolidador funcional de micro-regiões via grafo externo `W_ref` (`<= train_end_year`)."""

    def __init__(self, criteria: CatchmentConsolidationCriteria | None = None) -> None:
        self._crit = criteria or CatchmentConsolidationCriteria()
        self._merge_map: dict[str, str] = {}
        self._mapping_table: pl.DataFrame = pl.DataFrame()

    @property
    def merge_map(self) -> dict[str, str]:
        return dict(self._merge_map)

    @property
    def mapping_table(self) -> pl.DataFrame:
        return self._mapping_table

    def fit(
        self,
        panel_df: pl.DataFrame,
        *,
        w_ref_df: pl.DataFrame,
        ibge_df: pl.DataFrame,
        train_end_year: int,
        target: str = "uti_adulto",
    ) -> CatchmentGraphConsolidator:
        """Aprende mapa determinístico de consolidação apenas em `ano_epi <= train_end_year`."""
        if train_end_year >= self._crit.holdout_year:
            raise DataContractError(
                f"Holdout {self._crit.holdout_year} lacrado: train_end_year={train_end_year}."
            )
        if target not in TARGET_COL_MAP:
            raise DataContractError(f"Alvo desconhecido em CatchmentGraphConsolidator: {target!r}")
        if int(panel_df["ano_epi"].max()) >= self._crit.holdout_year:  # type: ignore[arg-type]
            raise DataContractError(
                f"Painel contém ano >= holdout_year ({self._crit.holdout_year})."
            )

        occ_col, cap_col = TARGET_COL_MAP[target]
        train = panel_df.filter(pl.col("ano_epi") <= train_end_year)
        if train.is_empty():
            raise DataContractError(f"Janela de treino vazia para train_end_year={train_end_year}.")

        # 1. Identifica micro-regiões frágeis vs. polos elegíveis em <= train_end_year
        fragile: set[str] = set()
        eligible: set[str] = set()
        stats_by_ent: dict[str, tuple[float, float]] = {}
        for ent in sorted(train["nome_regiao_saude"].unique().to_list()):
            ent_s = str(ent)
            sub = train.filter(pl.col("nome_regiao_saude") == ent_s)
            vol = float(np.mean(sub[occ_col].cast(pl.Float64).fill_null(0.0).to_numpy() / 7.0))
            zcap = float(np.mean(sub[cap_col].cast(pl.Float64).fill_null(0.0).to_numpy() <= 0.0))
            stats_by_ent[ent_s] = (vol, zcap)
            if zcap > self._crit.max_zero_cap_rate or vol < self._crit.min_volume_beds:
                fragile.add(ent_s)
            else:
                eligible.add(ent_s)

        # 2. Fluxo externo W_ref agregado por (região origem -> região destino)
        ibge_map = (
            ibge_df.with_columns(
                pl.col("id_municipio").cast(pl.String).str.slice(0, 6).alias("_m6")
            )
            .select(["_m6", "nome_regiao_saude"])
            .unique("_m6")
        )
        w_ref_causal = w_ref_df
        for yr_col in ("ano_epi", "ano", "ano_cmpt"):
            if yr_col in w_ref_causal.columns:
                w_ref_causal = w_ref_causal.filter(pl.col(yr_col) <= train_end_year)
                break
        flow_col = (
            "diarias_uti_total"
            if "diarias_uti_total" in w_ref_causal.columns
            else "internacoes_urgencia_total"
        )
        flows = (
            w_ref_causal.with_columns(
                [
                    pl.col("id_municipio_residencia_6d").cast(pl.String).alias("_orig6"),
                    pl.col("id_municipio_estabelecimento_6d").cast(pl.String).alias("_dest6"),
                ]
            )
            .join(
                ibge_map.rename({"_m6": "_orig6", "nome_regiao_saude": "_reg_orig"}),
                on="_orig6",
                how="inner",
            )
            .join(
                ibge_map.rename({"_m6": "_dest6", "nome_regiao_saude": "_reg_dest"}),
                on="_dest6",
                how="inner",
            )
            .filter(pl.col("_reg_orig") != pl.col("_reg_dest"))
            .group_by(["_reg_orig", "_reg_dest"])
            .agg(pl.col(flow_col).cast(pl.Float64).fill_null(0.0).sum().alias("_flow"))
        )

        merge_map: dict[str, str] = {}
        rows: list[dict[str, object]] = []
        for ent_s in sorted(fragile):
            vol, zcap = stats_by_ent[ent_s]
            sf = flows.filter(pl.col("_reg_orig") == ent_s).sort("_flow", descending=True)
            tot = float(sf["_flow"].sum()) if sf.height > 0 else 0.0
            top_dest = ""
            top_share = 0.0
            merged_into = ent_s
            if sf.height > 0 and tot > 0.0:
                for cand in sf.to_dicts():
                    d_name = str(cand["_reg_dest"])
                    d_share = float(cand["_flow"]) / tot
                    if not top_dest:
                        top_dest = d_name
                        top_share = d_share
                    if d_name in eligible and d_share >= self._crit.min_referral_dominance:
                        merged_into = d_name
                        merge_map[ent_s] = d_name
                        break
            rows.append(
                {
                    "source_region": ent_s,
                    "volume_beds_train": vol,
                    "zero_cap_rate_train": zcap,
                    "top_wref_hub": top_dest,
                    "top_wref_share": top_share,
                    "consolidated_into": merged_into,
                    "was_consolidated": merged_into != ent_s,
                }
            )

        self._merge_map = merge_map
        self._mapping_table = pl.DataFrame(rows) if rows else pl.DataFrame()
        return self

    def transform(self, panel_df: pl.DataFrame) -> tuple[pl.DataFrame, float]:
        """Aplica consolidação conservando 100% da massa estadual e retorna `(df, max_abs_diff)`."""
        if int(panel_df["ano_epi"].max()) >= self._crit.holdout_year:  # type: ignore[arg-type]
            raise DataContractError(
                f"Painel contém ano >= holdout_year ({self._crit.holdout_year})."
            )
        if not self._merge_map:
            return panel_df, 0.0

        sum_cols = [c for c in panel_df.columns if c.startswith(_SUM_PREFIXES)]
        before_totals = {
            c: float(panel_df[c].cast(pl.Float64).fill_null(0.0).sum()) for c in sum_cols
        }

        mapped = panel_df.with_columns(
            [
                pl.col("nome_regiao_saude")
                .replace_strict(self._merge_map, default=pl.col("nome_regiao_saude"))
                .alias("_hub_entity"),
                (pl.col("nome_regiao_saude").is_in(list(self._merge_map))).alias("_is_merged_src"),
            ]
        )

        key_cols = ["_hub_entity", "ano_epi", "semana_epi"]
        aggs: list[pl.Expr] = []
        for col in panel_df.columns:
            if col in ("ano_epi", "semana_epi"):
                continue
            if col == "nome_regiao_saude":
                aggs.append(pl.col("_hub_entity").first().alias(col))
            elif col in sum_cols:
                aggs.append(pl.col(col).sum().alias(col))
            elif panel_df.schema[col].is_numeric():
                aggs.append(
                    pl.col(col)
                    .filter(~pl.col("_is_merged_src"))
                    .first()
                    .fill_null(pl.col(col).mean())
                    .alias(col)
                )
            else:
                aggs.append(
                    pl.col(col)
                    .filter(~pl.col("_is_merged_src"))
                    .first()
                    .fill_null(pl.col(col).first())
                    .alias(col)
                )

        out = (
            mapped.group_by(key_cols)
            .agg(aggs)
            .select(panel_df.columns)
            .sort(["nome_regiao_saude", "ano_epi", "semana_epi"])
        )

        max_abs_diff = 0.0
        for c in sum_cols:
            after_tot = float(out[c].cast(pl.Float64).fill_null(0.0).sum())
            max_abs_diff = max(max_abs_diff, abs(after_tot - before_totals[c]))
        return out, float(max_abs_diff)


__all__ = [
    "CatchmentConsolidationCriteria",
    "CatchmentGraphConsolidator",
]
