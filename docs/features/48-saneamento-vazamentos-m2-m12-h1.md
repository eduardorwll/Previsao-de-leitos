# F48 — Saneamento de Vazamentos M2–M12, Métrica de Fase H1 e Testes *Prove-It* (C-09)

> **Status:** ✅ Concluída (Onda 1 · Fatia 1A) · **Data:** 2026-11-30 · **Escopo:** `src/` + `tests/`  
> **Fronteira:** pesquisa aberta; *Not for patient care or live clinical use.*

## 1. Contexto

A auditoria metodológica de `5b6fa66` (`docs/audit/runs/2026-11-30/report.md`) identificou onze
falhas de vazamento, alinhamento de *splits* ou avaliação (`M2–M12`), além da necessidade de
instrumentar a métrica de fase `xcorr_lag` (`H1`) e materializar os testes *Prove-It* obrigatórios
previstos em `CONSTRAINTS.md` (`C-09`).

## 2. Correções implementadas

| ID | Módulo afetado | Correção aplicada |
| :--- | :--- | :--- |
| **M2** | `src/previsao_leitos/demand/modeling.py` | `attach_capacity` passa a receber `train_end_year` explícito (eliminando `ano_epi <= 2022` hardcoded) para impedir vazamento de `_mean_tr` e capacidade futura nos folds `2019–2023`. |
| **M3** | `src/previsao_leitos/audit/model_benchmark.py` | Teste de monotonicidade perturbando as colunas efetivamente presentes em `splits.feature_cols` (`*_lag0..2`) em vez de `"prob_enchente_f03_oof"` ausente. |
| **M4** | `src/previsao_leitos/demand/surge_timing.py`, `scripts/run_surge_timing.py` | `.shift(-2)` movido para dentro de `.over(entity_col)`, tratamento seguro de `NaN`/`argmax` na rotulagem de surto iminente e respeito estrito à guarda de holdout no painel. |
| **M5** | `src/previsao_leitos/geo/panel_builder.py`, `src/previsao_leitos/demand/hierarchical_bayes.py`, `tests/unit/test_demand_registry_and_benchmark.py` | `SplitPolicy.holdout_year = 2026` consolidado conforme `ADR-0011` (Opção A) e testes corrigidos para disparar guarda com `eval_df` não vazio (`match="holdout"`). |
| **M6** | `src/previsao_leitos/audit/backtest.py`, `src/previsao_leitos/demand/modeling.py` | `eval_max_week` restrito exclusivamente ao ano `2025` (sem truncar `2019–2024`) e correção em `make_modeling_splits` para não saltar `2023` quando `eval_year=2025`. |
| **M7** | `src/previsao_leitos/demand/models.py` | `RegimeStackedAgaciForecaster` congela `self._thr` em `fit_calibration` (`cal_df`) em vez de recomputá-lo sobre `eval_df`. |
| **M8** | `src/previsao_leitos/geo/enso_teleconnections.py` | Correção do `publication_lag_days` do NOAA ONI para impedir vazamento de SST futura a partir do mês central do trimestre. |
| **M9 + H1** | `src/previsao_leitos/audit/model_benchmark.py`, `src/previsao_leitos/audit/backtest.py` | Ordenação explícita por `week_col` em `_peak_timing_error` e inclusão de `xcorr_lag` e `event_mae` no sumário e por ano. |
| **M10** | `src/previsao_leitos/demand/registry.py`, `src/previsao_leitos/audit/metrics.py` | Propagação de `--seed` a todas as fábricas do registro e adoção de `basin_cluster_bootstrap_ci` (`ADR-0003`). |
| **M11–M12** | `src/previsao_leitos/demand/baselines.py`, `backtest.py`, `adaptive_conformal.py` | Habilitação de `include_ratchet` no backtest, remoção de constantes fictícias em `_scorecard_from_row`, fronteira causal `cal -> eval`, correção de P50 no `PersistenceForecaster` e `online=True` em `f041_agaci`/`f041_spci`. |
| **C-09** | `tests/unit/test_leakage.py` | Suíte *Prove-It* dedicada verificando zero vazamento temporal e espacial em `M2–M12`. |

## 3. Verificação

- Commit atômico `a254abd`: `262 passed`, cobertura `86,20%`, zero violações em `ruff`, `mypy` e `check_constraints.py`.
