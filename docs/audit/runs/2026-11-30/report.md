# Relatório de Auditoria — 2026-11-30

**Auditor:** Equipe de Auditoria Independente / Consolidação Pós-Survey (M0 / R1) · **Modo:** leitura e registro de governança · **Commit:** `5b6fa66`
**Escopo:** metodologia, dados, resultados, documentação, governança (ADRs) e abordagens.

> **Pesquisa aberta e avaliação metodológica — Not for patient care or live clinical use.**

---

## 1. Sumário executivo

- **Gates mecânicos verdes no ponto de partida (`5b6fa66`), mas a suíte atual não detecta vazamentos críticos nem defeitos da régua:** o pré-voo completo (`reports/audit/preflight-20261130T142044Z.json`) retornou `"ok"` em todos os 8 *gates* (`ruff`, `mypy`, `pytest` com `250 passed, 1 deselected`, `constraints`, `pip_audit`, `uv_frozen`, `hygiene`, `backtest`). Contudo, o teste obrigatório *Prove-It* `C-09` (`tests/unit/test_leakage.py`) inexiste e os testes de bloqueio de *holdout* em `tests/unit/test_demand_registry_and_benchmark.py:116-119,294-305` passam por acidente sobre `eval_df` vazio (`M5`).
- **Vazamentos temporais e falhas de isolamento invalidam a comparabilidade da linha de base atual (`M1–M12`):** o OOF hidrológico F03 (`M1`) normaliza chuvas/API/remanso, calcula `sev_p90_train`, ajusta `TemperatureScaler` globalmente e filtra `ano_epi < yr` em vez de `target_ano_epi < yr`; `attach_capacity` fixa `ano_epi <= 2022` (`M2`); o teste de monotonicidade perturba coluna ausente (`M3`); `RegimeStackedAgaciForecaster` recalcula o limiar em `eval_df` (`M7`); NOAA ONI vaza SST futura com `publication_lag_days = 32` (`M8`); `eval_max_week` trunca todas as *folds* do *backtest* em vez de apenas `2025`, e `make_modeling_splits(..., eval_year=2025)` salta `2023` (`M6`). Além disso, há falhas na calibração `cal -> eval` de 1 semana, em `PersistenceForecaster`, nos *scorecards* com constantes fictícias, em `f041_agaci`/`f041_spci` sem `online=True` (`M11–M12`), na propagação de `--seed` e no *bootstrap* sem agrupamento por bacia (`M10`).
- **Desvios de imutabilidade de painéis, higiene multi-alvo, calendário ISO e LGPD (`D1–D5`):** `rs_modeling_panel_v3.parquet` (`<= 2024`) foi sobrescrito com dados `2010–2025` (`sha256: 0345bc05...`, idêntico a `rs_modeling_panel_v3_2025.parquet`); `build_srag_region_week.py` mistura `dt.year()` com `dt.week()`; `hygiene_runner.py` audita apenas `uti_adulto` e `run_hygiene_rs.py --max-year 2025` sobrescreve `rs_v3_2024.json`; microdados brutos `data/raw/srag/INFLUD19..24.parquet` (~290,6 MiB) seguem em disco e `srag_uti_region_week.parquet` contém células `0 < n < 5` sem supressão.
- **Inconsistências graves entre código, relatórios, PDF e ADRs (`Doc1–Doc4`, `R1–R5`):** `scripts/build_relatorio_tecnico.py` mistura 4 ocorrências conflitantes (3 contagens distintas de testes: `242/250/236`; 2 taxas de cobertura: `85%/84%`), declara SIVEP-Gripe como *"Solicitada"* após o piloto F43, contradiz-se sobre 2025 vs. 2026 como *holdout*, injeta *backticks* Markdown crus em HTML e embute números *hardcoded*; faltam `mase_pooled`, `xcorr_lag` e `event_mae` no sumário oficial de *backtest*, falta ADR formal de promoção do `gbdt_agaci`, e o *baseline* limpo `v20_clean_baseline` ainda não foi gerado.
- **Deliberação de governança concluída (R1) e plano de remediação em 3 Ondas:** o usuário aprovou a **Opção A** para `ADR-0011` (manter `SplitPolicy.holdout_year = 2026` por emenda formal, trava programática estrita `semana_epi <= 44` apenas para `2025` enquanto `G4 > 10%`, separação imutável `<= 2024` vs. `2025`, alinhamento de `hierarchical_bayes.py` e selo absoluto em `2026`) e a **Opção B** para `ADR-0005` (supressão `n < 5` restrita às saídas publicadas e aos agregados SRAG — incluindo extração coordenada não-UTI + corte *vintage* `DT_DIGITA <= t_0` para `H2`/`H3` antes de remover `data/raw/srag/INFLUD19..24.parquet` — preservando as séries regionais agregadas de demanda nos painéis de modelagem). A recomendação central é executar a **Onda 1** (Fatias 1A, 1B e 1C) com separação estrita Implementer/Verifier antes de qualquer experimento pré-registrado das Ondas 2 e 3 (`H2–H8`).

### Snapshot do Pré-Voo (`reports/audit/*-20261130T142044Z.*`, commit `5b6fa66`)

**Status dos 8 *gates* (`preflight-20261130T142044Z.json`):** `ruff: ok` · `mypy: ok` · `pytest: ok` · `constraints: ok` · `pip_audit: ok` · `uv_frozen: ok` · `hygiene: ok` · `backtest: ok`.

**Métricas consolidadas do *smoke backtest* (`metrics-20261130T142044Z.csv`, alvo `uti_adulto`, `folds=2024-2025`, `eval_max_week=44`, `n_folds=2`):**

| Candidato | `mase_median` | `mase_worst` | `mase_best` | `coverage_median` | `peak_abs_median` | `delta_r2_median` | `sign_hit_median` | `wmape_median` | `erro_pct_mediana` | `erro_pct_p90` | `subestimacao_pct` | `monotonic_violations` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gbdt_agaci` | 0,971474 | 0,978290 | 0,964658 | 0,787879 | 7,566667 | 0,052776 | 0,611607 | 9,215481 | 8,747384 | 31,207772 | 0,468182 | 0 |
| `persistencia` | 1,000000 | 1,000000 | 1,000000 | 0,689773 | 2,466667 | 0,000000 | 0,000000 | 9,357171 | 9,082206 | 32,266821 | 0,475379 | 0 |

**Métricas por ano (`metrics_per_year-20261130T142044Z.csv`):**

| `eval_year` | Candidato | `mase_pooled` | `coverage_p10_p90` | `delta_r2` | `peak_abs_weeks` |
| :---: | :--- | ---: | ---: | ---: | ---: |
| 2024 | `gbdt_agaci` | 0,997598 | 0,784848 | 0,027668 | 3,200000 |
| 2024 | `persistencia` | 1,000000 | 0,666667 | 0,000000 | 1,866667 |
| 2025 | `gbdt_agaci` | 0,970561 | 0,790909 | 0,077884 | 11,933333 |
| 2025 | `persistencia` | 1,000000 | 0,712879 | 0,000000 | 3,066667 |

> **Observação crítica sobre o *smoke backtest* acima:** devido a `M6` (`backtest.py:309-312`), `--eval-max-week 44` truncou também o ano `2024` (além de `2025`), e o modelo usou `rs_f03_hydro_oof_v3_2025.parquet` afetado por `M1`. Esses números servem apenas como fotografia pré-saneamento em `5b6fa66` e **não** constituem linha de base válida.

---

## 2. Achados

### 2.1 Metodologia

| # | Severidade | Achado | Evidência | Correção proposta |
| :--- | :--- | :--- | :--- | :--- |
| **M1** | Crítico | **Vazamento causal no OOF hidrológico F03:** `ctx_rain_mean/std`, z-scores de API/remanso e `sev_p90_train` são calculados globalmente em `ano_epi <= train_end_year`; o loop expansivo filtra `ano_epi < yr` em vez de `target_ano_epi < yr` (vazando semanas 51–52 de `yr - 1`); o *post-train* pontua múltiplos anos com modelo único (`train_end_year=2023` pontua `2024`); e `TemperatureScaler` é ajustado uma única vez em `cal_year` e aplicado retroativamente a todas as *folds* anteriores (`2011..cal_year-1`). | `scripts/run_rs_f03_hydrology.py:150-184`; `src/previsao_leitos/hydrology/oof.py:348-393,502-505` | Calcular `ctx_rain_mean/std`, `_z_stats` e `sev_p90_train` estritamente dentro de cada *fold* expansivo (`ano_epi <= yr - 1` / `target_ano_epi < yr`), ajustar `TemperatureScaler` por *fold* (nunca retroativamente), e pontuar cada ano estritamente com modelo treinado até `yr - 1` (ou `<= train_end_year` causal por ano). |
| **M2** | Crítico | **`attach_capacity` com corte `<= 2022` *hardcoded*:** `make_modeling_splits` não repassa `active_policy.train_end_year`, fazendo `attach_capacity` calcular `_mean_tr`, `_cap_med` e `porte_regional` sobre `ano_epi <= 2022` mesmo em *folds* de `2019–2023` (vazando capacidade/demanda futura) e ignorando `2023` quando `eval_year=2025`. | `src/previsao_leitos/demand/modeling.py:178-240,206,277-279` | Parametrizar `attach_capacity(..., train_end_year: int)` e repassar explicitamente `active_policy.train_end_year` a partir de `make_modeling_splits`. |
| **M3** | Alto | **Teste de monotonicidade inoperante (`_count_shock_response_violations`):** perturba `"prob_enchente_f03_oof"` em `eval_df`, mas `prepare_global_demand_splits` entrega apenas colunas defasadas (`prob_enchente_f03_oof_lag0`, `_lag1`, `_lag2`) em `splits.feature_cols`; logo `raised == base` e o contador reporta `0` por vacuidade. | `src/previsao_leitos/audit/model_benchmark.py:43,83-100`; `src/previsao_leitos/demand/datasets.py:209` | Perturbar todas as colunas efetivamente presentes em `splits.feature_cols` derivadas de `prob_enchente_f03_oof` (ex.: `_lag0..2`) no teste de resposta ao choque. |
| **M4** | Alto | **`surge_timing` com deslocamento entre entidades, `NaN`/`argmax` e ausência de guarda de *holdout*:** `.shift(-2)` está encadeado fora de `.over(entity_col)`, cruzando fronteiras regionais; `np.argmax(seg)` seleciona índice do primeiro `NaN` quando há nulos; `run_surge_timing.py` rotula `panel` inteiro sem filtro de ano/holdout, permitindo espiar `eval_year + 1`. | `src/previsao_leitos/demand/surge_timing.py:30-38,45-49`; `scripts/run_surge_timing.py:35,45-46,54-61` | Mover `.shift(-2)` para dentro de `.over(entity_col)`, tratar fatias com `NaN`/`all-NaN` antes de `argmax` (`np.nanargmax` / guarda explícita) e restringir a rotulagem no painel por ano/holdout antes de `_weeks_to_peak`. |
| **M5** | Alto | **Divergência de `SplitPolicy.holdout_year` e testes de *holdout* aprovados por acidente:** `panel_builder.py:22`, `cli/main.py:104` e `build_rs_modeling_panel.py:24` já usam `2026`, mas `hierarchical_bayes.py:56` ainda usa `2025`. Em `test_demand_registry_and_benchmark.py`, `_synthetic_panel()` vai só até `2024`, fazendo `eval_year=2025` passar `pytest.raises(DataContractError)` por `eval_df` vazio (`datasets.py:233-234`), não pela guarda de *holdout*. | `src/previsao_leitos/geo/panel_builder.py:16-22`; `src/previsao_leitos/demand/hierarchical_bayes.py:56`; `tests/unit/test_demand_registry_and_benchmark.py:25-27,116-119,294-305` | Conforme **ADR-0011 Opção A**, manter `holdout_year = 2026` como default global, alinhar `hierarchical_bayes.py` para `2026`, e atualizar os testes para painel com `2026` e `pytest.raises(DataContractError, match="holdout")`. |
| **M6** | Crítico | **`eval_max_week` trunca todos os anos e `make_modeling_splits` salta `2023`:** `backtest.py` aplica `semana_epi <= eval_max_week` a todo `year` em `eval_years` (truncando `2019–2024` além de `2025`); `make_modeling_splits(..., eval_year=2025)` com `SplitPolicy()` default (`train_end_year=2022`) coloca `cal=2024` e descarta `2023`. | `src/previsao_leitos/audit/backtest.py:309-312`; `src/previsao_leitos/demand/modeling.py:269,293-319` | Aplicar `eval_max_week` exclusivamente quando `year == 2025` (com trava obrigatória enquanto `G4 > 10%`), e ajustar `make_modeling_splits` para `train_end_year = eval_year - 2` quando `policy=None` (incluindo `2023` no treino de `eval_year=2025`). |
| **M7** | Alto | **Vazamento de limiar em `RegimeStackedAgaciForecaster`:** `fit_calibration` não persiste `self._thr` e `_blend_p50` recalcula `np.nanquantile(vol, self._q)` sobre o `eval_df` inteiro, vazando semanas futuras da avaliação. | `src/previsao_leitos/demand/models.py:366-390` | Armazenar `self._thr` congelado durante `fit_calibration` em `cal_df` e reutilizá-lo em `_blend_p50` durante `predict`. |
| **M8** | Alto | **Vazamento futuro no NOAA ONI (`publication_lag_days`):** `data_ref = date(year, center_month, 1)` soma apenas `publication_lag_days = 32` (`AMJ` -> `1 mai + 32d = 2 jun`, antes do encerramento de `junho`; análogo para `MAM` -> `1 abr + 32d = 3 mai`), disponibilizando ONI trimestral antes do encerramento do próprio trimestre e antes da publicação oficial da NOAA. | `src/previsao_leitos/geo/enso_teleconnections.py:22-35,70-71,105,157` | Corrigir a âncora temporal/lag de publicação do ONI (ex.: fim do trimestre ou `publication_lag_days` causal a partir do último mês do trimestre + atraso de divulgação NOAA) garantindo zero uso de SST futura. |
| **M9** | Médio | **Bug de ordenação/índice em `_peak_timing_error` e ausência de `xcorr_lag` (`H1`):** `_peak_timing_error` agrupa sem ordenar por `week_col` e subtrai índices posicionais `arg_max()` em vez de valores de `week_col`; `_peak_errors` em `backtest.py` depende de pré-ordenação implícita sem `maintain_order=True`. Não há métrica `xcorr_lag`. | `src/previsao_leitos/audit/model_benchmark.py:103-128`; `src/previsao_leitos/audit/backtest.py:42-64,114-156` | Ordenar explicitamente por `week_col` dentro de cada grupo, indexar o valor real de `week_col` no pico e adicionar `xcorr_lag` (`H1`) em `backtest.py` e `model_benchmark.py`. |
| **M10** | Médio | **Semente fixa em `registry.py` e *bootstrap* regional em vez de bacia:** `CandidateSpec.factory` ignora `--seed` (`random_state=42` *hardcoded*); `evaluate_probabilistic_predictions` usa `block_col="nome_regiao_saude"` em vez de `basin_cluster_bootstrap_ci` por `bacia_id` (`ADR-0003:14`). | `src/previsao_leitos/demand/registry.py:48-166`; `src/previsao_leitos/audit/model_benchmark.py:64-80,329`; `src/previsao_leitos/audit/metrics.py:66-116,284-317` | Propagar `seed` a todas as fábricas do `registry.py` e adotar `basin_cluster_bootstrap_ci` (`bacia_id`) no benchmark conforme `ADR-0003`. |
| **M11–M12** | Alto | **Cinco falhas de avaliação e calibração sequencial:** (1) `run_rolling_backtest` passa `include_ratchet=False`; (2) `_scorecard_from_row` grava constantes fictícias `interior_specificity=1.0` e `ece=0.0`; (3) fronteira `cal -> eval` de 1 semana (`cal_df` inclui `target_semana_epi == 52`, ainda não observada na origem `semana_epi == 51` do primeiro alvo de `eval_df`, `h=2`); (4) `PersistenceForecaster` e `SeasonalNaiveForecaster` (ambos herdando de `_AnchorResidualBaseline` em `baselines.py`) somam `self._residual_quantiles[0.50]` ao `P50`, e `tests/unit/test_demand_registry_and_benchmark.py:111-113` afirma esse deslocamento residual; (5) `f041_agaci` e `f041_spci` omitem `online=True` em `registry.py`. | `src/previsao_leitos/audit/backtest.py:335`; `src/previsao_leitos/audit/model_benchmark.py:305,503-514`; `src/previsao_leitos/demand/modeling.py:293-323`; `src/previsao_leitos/demand/adaptive_conformal.py:132-250,499-602`; `src/previsao_leitos/demand/baselines.py:23-87`; `tests/unit/test_demand_registry_and_benchmark.py:111-113`; `src/previsao_leitos/demand/registry.py:290-302` | Habilitar `include_ratchet=True`, remover constantes fictícias de `_scorecard_from_row`, impor guarda de maturação de `h=2` semanas na fronteira `cal -> eval`, corrigir `_AnchorResidualBaseline` (`PersistenceForecaster` e `SeasonalNaiveForecaster`) para `P50 = anchor` puro (atualizando `tests/unit/test_demand_registry_and_benchmark.py:111-113` na Fatia 1A) e definir `online=True` em `f041_agaci`/`f041_spci`. |
| **C-09** | Crítico | **Testes *Prove-It* obrigatórios ausentes:** `tests/unit/test_leakage.py` exigido por `CONSTRAINTS.md:22` desde a Etapa 1 não existe no repositório. | `CONSTRAINTS.md:22`; `ls tests/unit/test_leakage.py` | Criar `tests/unit/test_leakage.py` cobrindo invariante de perturbação futura (`>= 2024` sem alterar treino `<= 2022`) e regressão para `M1–M12` e `D1–D5`. |

---

### 2.2 Dados

| # | Severidade | Achado | Evidência | Correção proposta |
| :--- | :--- | :--- | :--- | :--- |
| **D1** | Crítico | **Microdados brutos SIVEP-Gripe em disco local:** 6 arquivos `INFLUD19.parquet`..`INFLUD24.parquet` (~290,6 MiB, 194 colunas cada) permanecem em `data/raw/srag/` após o piloto F43. | `data/raw/srag/INFLUD19.parquet`..`INFLUD24.parquet` | Conforme **ADR-0005 Opção B**, extrair antes o agregado regional semanal SRAG não-UTI + corte *vintage* `DT_DIGITA <= t_0` (`H2`/`H3`, sem ler 2026) e remover obrigatoriamente `data/raw/srag/INFLUD19..24.parquet`. |
| **D2** | Alto | **Painel histórico `<= 2024` sobrescrito com `2025`:** `build_rs_modeling_panel.py` grava por padrão em `rs_modeling_panel_v3.parquet` com `--max-year 2025`, tornando `rs_modeling_panel_v3.parquet` (`25.020` linhas, `2010–2025`, `sha256: 0345bc05...`) idêntico a `rs_modeling_panel_v3_2025.parquet`, violando `ADR-0011:11-12`. | `scripts/build_rs_modeling_panel.py:111-113`; `data/processed/rs_modeling_panel_v3.manifest.json` | Restaurar e versionar de forma imutável `rs_modeling_panel_v3.parquet` (`<= 2024`) separado de `rs_modeling_panel_v3_2025.parquet` (`<= 2025`), com *flags* e saídas padrão distintas. |
| **D3** | Alto | **Ausência de supressão LGPD `n < 5` nos agregados SRAG e desacordo com ADR-0005:** `build_srag_region_week.py` não chama `suppress_small_cells` (`srag_uti_region_week.parquet` tem `3.709` linhas `0 < srag_uti_adm < 5` e `2.505` linhas `0 < srag_covid_uti < 5`), enquanto `build_rs_panel_v3.py:104` desliga `suppress_demand_microstrata=False` nos painéis regionais. | `scripts/build_srag_region_week.py:67-76`; `scripts/build_rs_panel_v3.py:104`; `src/previsao_leitos/ingestion/lgpd.py:27-104` | Conforme **ADR-0005 Opção B**, aplicar `suppress_small_cells` ($n < 5$) em `srag_uti_region_week.parquet`, no novo agregado não-UTI (`H2`/`H3`) e em todas as tabelas/saídas publicadas (PDF, relatórios, `comparison.csv`), preservando as séries regionais agregadas de demanda nos painéis internos de modelagem. |
| **D4** | Médio | **Mistura de ano civil com semana ISO na agregação SRAG:** `DT_SIN_PRI` usa `dt.year()` combinado com `dt.week()`, deslocando semanas de virada de ano (ex.: `2024-12-30` recebe `ano=2024, semana=1`). | `scripts/build_srag_region_week.py:54-55` | Substituir `dt.year()` por `dt.iso_year()` junto com `dt.week()` em `build_srag_region_week.py` e no extrator `H2`/`H3`. |
| **D5** | Médio | **Higiene restrita a um alvo e sobrescrita do JSON de 2024:** `hygiene_runner.py` avalia G3/G4 somente em `AUDIT_TARGET_KEY = "uti_adulto"` (omitindo `uti_total`, `clinico`, `respiratorio`); `run_hygiene_rs.py --max-year 2025` grava por padrão em `reports/hygiene/rs_v3_2024.json`. | `src/previsao_leitos/audit/hygiene_runner.py:47,92-109`; `scripts/run_hygiene_rs.py:39-43` | Estender G1/G3/G4 a todos os alvos aplicáveis e derivar automaticamente `--output` a partir de `--max-year` (ex.: `rs_v3_2024.json` vs. `rs_v3_2025.json`). |

---

### 2.3 Resultados

| # | Severidade | Achado | Evidência | Correção proposta |
| :--- | :--- | :--- | :--- | :--- |
| **R1** | Alto | **Ausência da linha de base limpa pós-saneamento (`v20_clean_baseline`):** o diretório `reports/runs/v20_clean_baseline` não existe; todas as métricas publicadas (`v17_champion`, `f46_final`, `audit_smoke`) carregam os vazamentos e artefatos de `M1–M12`. | `reports/runs/` (listagem de diretórios no Survey 1); `ORIGINAL_REQUEST.md` R4 | Após concluir as Fatias 1A e 1B, gerar `reports/runs/v20_clean_baseline` cobrindo `2019–2024` + `2025 (semana <= 44)`. |
| **R2** | Médio | **Sumário oficial de *backtest* omite `mase_pooled`, `xcorr_lag` e `event_mae`:** `summarize_backtest` agrega apenas `mase_macro` (`mase_median`, `mase_mean`, `mase_worst`, `mase_best`) e `peak_abs_weeks`, sem reportar MASE *pooled*, defasagem de fase por correlação cruzada (`H1`) e MAE em eventos (`event_mae`). | `src/previsao_leitos/audit/backtest.py:251-281`; `docs/audit/HARNESS.md:102` | Incluir `mase_pooled`, `xcorr_lag` e `event_mae` no `backtest_summary.csv` conforme regra de ouro 5 (`pooled` + `mediana` + `pior fold`). |
| **R3** | Médio | **`backtest_per_year.csv` omite a coluna `target`:** em execuções multi-alvo (`uti_adulto,clinico,respiratorio`), `cli/main.py` seleciona apenas `["eval_year", "candidate", "mase_pooled", "coverage_p10_p90", "delta_r2", "peak_abs_weeks"]`, impossibilitando filtrar por alvo sem cruzar outros arquivos. | `src/previsao_leitos/cli/main.py:762-776` | Adicionar `"target"` à seleção de colunas exportadas em `backtest_per_year.csv`. |
| **R4** | Alto | **2025 segue censurado à direita (`G4 = 37,95% FAIL`) e UTI mantém regime de *nowcast* (`ΔR² ≈ 0,078`):** a avaliação 2025 truncada em `semana <= 44` permanece provisória e o erro de fase em UTI em 2025 atingiu `11,93` semanas no *smoke test* (`peak_abs_weeks`). | `reports/runs/f46_final/run_manifest.json:27-32`; `reports/audit/metrics_per_year-20261130T142044Z.csv:4` | Manter 2025 rotulado como provisório (`semana <= 44`) até `G4 <= 10%` e atacar o gargalo informacional/fase com as hipóteses pré-registradas `H2–H8`. |
| **R5** | Médio | **Cobertura empírica do campeão no *smoke* abaixo da banda nominal (78,8% vs. 80%):** no *smoke* `2024–2025`, `gbdt_agaci` obteve `coverage_median = 0,7879` (`0,7848` em 2024; `0,7909` em 2025), reforçando a necessidade de recalibrar e reavaliar após corrigir `M1`, `M6` e a fronteira `cal -> eval` (`M11–M12`). | `reports/audit/metrics-20261130T142044Z.csv:2`; `reports/audit/metrics_per_year-20261130T142044Z.csv:2,4` | Reavaliar cobertura em `v20_clean_baseline` (com todas as *folds* `2019–2025 <= 44` e fronteira `h=2` corrigida). |

---

### 2.4 Documentação

| # | Severidade | Achado | Evidência | Correção proposta |
| :--- | :--- | :--- | :--- | :--- |
| **Doc1** | Alto | **Gerador de PDF (`scripts/build_relatorio_tecnico.py`) com valores *hardcoded*, contradições e Markdown cru:** contém 4 ocorrências conflitantes (3 contagens distintas de testes: `242/250/236`; 2 taxas de cobertura: `85%/84%`), lista SIVEP como `"Solicitada"` após F43 (`pending_items.py:30-31`), mistura holdout `2025+` vs. `2026`, exibe *backticks* literais em HTML (violando `padrao-relatorio-tecnico-pdf.md:11-12`), embute contagens *hardcoded* em `fig_capacity()` e descreve incorretamente `QuantileGBDTForecaster` como `pinball loss` (`models.py:54` usa `squared_error` + quantis de resíduo). | `scripts/build_relatorio_tecnico.py:2,36-37,66-80,247-262,414,433,444-468,500,565,584-595,664-667,716,747-774,797,895-944`; `src/previsao_leitos/audit/pending_items.py:30-31` | Refatorar `build_relatorio_tecnico.py` na Fatia 1C para ler métricas/contagens/testes dinamicamente de manifestos e CSVs de `v20_clean_baseline`, remover *backticks* crus, alinhar o banner LGPD (`ADR-0005 Opção B`) e corrigir o status da SIVEP em `pending_items.py`. |
| **Doc2** | Médio | **Ausência de ADR formal de promoção do `gbdt_agaci`:** `docs/adr/` cobre `0001`–`0011`, mas a troca do campeão `gbdt_conformal` para `gbdt_agaci` não possui ADR dedicado. | `docs/adr/` (ausência de `0012`); `docs/PROGRESSO.md:114,152` | Criar ADR formal documentando a promoção do `gbdt_agaci` (e critérios sobre `v20_clean_baseline`) na Fatia 1C. |
| **Doc3** | Médio | **`CHANGELOG.md`, `CONSTRAINTS.md` e `docs/PROGRESSO.md` dessincronizados:** `CHANGELOG.md` mistura entradas de `2026-11-30` dentro de `[1.3.0] — 2026-11-26` e duplica `## [Unreleased]`; `CONSTRAINTS.md` lista `-m "not slow"`, `C-09` como *Planned* e `C-10` com `pint`; `PROGRESSO.md` ainda exibe Etapa 3 `99%`, `Marco M1/M2` desmarcados e `242 testes`. | `CHANGELOG.md:5,31,60,68,73,78`; `CONSTRAINTS.md:16,22-23`; `docs/PROGRESSO.md:16,72-73,114,120-122,149,152` | Sincronizar `CHANGELOG.md`, `CONSTRAINTS.md` e `docs/PROGRESSO.md` ao concluir as Fatias 1A–1C. |
| **Doc4** | Médio | **Deriva em `AGENTS.md`, `README.md`, `MISSION-BRIEF.md`, `IDEIAS-MELHORIA.md` e `POSSIBILIDADES-MELHORIA.md`:** `AGENTS.md` ainda cita `docs/adr/ (0001–0005)` e `"2025 como holdout intocado"`; `README.md` traz *badges* `v1.4.0`, `84.9%`, `183 testes`, `2025 lacrado`, `ADRs (0001–0007)`; os documentos de ideias (`2026-11-28`) ignoram resultados de `F39`, `F40`, `F43`, `F45`, `F46`. | `AGENTS.md:25,38`; `README.md:13,18,77,197-198,210,249`; `docs/IDEIAS-MELHORIA.md:21,47`; `docs/POSSIBILIDADES-MELHORIA.md:16,38-40,122`; `docs/audit/MISSION-BRIEF.md:28` | Atualizar todos esses documentos na Fatia 1C com o estado consolidado pós-`v20_clean_baseline` e as emendas das ADRs `0005` e `0011`. |

---

### 2.5 Decisões de Governança Deliberadas (R1)

Ambas as decisões de governança requeridas antes da alteração de código e contratos foram deliberadas explicitamente pelo usuário em `2026-11-30` e formalizadas nas respectivas ADRs:

1. **Holdout 2025 vs. 2026 (`docs/adr/0011-transicao-avaliacao-2025.md` — Emenda 2026-11-30, Opção A):**
   - Manter `SplitPolicy.holdout_year = 2026` como default global (`panel_builder.py`, `cli/main.py`, `build_rs_modeling_panel.py`) e alinhar `src/previsao_leitos/demand/hierarchical_bayes.py` para `holdout_year: int = 2026`.
   - Impor trava programática obrigatória de truncamento **exclusivamente** para `2025` (`semana_epi <= 44`) enquanto `G4 > 10%`, proibindo truncamento acidental de `2019–2024` no *backtest*.
   - Restaurar e manter imutável `data/processed/rs_modeling_panel_v3.parquet` (`<= 2024`) separado de `data/processed/rs_modeling_panel_v3_2025.parquet` (`<= 2025`).
   - Manter `2026` **estritamente lacrado** (jamais lido).
2. **Fronteira LGPD `n < 5` (`docs/adr/0005-data-layer-and-lgpd.md` — Emenda 2026-11-30, Opção B):**
   - Restringir `suppress_small_cells` ($0 < n < 5$) às **tabelas e saídas publicadas** (relatórios, PDF, CSVs comparativos por região) e aos **agregados derivados de microdados SIVEP-Gripe** (`srag_uti_region_week.parquet` e novo agregado regional semanal não-UTI + corte *vintage* `DT_DIGITA <= t_0` para `H2`/`H3`), preservando as séries regionais agregadas de demanda nos painéis internos de modelagem (`rs_modeling_panel_v3*.parquet`).
   - Manter **zero colunas PII** em consultas, *cache* e arquivos locais.
   - Coordenar a extração da agregação regional semanal SRAG não-UTI + corte *vintage* `DT_DIGITA <= t_0` (calendário ISO `dt.iso_year()` + `dt.week()`, supressão `n < 5`, zero leitura de 2026) **antes** da remoção obrigatória de `data/raw/srag/INFLUD19.parquet`..`INFLUD24.parquet`, e atualizar o banner LGPD no PDF sem contradição com a `ADR-0005`.

---

## 3. Divergências documentais

| Onde | Diz | Valor correto | Fonte |
| :--- | :--- | :--- | :--- |
| `scripts/build_relatorio_tecnico.py:433,664,797,895-896` | `242 testes / 85%`, `250 passed`, `236 testes / 84%` — 4 ocorrências conflitantes (3 contagens distintas de testes: `242/250/236`; 2 taxas de cobertura: `85%/84%`) | `250 passed, 1 deselected` em `5b6fa66` (e ler dinamicamente do artefato após `C-09`) | `reports/audit/pytest.log:31` |
| `scripts/build_relatorio_tecnico.py:414` e `pending_items.py:30-31` | SIVEP-Gripe / SRAG listada como `"Solicitada"` | Dados abertos SIVEP-Gripe baixados (`INFLUD19..24.parquet`), piloto F43 executado e rejeitado como feature direta; re-piloto `H3` com não-UTI + `DT_DIGITA` planejado | `docs/features/43-piloto-srag.md`; `data/raw/srag/` |
| `scripts/build_relatorio_tecnico.py:565,665-666,716,747,897` | Alterna entre `"Holdout intocado: Ano lacrado (2025+)"`, `"Escopo: 2010–2024"`, `"O holdout de 2025 nunca é lido"`, `"Holdout: 2026 · 2025 provisório"` e badge `"G4 WARN"` | Holdout lacrado: **2026**; avaliação **2025 provisória** (`semana <= 44`, `G4 = 37,95% FAIL`) conforme Emenda `ADR-0011` Opção A | `docs/adr/0011-transicao-avaliacao-2025.md`; `reports/runs/f46_final/run_manifest.json:27-32` |
| `scripts/build_relatorio_tecnico.py:444-468,748,769,909` | Uso de *backticks* Markdown literais dentro de HTML e `"Seis experimentos rejeitados"` | HTML puro (`<code>...</code>`, zero Markdown cru); mais de 18 experimentos rejeitados catalogados | `docs/guides/padrao-relatorio-tecnico-pdf.md:11-12`; `docs/features/RESULTADOS-NEGATIVOS.md` |
| `scripts/build_relatorio_tecnico.py:500` | `QuantileGBDTForecaster` ajusta P10/P50/P90/P95 via `pinball loss` | GBDT ajusta `loss='squared_error'` + quantis empíricos de resíduo (e `AgACI` nos intervalos do campeão) | `src/previsao_leitos/demand/models.py:54` |
| `scripts/build_relatorio_tecnico.py:2,37,247-250` e `pyproject.toml:7` | Docstring `v1.6.0`, `pyproject.toml:7` em `1.4.0` (deriva vs. `v1.9.1` em `CHANGELOG.md`/`build_relatorio_tecnico.py:36` e futuro `v20`), `TODAY = 2026-11-28`, `fig_capacity()` com arrays *hardcoded* | Sincronizar versão (`v1.9.1` corrente / futuro `v20` de `v20_clean_baseline`) inclusive em `pyproject.toml:7` na Fatia 1C (`Doc2–Doc4`), data dinâmica da geração e números lidos do painel/manifesto | `CHANGELOG.md:68`; `scripts/build_relatorio_tecnico.py:36`; `data/processed/rs_painel_semanal_regioes_v3.parquet` |
| `docs/adr/0011-transicao-avaliacao-2025.md:13` (original) vs. `panel_builder.py:22` & `hierarchical_bayes.py:56` | ADR original dizia default `2025` não alterado; `panel_builder.py` já usava `2026`; `hierarchical_bayes.py` ainda usa `2025` | Default consolidado em `2026` por Emenda 2026-11-30 (Opção A), com `2025` truncado (`<= 44`) enquanto `G4 > 10%` | Emenda `ADR-0011` (2026-11-30); `src/previsao_leitos/geo/panel_builder.py:22` |
| `docs/adr/0005-data-layer-and-lgpd.md:14` vs. `build_rs_panel_v3.py:104` & `build_srag_region_week.py` | Redação original sugeria `n < 5` em toda camada local, mas painel usava `suppress_demand_microstrata=False` e `INFLUD19..24` seguiam em disco | Supressão `n < 5` obrigatória nas saídas publicadas e nos agregados SRAG; painéis internos agregados preservados; `INFLUD19..24` removidos após agregação | Emenda `ADR-0005` (2026-11-30, Opção B) |
| `CHANGELOG.md:5,31,60,68,73,78` | Entradas de `2026-11-30` dentro de `[1.3.0] — 2026-11-26`, seção `[Unreleased]` duplicada e menção a `242 testes` | Entradas ordenadas cronologicamente por release com `250+` testes e seção `[Unreleased]` única | `git log`; `reports/audit/pytest.log` |
| `CONSTRAINTS.md:16,22-23` | `C-03` usa `-m "not slow"`; `C-09` (`test_leakage.py`) e `C-10` (`pint`) marcados como *Planned* | `C-03` alinhado a `-m "not bigquery" --cov-fail-under=80`; `C-09` implementado em `tests/unit/test_leakage.py` | `scripts/audit_cycle.sh:29`; `ORIGINAL_REQUEST.md` |
| `AGENTS.md:25,38` e `README.md:13,18,77,197-198,210,249` | `ADRs (0001–0005/0007)`, `2025 como holdout`, `v1.4.0`, `183 testes`, `84.9%` | `ADRs (0001–0012)`, `2026 holdout` / `2025 provisório`, versão e cobertura reais pós-`v20_clean_baseline` | `docs/adr/`; `reports/audit/` |
| `docs/IDEIAS-MELHORIA.md` & `docs/POSSIBILIDADES-MELHORIA.md` | Datados de `2026-11-28`; listam SRAG e `B3/B4/B5` como "não testados" | Já testados e documentados em `F39`, `F40`, `F43`, `F45`, `F46` (`2026-11-30`) | `docs/features/39*`..`46*`; `RESULTADOS-NEGATIVOS.md` |

---

## 4. Hipóteses priorizadas (pré-registro)

Todas as hipóteses abaixo devem ser executadas **somente após** `v20_clean_baseline` verde (Onda 1) e **com pré-registro formal congelado antes da execução**, respeitando a separação Implementer/Verifier (`HARNESS.md`) e o registro obrigatório de rejeições em `docs/features/RESULTADOS-NEGATIVOS.md`.

### H1 — Métricas de fase (`xcorr_lag`) e consolidação de `v20_clean_baseline` (Onda 1)
- **Problema:** P2 (erro de fase `4,5–6,2` sem., `11,9` sem. em 2025) e R2–R3 (`backtest_summary.csv` sem `mase_pooled`, `xcorr_lag` e `event_mae`; `backtest_per_year.csv` sem `target`).
- **Mecanismo:** corrigir `_peak_timing_error` (`M9`) para ordenar por `week_col` e usar valores reais de semana; implementar correlação cruzada com lag (`xcorr_lag`) e `event_mae` no sumário oficial de *backtest*.
- **Dado necessário:** saídas de `run_rolling_backtest` no painel limpo (`2019–2024` + `2025 <= 44`).
- **Métrica-alvo:** `xcorr_lag`, `peak_abs_weeks`, `event_mae`, `mase_pooled`.
- **Critério de aceitação:** métrica determinística verificada por testes unitários e exportada em `v20_clean_baseline` sem regressão na cobertura de testes (`>= 80%`).
- **Custo:** P · **Risco:** baixo (instrumentação pura da régua).
- **Critério de parada:** se `xcorr_lag` divergir da definição de fase em testes sintéticos com onda senoidal deslocada, corrigir antes de rodar `v20_clean_baseline`.
- **Baseline:** `gbdt_agaci` + `persistencia`.

### H2 — Detector de *onset* real com rótulo SRAG (`B19`/`D11`) (Onda 2)
- **Problema:** P2 (timing de surto em `SurgeTimingModel` / `B3` com recall@3 `0,09–0,37` usando apenas picos internos do próprio censo hospitalar).
- **Mecanismo:** substituir/complementar o rótulo interno de pico por rótulo epidemiológico externo baseado em ondas SRAG (`B19`) e avaliar detecção em eventos reais (`D11`), após corrigir `M4` (`.shift(-2)` dentro de `.over()` e `NaN`/`argmax`).
- **Dado necessário:** agregado regional semanal SRAG (UTI + não-UTI extraído antes da remoção dos brutos na Fatia 1B, calendário ISO, supressão `n < 5`, zero 2026). Como `data/raw/srag/` contém atualmente `INFLUD19..24.parquet` (`2019–2024`), antes da exclusão dos brutos em 1B (`D1/D3`) é obrigatório baixar `INFLUD25` (`<= semana 44`, jamais `2026`) ou documentar explicitamente cobertura `2019–2024` + *left-join*/tratamento nulo para `2025`.
- **Métrica-alvo:** `precision@3`, `recall@3`, `event_mae` e erro de fase (`xcorr_lag` / `peak_abs_weeks`) em eventos epidêmicos.
- **Critério de aceitação:** `recall@3` e `F1` de evento superiores ao `B3` base em `v20_clean_baseline`, mantendo `precision >= 0,70` e zero vazamento futuro (`C-09`).
- **Custo:** M · **Risco:** médio (série SRAG pré-2020 tem cobertura limitada em `2019`; exige avaliação estratificada `2020–2025`).
- **Critério de parada:** se `recall@3` não superar o *baseline* ou se o ganho em `event_mae` for `< 5%`, encerrar e registrar em `RESULTADOS-NEGATIVOS.md`.
- **Baseline:** `B3` (`SurgeTimingModel`) sobre `v20_clean_baseline` + `persistencia`.

### H3 — Re-piloto SRAG não-UTI com aceleração e corte *vintage* `DT_DIGITA <= t_0` (Onda 2)
- **Problema:** P1/P7 (F43 testou apenas `UTI == 1` e sem corte *vintage* `DT_DIGITA`, misturando atraso de digitação de 10–25 dias).
- **Mecanismo:** extrair série regional semanal SRAG **não-UTI** (`UTI != 1`, internações respiratórias precoces) filtrada estritamente por `DT_DIGITA <= t_0` (disponibilidade real na origem `t_0`), derivar aceleração semanal causal (`Δ` e `Δ²` apenas com `<= t_0`) e testar como *feature* exógena no `gbdt_agaci`.
- **Dado necessário:** atualmente `data/raw/srag/INFLUD19..24.parquet` (`2019–2024`); antes da remoção dos arquivos brutos em 1B (`D1/D3`), a Fatia 1B / `H2–H3` deve baixar `INFLUD25` (`<= semana 44`, jamais `2026`) ou documentar explicitamente cobertura `2019–2024` + *left-join*/tratamento nulo para `2025`, com extração coordenada em 1B (`dt.iso_year()` + `dt.week()`; `suppress_small_cells`; zero leitura de 2026).
- **Métrica-alvo:** `ΔR²` (primária), `MASE` (secundária) e `xcorr_lag` / `peak_abs_weeks` (fase).
- **Critério de aceitação:** ganho incremental sobre `gbdt_agaci` de `ΔR²(H3) - ΔR²(gbdt_agaci) >= +0,05` em UTI/respiratório (onde `ΔR²` é o skill relativo à `persistencia`: `1 - SSE_model/SSE_pers`, distinto do limiar absoluto `ΔR² >= 0,20` frente à `persistencia`) **E** `MASE` não pior em nenhuma *fold* aplicável (`2021–2025 <= 44`, ou `2021–2024` caso `INFLUD25` não seja baixado antes da remoção dos brutos em 1B e `2025` permaneça com SRAG nulo via *left-join*), com `0` violações monotônicas e cobertura `>= 0,80`.
- **Custo:** M · **Risco:** médio (atraso de digitação real sob `DT_DIGITA <= t_0` pode esvaziar contagens recentes em regiões pequenas).
- **Critério de parada:** se após corte *vintage* `DT_DIGITA <= t_0` a correlação causal de avanço (*lead*) cair ou `ΔR²` melhorar `< 5%`, encerrar e registrar rejeição definitiva.
- **Baseline:** `gbdt_agaci` (`v20_clean_baseline`) + `persistencia`.

### H4 — `Constrained Ridge` monotônico + `AgACI` (Onda 2)
- **Problema:** P1/P3/P5 (`ridge_pooled` superou `gbdt_agaci` em 4 de 7 anos em `respiratorio` segundo F47, e regularização L2 lida estruturalmente com colinearidade G1 `VIF = 12,96` sem remover *features*).
- **Mecanismo:** modelo linear regularizado (`Constrained Ridge`) com restrições de não-negatividade/monotonicidade sobre *features* hidrológicas (`ADR-0001`), calibrado por `AgACIConformalCalibrator` online.
- **Dado necessário:** painel limpo `v20_clean_baseline` (`rs_modeling_panel_v3*.parquet` + F03 OOF limpo).
- **Métrica-alvo:** `MASE` *pooled* e mediana (primária), `ΔR²` (secundária), cobertura P10–P90 e violações monotônicas.
- **Critério de aceitação:** superar `gbdt_agaci` em `MASE` mediana e *pooled* nos alvos-alvo sem piorar nenhuma *fold* (ou critério explícito pré-registrado por alvo), `0` violações monotônicas e cobertura `>= 0,80`.
- **Custo:** P · **Risco:** baixo (usa exclusivamente dados locais já limpos).
- **Critério de parada:** se `MASE` piorar em qualquer *fold* ou cobertura cair abaixo de `0,80`, manter fora do campeão e registrar em `RESULTADOS-NEGATIVOS.md`.
- **Baseline:** `gbdt_agaci` (`v20_clean_baseline`) + `persistencia`.

### H5 — `BOCPD`/EWMA causal no `stacked_delta_agaci` (Onda 2)
- **Problema:** P3 (mudanças abruptas de regime como `2020/21` COVID e `2024` enchente; em F37b `stacked_delta_agaci` reduziu MASE para `0,9109` e alcançou `ΔR² = 0,241`, falhando o critério anterior por margem mínima com limiar estático `M7`).
- **Mecanismo:** após corrigir `M7` (`self._thr` congelado), substituir o gate estático de quantil por detector causal de ponto de mudança (*Bayesian Online Change-Point Detection* / EWMA causal de volatilidade) para ponderar o *stacking* de `delta` + P50 com intervalos `AgACI`.
- **Dado necessário:** painel limpo `v20_clean_baseline`.
- **Métrica-alvo:** `ΔR²` (primária), `MASE` por *fold* e *pooled* (secundária), cobertura P10–P90.
- **Critério de aceitação:** `ΔR² >= 0,20` (ou ganho `>= 0,03` sobre `gbdt_agaci`) **E** `MASE` não pior que `gbdt_agaci` em nenhuma *fold*, com cobertura `>= 0,80` e `0` violações monotônicas.
- **Custo:** M · **Risco:** médio (sensibilidade a hiperparâmetros de *hazard* do BOCPD).
- **Critério de parada:** se piorar qualquer *fold* ou apresentar ganho `< 5%` frente ao `gbdt_agaci` corrigido, rejeitar e documentar.
- **Baseline:** `gbdt_agaci` (`v20_clean_baseline`) + `persistencia`.

### H6 — Cotas físicas Zenodo IPH-UFRGS + previsão `GEFS` no F03 hidrológico (Onda 3 condicional)
- **Problema:** P1/P2 (o modelo hidrológico F03 atual depende apenas de chuva observada passada e API/remanso; ausência de cota fluviométrica direta nas regiões e de previsão meteorológica de 1–15 dias).
- **Mecanismo:** integrar série histórica de cotas do IPH-UFRGS (Zenodo `10.5281/zenodo.16929471`) e previsão aberta NOAA `GEFS` 1–15d como entradas **exclusivamente do modelo hidrológico F03** (respeitando `A13` de nunca alimentar chuva futura crua diretamente na demanda).
- **Dado necessário:** download aberto Zenodo IPH-UFRGS + NOAA `GEFS` *hindcast*/arquivo histórico `<= 2025` (zero 2026).
- **Métrica-alvo:** AUROC/Brier/calibração do F03 OOF (intermediária) e `ΔR²` / `xcorr_lag` / `MASE` de demanda hospitalar em eventos de enchente.
- **Critério de aceitação:** melhoria estatisticamente verificada no F03 OOF causal **E** ganho `>= 5%` em `event_mae` / `ΔR²` nas *folds* com enchente (`2023–2024`) sem regressão nas demais *folds*.
- **Custo:** G · **Risco:** alto (cobertura espacial/temporal das estações Zenodo e alinhamento de *vintage* dos *hindcasts* GEFS).
- **Critério de parada:** se a cobertura temporal dos *hindcasts* GEFS não cobrir `2019–2025` sem viés de *reanalysis* ou o ganho em `event_mae` for `< 5%`, encerrar.
- **Baseline:** F03 OOF limpo (`M1`) + `gbdt_agaci` (`v20_clean_baseline`).

### H7 — Habilitações CNES `HB` + `capacity_median` com `AgACI` (Onda 3 condicional)
- **Problema:** P4 (`G3 FAIL`: ocupação máxima `848,5%` da capacidade CNES por subcontagem de leitos SUS habilitados/COVID em 2020–2022 e *fallback* `demand_mean` mascarando déficits).
- **Mecanismo:** incorporar tabela histórica de habilitações CNES (`HB`) para corrigir o denominador de capacidade na origem e reavaliar `--capacity-fallback capacity_median` (`ADR-0010`) combinado a intervalos adaptativos `AgACI` (anteriormente testado apenas com `gbdt_conformal`, falhando cobertura por `0,0006`).
- **Dado necessário:** microdados/tabelas agregadas CNES `HB` (`<= 2025`, zero 2026) via BigQuery parametrizado (`dry_run=True`, dentro do teto `PREVISAO_MAX_BQ_MB` ou aprovação explícita).
- **Métrica-alvo:** redução de violações `G3` (`ratio <= 1,30` / taxa capacidade zero `<= 0,50%`), `MASE` e cobertura P10–P90.
- **Critério de aceitação:** redução material do `G3` sem piorar `MASE` em nenhum alvo e mantendo cobertura `>= 0,80` (com tolerância explícita pré-registrada conforme `ADR-0010:50-52`).
- **Custo:** M · **Risco:** médio (atrasos de publicação retroativa de portarias `HB` no CNES).
- **Critério de parada:** se CNES `HB` não reduzir `G3` em `2020–2022` ou se cobertura cair abaixo do piso pré-registrado, manter `ADR-0009`/`ADR-0010` e registrar resultado negativo.
- **Baseline:** `gbdt_agaci` (`v20_clean_baseline`) com `capacity_basis=sus` e `capacity_fallback=demand_mean`.

### H8 — Triângulo de atraso de diárias SIH validado em 2024 (Onda 3 condicional)
- **Problema:** P6 (`G4 FAIL` 37,95% em `2025`; `ChainLadderNowcaster` de `F46` falhou porque `sih_delay_triangle` media *internações* em vez de *diárias*).
- **Mecanismo:** construir triângulo de atraso de processamento BigQuery diretamente na unidade de **diárias / ocupação diária** (`DT_SAID` / competência de processamento SIH), validar retrospectivamente o fator de correção de cauda na `fold` `2024` simulando censura sintética nas últimas 8 semanas, e só então avaliar em `2025`.
- **Dado necessário:** consulta BigQuery parametrizada (`ScalarQueryParameter`, `dry_run=True`, `<= 2025`, jamais 2026) agregada por região/semana/competência.
- **Métrica-alvo:** `WMAPE` na cauda censurada simulada em `2024` e redução de `G4` sem inflar `MASE` em `2025`.
- **Critério de aceitação:** erro de *nowcast* da cauda em `2024` inferior a `5%` e redução consistente do viés de subestimação nas últimas 8 semanas sem degradar cobertura em `2024–2025`.
- **Custo:** G · **Risco:** alto (custo BigQuery e não-estacionariedade do atraso de faturamento SIH entre 2024 e 2025).
- **Critério de parada:** se a validação retrospectiva em `2024` não superar `ChainLadder` ou exceder teto de custo sem aprovação, não aplicar a `2025` e registrar rejeição.
- **Baseline:** `gbdt_agaci` em `2024` + `2025 (semana <= 44)` sem *nowcast* de cauda.

---

## 5. Plano 30/60/90 (Ondas 1, 2 e 3)

| Horizonte / Onda | Ação (Fatia / Marco) | Impacto | Esforço | Critério de Saída |
| :--- | :--- | :--- | :--- | :--- |
| **Imediato (M0 / R1)** | Gravar `docs/audit/runs/2026-11-30/report.md` e formalizar emendas `ADR-0011` (Opção A) e `ADR-0005` (Opção B). | Crítico | Baixo | Relatório e ADRs consistentes e aprovados. |
| **30 dias — Onda 1, Fatia 1A (M1)** | Corrigir `M2–M12` + `H1` (`attach_capacity`, monotonicidade, `surge_timing`, `SplitPolicy`/`HB`, `eval_max_week` só em 2025 + `2023` no treino, `_thr`, NOAA ONI, `_peak_timing_error` + `xcorr_lag`, `--seed` + `basin_cluster_bootstrap_ci`, catraca/scorecards/fronteira `cal->eval`/`PersistenceForecaster`/`online=True`) e criar `tests/unit/test_leakage.py` (`C-09`). | Crítico | Alto | `ruff`, `mypy`, `check_constraints.py`, `pytest >= 80% cov` e Verifier independentes verdes; commit atômico local. |
| **30 dias — Onda 1, Fatia 1B (M2)** | Corrigir `M1` (F03 OOF estritamente causal por *fold*), `D2` (painéis imutáveis `<= 2024` vs. `2025`), `D4` (ISO `dt.iso_year()` + `dt.week()`), `D5` (higiene multi-alvo e JSONs distintos), `D1/D3` (supressão `n < 5` em `srag_uti_region_week.parquet` + extração coordenada não-UTI/`DT_DIGITA` para `H2`/`H3` antes de remover `data/raw/srag/INFLUD19..24.parquet`). | Crítico | Alto | Painéis e OOF regenerados sem vazamento; `INFLUD19..24.parquet` removidos; `C-09` e Verifier verdes; commit atômico. |
| **30 dias — Onda 1, Fatia 1C (M3)** | Gerar `v20_clean_baseline` (`2019–2024` + `2025 <= 44`, `R1–R5`), refatorar `build_relatorio_tecnico.py` (`Doc1`, zero *hardcoding* ou Markdown cru), criar ADR do `gbdt_agaci`, sincronizar `Doc2–Doc4` (`CHANGELOG`, `CONSTRAINTS`, `PROGRESSO`, `AGENTS`, `README`, `IDEIAS/POSSIBILIDADES`, `docs/features/`). | Alto | Médio | `v20_clean_baseline` + PDF gerados e verificados por Verifier; commit atômico sem arquivos de IA. |
| **60 dias — Onda 2 (M4)** | Executar sequencialmente com pré-registro estrito: `H4` (`Constrained Ridge` + `AgACI`), `H5` (`BOCPD`/EWMA em `stacked_delta_agaci`), `H2` (detector *onset* SRAG `B19`/`D11`) e `H3` (SRAG não-UTI + aceleração + `DT_DIGITA <= t_0`). | Alto | Alto | Cada hipótese aceita via catraca ou registrada em `RESULTADOS-NEGATIVOS.md`, com Verifier separado. |
| **90 dias — Onda 3 condicional (M5)** | Avaliar condicionalmente `H7` (CNES `HB` + `capacity_median` com `AgACI`), `H8` (triângulo de diárias SIH validado em 2024) e `H6` (cotas Zenodo IPH-UFRGS + `GEFS` no F03). | Médio/Alto | Alto | Apenas após Onda 2 encerrada, com pré-registro e controle de teto BigQuery (`dry_run=True`). |

---

## 6. O que NÃO fazer

- **Nunca** ler, abrir ou incluir arquivos ou linhas de `2026` (nem em scripts exploratórios, nem em joins de SRAG/SIH/CNES).
- **Nunca** remover o truncamento `semana_epi <= 44` de `2025` enquanto `G4 > 10%`, nem deixar `--eval-max-week 44` truncar as *folds* históricas `2019–2024`.
- **Nunca** usar médias móveis ou estatísticas centradas na semana-alvo (`F39` B5) nem calcular normalizações/calibrações globais entre anos (`M1`, `M2`, `M7`).
- **Nunca** selecionar campeão por desempenho em um único ano (`F47`) nem alterar critérios de aceitação *post hoc* após observar o resultado (`ADR-0010`, `HARNESS.md`).
- **Nunca** repetir experimentos já refutados sem um novo mecanismo causal verificável (`docs/features/RESULTADOS-NEGATIVOS.md`): RONI/SOI/BOM (`F26–F28`), temperatura média (`F31`), dengue SINAN (`F25`), memória de choque (`F20`), *ensemble* correlacionado (`F22`), MLP quantílico sem indicador líder (`F32`), calendário/feriados (`F41` A12), chuva futura oráculo (`F41` A13), remoção de *features* colineares para mascarar G1 (`F38b`), e-SUS SG bloqueado (`F45`), `ChainLadder` em admissões para corrigir ocupação (`F46`), nem SRAG `UTI == 1` sem corte *vintage* (`F43`).
- **Nunca** usar `warnings.filterwarnings("ignore")` global, `# noqa`/`# type: ignore` sem código, ou commitar arquivos de IA (`AGENTS.md`, `GEMINI.md`, `CLAUDE.md`, `.agents/`, `.gemini/`, `graphify-out/`, `tasks/`) no `.gitignore` ou no histórico Git (usar exclusivamente `.git/info/exclude`).
- **Nunca** manter microdados brutos individuais (`INFLUD*.parquet`) em disco após extrair os agregados regionais com supressão LGPD `n < 5`, nem publicar saídas com pequenas células não suprimidas ou colunas PII.

---

## 7. Anexo de reprodutibilidade

| Item | Valor |
| :--- | :--- |
| **Commit auditado** | `5b6fa66` (`HEAD -> master`) |
| **Data da auditoria** | `2026-11-30` |
| **Manifesto de pré-voo** | `reports/audit/preflight-20261130T142044Z.json` (`schema: audit.preflight.v1`, todos os 8 *gates* `"ok"`) |
| **Métricas de pré-voo** | `reports/audit/metrics-20261130T142044Z.csv` e `reports/audit/metrics_per_year-20261130T142044Z.csv` |
| **Higiene baseline (2024)** | `reports/hygiene/rs_v3_2024.json` (`23.460` linhas, `30` regiões, `target: uti_adulto`, `G1 FAIL 12.955`, `G3 FAIL 8.4847`, `G4 WARN 11.4816%`) |
| **Higiene 2025 (F46)** | `reports/runs/f46_final/run_manifest.json` (`eval_max_week: 44`, `G4 FAIL`, `observed_pct: 37.9481`, `g4_alert: true`) |
| **`ruff` / `mypy` / `constraints`** | `uv run ruff check src tests scripts` → `0` violações; `uv run mypy src` → `0` erros em 78 arquivos; `uv run python scripts/check_constraints.py src tests` → `130` arquivos aprovados |
| **`pytest` / `pip-audit` / `uv`** | `uv run pytest -m "not bigquery" -o addopts="" -q` → `250 passed, 1 deselected, 13 warnings` (`reports/audit/pytest.log`); `pip_audit: ok`; `uv_frozen: ok` |
| **Comandos do pré-voo (`scripts/audit_cycle.sh`)** | `bash scripts/audit_cycle.sh` (executa `ruff`, `mypy`, `pytest -m "not bigquery"`, `check_constraints.py`, `pip-audit`, `uv sync --frozen --dry-run`, `run_hygiene_rs.py --max-year 2024`, `previsao-leitos backtest --target uti_adulto --folds 2024-2025 --allow-holdout --eval-max-week 44 --models gbdt_agaci,persistencia --no-report --run-id audit_smoke`) |
| **Limitações da auditoria** | (1) Zero arquivos de `2026` foram lidos por regra inegociável de selo do *holdout*; (2) a inspeção de `data/` restringiu-se a listagens e metadados/contagens não-2026; (3) módulos exclusivos das Ondas 2–3 (`bsts_counterfactual.py`, `enso_what_if.py`, `nowcasting.py`, `pareto.py`, `shap_audit.py`) não passaram por refatoração na etapa M0, sendo inventariados apenas os pontos que tocam contratos de governança (`hierarchical_bayes.py:56`). |
