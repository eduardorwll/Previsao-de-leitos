# ADR-0011: Transição da avaliação para 2025 (próximo holdout: 2026)

- **Status:** ACCEPTED (decisão do usuário) · **Data:** 2026-11-30 · **Emenda:** 2026-11-30 (Opção A)
- **Contexto:** fim do ciclo V1; dados de 2025 disponíveis; necessidade de avaliar o modelo
  no regime atual, sem ficar preso ao corte pré-2020.

## Decisão

1. **2025 passa a ser ano de avaliação** (treino ≤ 2023, calibração 2024, avaliação 2025).
2. **2026 passa a ser o próximo holdout** (não usado até a auditoria final).
3. O painel de modelagem passa a incluir 2025 (`rs_modeling_panel_v3_2025.parquet`);
   o painel até 2024 permanece como histórico.
4. O default global (`SplitPolicy.holdout_year = 2025`) **não é alterado nesta etapa** *(substituído pela Emenda 2026-11-30 — Opção A abaixo)*,
   para não quebrar a suíte nem a governança existente. A avaliação de 2025 usa um modo
   explícito (`holdout_year=2026` / `allow_holdout`).

## Pré-requisitos para a avaliação fiel

- **Regenerar o OOF hidrológico (F03) para 2025.** O arquivo atual para em 2024; sem ele,
  as features `prob_enchente_f03_oof` e `severidade_hidro_f03_oof` ficam nulas em 2025.
  Isso exige mudar o split do F03 para treino ≤2023 / calibração 2024.
- **Verificar censura à direita em 2025** (competências SIH): o ano pode não estar
  totalmente fechado; o gate G4 deve ser reavaliado.
- Atualizar os testes que assumem holdout 2025 quando o default for promovido.

## Critério de "2025 provisório"

- **Resultado publicado:** avaliação 2025 **truncada em `semana ≤ 44`** (`--eval-max-week 44`),
  com `g4_right_censoring` e `g4_alert` no `run_manifest.json`.
- **Promoção do default** (2025 avaliação / 2026 holdout) *(substituído pela Emenda 2026-11-30 — Opção A abaixo)*: condicionada a **G4 ≤ 10%**
  (SIH fechado) e avaliação sem truncamento.
- **Nowcast da cauda:** testado com Chain-Ladder; **não aprovado** — o triângulo mede
  internações, não diárias, e não corrige a censura de occupancy.

## Consequências

- 2025 deixa de ser um holdout limpo; **2026 é o novo holdout**.
- A avaliação-ponte de 2025 (sem F03) está documentada em F46 e **não deve ser usada
  para promover modelos** — serve para diagnóstico.
- A promoção do default (2025 como avaliação, 2026 como holdout) ocorre após a
  regeneração do OOF e a atualização dos testes.

## Alternativas descartadas

- Manter 2025 lacrado: impede avaliar o regime atual e ignora a autorização do usuário.
- Trocar o default imediatamente: quebraria testes e mascararia a ausência do OOF.

## Emenda 2026-11-30 — Opção A (Deliberação Pós-Auditoria R1)

- **Contexto da emenda:** A auditoria de `5b6fa66` constatou que o commit `60a8697` (`v1.9.0`) já promoveu `SplitPolicy.holdout_year = 2026` em `src/previsao_leitos/geo/panel_builder.py:22`, `src/previsao_leitos/cli/main.py:104`, `scripts/build_rs_modeling_panel.py:24` e `src/previsao_leitos/audit/backtest.py`, enquanto `src/previsao_leitos/demand/hierarchical_bayes.py:56` permanecia com `holdout_year = 2025`, `rs_modeling_panel_v3.parquet` foi sobrescrito com `2010–2025`, o truncamento `--eval-max-week 44` truncava todos os anos do *backtest* em vez de apenas `2025`, e `2025` segue com `G4 = 37,95%` (`FAIL` > 10% em `reports/runs/f46_final/run_manifest.json`).
- **Decisão formal (Opção A — aprovada pelo usuário em 2026-11-30):**
  1. **Default global consolidado em `2026`:** manter `SplitPolicy.holdout_year = 2026` como padrão do repositório em `panel_builder.py`, `cli/main.py` e `build_rs_modeling_panel.py`, e alinhar `src/previsao_leitos/demand/hierarchical_bayes.py` para `holdout_year: int = 2026`.
  2. **Trava programática obrigatória para `2025` provisório:** enquanto o gate de censura à direita `G4 > 10%` em `2025`, toda execução de avaliação/backtest que inclua `2025` **deve** truncar **exclusivamente** o ano `2025` em `semana_epi <= 44` (sem truncar `2019–2024` nas demais folds do *rolling backtest*), registrando `g4_right_censoring` e `g4_alert` no `run_manifest.json`.
  3. **Imutabilidade e separação dos painéis:** restaurar e preservar de forma imutável `data/processed/rs_modeling_panel_v3.parquet` restrito a `ano_epi <= 2024` como painel histórico, mantendo os dados de `2025` exclusivamente em `data/processed/rs_modeling_panel_v3_2025.parquet` (`ano_epi <= 2025`).
  4. **Selo estrito de `2026` e testes de contrato:** nenhum código, script, teste ou pipeline de auditoria pode ler arquivos de `2026`. Os testes unitários de guarda de *holdout* (`tests/unit/test_demand_registry_and_benchmark.py` e `tests/unit/test_leakage.py` / `C-09`) devem testar explicitamente o bloqueio de `eval_year >= 2026` (`match="holdout"`) com painéis não vazios, além de validar que `make_modeling_splits(..., eval_year=2025)` não salta o ano `2023`.
  5. **Fronteira científica:** a promoção de modelos continua condicionada à regeneração causal do OOF hidrológico F03 até 2025 (`M1`) e à régua limpa `v20_clean_baseline`; `2025` permanece rotulado como **avaliação provisória** em relatórios e PDFs até que o SIH feche com `G4 <= 10%`.
