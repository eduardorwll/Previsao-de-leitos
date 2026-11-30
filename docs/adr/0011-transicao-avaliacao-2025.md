# ADR-0011: Transição da avaliação para 2025 (próximo holdout: 2026)

- **Status:** ACCEPTED (decisão do usuário) · **Data:** 2026-11-30
- **Contexto:** fim do ciclo V1; dados de 2025 disponíveis; necessidade de avaliar o modelo
  no regime atual, sem ficar preso ao corte pré-2020.

## Decisão

1. **2025 passa a ser ano de avaliação** (treino ≤ 2023, calibração 2024, avaliação 2025).
2. **2026 passa a ser o próximo holdout** (não usado até a auditoria final).
3. O painel de modelagem passa a incluir 2025 (`rs_modeling_panel_v3_2025.parquet`);
   o painel até 2024 permanece como histórico.
4. O default global (`SplitPolicy.holdout_year = 2025`) **não é alterado nesta etapa**,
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
- **Promoção do default** (2025 avaliação / 2026 holdout): condicionada a **G4 ≤ 10%**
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
