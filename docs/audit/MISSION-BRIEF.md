# Missão de Auditoria — Previsão de Leitos (RS)

**Versão do pacote:** 2026-11-30 · **Alvo:** Antigravity CLI + modelo Neon
(`gemini-4-neon-high`) · **Modo inicial:** leitura (plan) · **Fronteira:**
*Not for patient care or live clinical use.*

---

## 1. Objetivo

Auditar **metodologia, documentação, resultados e abordagens** do projeto e propor
melhorias priorizadas para os principais problemas, com evidência reproduzível.

A auditoria deve responder, para cada afirmação:

1. **É verdadeira?** (recalcular a partir dos artefatos, não confiar no texto).
2. **É bem medida?** (a métrica responde à pergunta? há vazamento?).
3. **É bem documentada?** (números batem entre docs, relatório e CSVs?).
4. **O que fazer para melhorar?** (hipótese + critério pré-registrado + custo + risco).

## 2. Estado atual (fonte de verdade — `v20_clean_baseline`)

| Item | Valor |
| :--- | :--- |
| Campeão | `gbdt_agaci` ([ADR-0012](../adr/0012-promocao-gbdt-agaci.md); P50 = `gbdt_conformal`; AgACI nos intervalos) |
| Holdout | **2026 lacrado**; 2025 é avaliação **provisória** (`semana <= 44`, G4 = 37,95%) conforme `ADR-0011` Opção A |
| Painéis | Imutável `<= 2024` (`23.460` linhas) + `2025` (`25.020` linhas, 30 regiões) |
| Testes | **288 passando** (1 desmarcado BigQuery) · **cobertura 86,04%** · ruff/mypy (`79` arq.)/constraints (`133` arq.) verdes |
| MASE 2019–24 (6f mediano) | UTI adulto `0,9486` · UTI total `0,9415` · clínico `0,9273` · respiratório `0,8662` |
| MASE 2019–25 ≤44 (7f mediano) | UTI adulto `0,9636` · UTI total `0,9757` · clínico `0,9782` · respiratório `0,8649` |
| MASE pooled 7f | UTI adulto `0,9715` · UTI total `0,9815` · clínico `0,9538` · respiratório `0,8714` |
| Cobertura 7f (nominal 80%) | UTI adulto `80,9%` · UTI total `80,8%` · clínico `80,3%` · respiratório `80,5%` |
| ΔR² 7f / 6f | UTI adulto `0,075` / `0,077` · clínico `0,132` / `0,225` · respiratório `0,195` / `0,190` |
| 2025 truncado (≤44) | UTI `0,9636` / ΔR² `0,075` · clínico `0,9837` / `−0,022` · resp. `0,8498` / `0,235` |
| Fase 7f (`peak_abs_median` / `xcorr_lag`) | UTI `5,9` sem. / `2,0` · clínico `5,2` sem. / `2,0` · resp. `6,4` sem. / `2,0` |

**Achado central:** a UTI é um **nowcast** (`ΔR² = 0,075` em 7 folds; `0,077` em 6 folds).
O gargalo é **informacional**, não de arquitetura.

## 3. Problemas principais (priorizados por evidência)

| # | Problema | Evidência | Status |
| :--- | :--- | :--- | :--- |
| **P1** | UTI é nowcast (`ΔR² = 0,075` 7f / `0,077` 6f) | F35, F46, F50, relatório v2.0.0 | Aberto |
| **P2** | Erro de fase `5,2–6,4` sem. (`xcorr_lag = 2,0`) | F35, F48, Fig. 8 (v2.0.0) | Aberto |
| **P3** | 2020/21 pior que persistência | per-year (F47) | Regime |
| **P4** | G3: CNES subcontado (848%) | F33 | Dívida de dado |
| **P5** | G1: VIF `13,00` (2025) / `12,96` (2024) (estrutural) | F33/F38b/F49 | Aceito como estrutural |
| **P6** | 2025 censurado (G4 37,9%) | F46 | Provisório |
| **P7** | Fontes externas bloqueadas ou em re-piloto (`H2/H3` SRAG não-UTI, e-SUS 403, SINAN A16) | F43/F45/A16 + F49 | Onda 2 (`H2/H3`) |
| **P8** | V2 nacional sem orçamento | ADR-0005 / ADR-0008 | Bloqueado |
| **P9** | Consistência documental (`Doc1–Doc4`) | Onda 1 Fatia 1C (`v2.0.0`) | Mitigado |
| **P10** | MASE esconde a âncora | F35/F47 | Mitigado (ΔR²/sinal) |

## 4. Experimentos já rejeitados (não repetir sem novo argumento)

ENSO (RONI/BOM/SOI), temperatura, modelagem do delta, neural quantílico, capacidade
`existente`, fallback `capacity_median`, delta-first exógeno, stacking condicional,
calendário, previsão de chuva (A13), SRAG como feature (F43), e-SUS SG (A17, bloqueado),
SINAN (A16, bloqueado), nowcast da cauda 2025. Ver
`docs/features/RESULTADOS-NEGATIVOS.md`.

## 5. Regras não negociáveis

1. **Holdout 2026 lacrado.** Nenhuma leitura de 2026.
2. **2025 é provisório** (G4 37,9%); avaliação truncada em `semana ≤ 44`.
3. **LGPD:** zero PII; agregação na fronteira; supressão `n < 5`.
4. **Pré-registro:** critério definido antes de rodar; rejeição documentada.
5. **Catraca:** promoção só com MASE melhor + cobertura ≥ 0,80 + 0 monotônicas +
   sem regressão secundária; **gate ΔR²** (0,20) para “previsão”.
6. **Não escolher modelo por ano** (F47) — por ano é diagnóstico.
7. **Não inventar números:** cite `arquivo:linha` ou rode o comando.
8. **Primeira passada é somente leitura** (`--mode plan`); mudanças exigem plano aprovado.

## 6. Documentos que o auditor deve ler (ordem)

1. `AGENTS.md`, `CONSTRAINTS.md`, `GLOSSARY-MAP.md`, `spec/capability-map.md`.
2. `docs/adr/0001`–`0012`.
3. `docs/features/RESULTADOS-NEGATIVOS.md`.
4. `docs/features/29`–`50` (diagnóstico, pandemia, âncora, SRAG, transição e saneamento Onda 1).
5. `docs/RELEASES/v2.0.0-relatorio-tecnico/` (PDF + README).
6. `docs/IDEIAS-MELHORIA.md`, `docs/POSSIBILIDADES-MELHORIA.md`.
7. `data/processed/*.manifest.json` e `reports/runs/v20_clean_baseline/run_manifest.json`.

## 7. Artefatos de evidência

- `reports/runs/v20_clean_baseline/` (7 folds `2019–2025 <= 44`: `backtest_summary.csv`, `backtest_folds.csv`, `backtest_per_year.csv`, `predictions.parquet`, `run_manifest.json`).
- `reports/hygiene/rs_v3_2024.json` e `reports/hygiene/rs_v3_2025.json` (`by_target` 4 alvos).
- `data/processed/rs_modeling_panel_v3.parquet` (`<= 2024`, imutável) e `data/processed/rs_modeling_panel_v3_2025.parquet` (`<= 2025`).
- `data/processed/rs_f03_hydro_oof_v3.parquet` (`<= 2024`), `data/processed/rs_f03_hydro_oof_v3_2025.parquet` (`<= 2025`) e `data/processed/srag_non_uti_region_week_vintage.parquet`.

## 8. Critério de sucesso da auditoria

A auditoria é bem-sucedida se entregar:

1. **Achados verificáveis** (com arquivo:linha ou comando reproduzível).
2. **Pelo menos 5 hipóteses** de melhoria para P1–P3, com critério pré-registrado,
   custo, risco e critério de parada.
3. **Lista de inconsistências documentais** (se houver), com correção proposta.
4. **Plano 30/60/90** priorizado por impacto × esforço.
5. **Nenhuma mudança de código** na primeira passada.
