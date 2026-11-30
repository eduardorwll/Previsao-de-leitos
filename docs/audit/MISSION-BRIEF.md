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

## 2. Estado atual (fonte de verdade)

| Item | Valor |
| :--- | :--- |
| Campeão | `gbdt_agaci` (P50 = `gbdt_conformal`; AgACI nos intervalos) |
| Holdout | **2026 lacrado**; 2025 é avaliação **provisória** (G4 = 37,9%) |
| Janela | 2010–2025 (painel v3, 25.020 linhas, 30 regiões) |
| Testes | 250 passando · cobertura 85% · ruff/mypy/constraints verdes |
| MASE 2019–24 | UTI 0,9434 · clínico 0,9243 · respiratório 0,8662 |
| Cobertura | 81,4% / 82,8% / 80,9% (nominal 80%) |
| ΔR² | UTI 0,078 · clínico 0,225 · respiratório 0,189 |
| 2025 truncado (≤44) | UTI MASE 0,965 / ΔR² 0,078 · clínico 0,983 / −0,012 · resp. 0,849 / 0,233 |
| Fase | 4,5–6,2 sem. (2025: ~12 sem. em fold única) |

**Achado central:** a UTI é um **nowcast** — a previsão é mais parecida com a ocupação
de duas semanas antes (`corr = 0,9993`) do que com o observado (`corr = 0,9955`);
ΔR² ≈ 0,078. O gargalo é **informacional**, não de arquitetura.

## 3. Problemas principais (priorizados por evidência)

| # | Problema | Evidência | Status |
| :--- | :--- | :--- | :--- |
| **P1** | UTI é nowcast (ΔR² ≈ 0,078) | F35, F46, relatório v1.9.x | Aberto |
| **P2** | Erro de fase 4,5–6,2 sem. | F35, Fig. 7 | Aberto |
| **P3** | 2020/21 pior que persistência | per-year (F47) | Regime |
| **P4** | G3: CNES subcontado (848%) | F33 | Dívida de dado |
| **P5** | G1: VIF 12,99 (estrutural) | F33/F38b | Aceito como estrutural |
| **P6** | 2025 censurado (G4 37,9%) | F46 | Provisório |
| **P7** | Fontes bloqueadas (SRAG como feature, e-SUS, SINAN, wastewater) | F43/F45/A16 | Fechado/adiado |
| **P8** | V2 nacional sem orçamento | ADR-0008 | Bloqueado |
| **P9** | Consistência documental (números entre docs) | auditoria | A verificar |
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
2. `docs/adr/0001`–`0011`.
3. `docs/features/RESULTADOS-NEGATIVOS.md`.
4. `docs/features/29`–`47` (diagnóstico, pandemia, âncora, SRAG, transição).
5. `docs/RELEASES/v1.9.1-relatorio-tecnico/` (PDF + README).
6. `docs/IDEIAS-MELHORIA.md`, `docs/POSSIBILIDADES-MELHORIA.md`.
7. `data/processed/*.manifest.json` e `reports/runs/*/run_manifest.json`.

## 7. Artefatos de evidência

- `reports/runs/v17_champion/` (2019–2024), `reports/runs/f46_final/` (2025 truncado),
  `reports/runs/peryear_*` (por ano), `reports/hygiene/rs_v3_2024.json`.
- `data/processed/rs_modeling_panel_v3.parquet` (2010–2025).
- `data/processed/rs_f03_hydro_oof_v3_2025.parquet`.

## 8. Critério de sucesso da auditoria

A auditoria é bem-sucedida se entregar:

1. **Achados verificáveis** (com arquivo:linha ou comando reproduzível).
2. **Pelo menos 5 hipóteses** de melhoria para P1–P3, com critério pré-registrado,
   custo, risco e critério de parada.
3. **Lista de inconsistências documentais** (se houver), com correção proposta.
4. **Plano 30/60/90** priorizado por impacto × esforço.
5. **Nenhuma mudança de código** na primeira passada.
