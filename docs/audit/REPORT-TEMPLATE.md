# Relatório de Auditoria — <data>

**Auditor:** <modelo/agente> · **Modo:** leitura · **Commit:** <sha>
**Escopo:** metodologia, dados, resultados, documentação, abordagens.

> **Not for patient care or live clinical use.**

## 1. Sumário executivo

- <5 bullets com os achados mais importantes e a recomendação central.>

## 2. Achados

### 2.1 Metodologia

| # | Severidade | Achado | Evidência | Correção proposta |
| :--- | :--- | :--- | :--- | :--- |
| M1 | Crítico/Alto/Médio/Baixo | ... | `arquivo:linha` ou comando | ... |

### 2.2 Dados

| # | Severidade | Achado | Evidência | Correção proposta |
| :--- | :--- | :--- | :--- | :--- |
| D1 | ... | ... | ... | ... |

### 2.3 Resultados

| # | Severidade | Achado | Evidência | Correção proposta |
| :--- | :--- | :--- | :--- | :--- |
| R1 | ... | ... | ... | ... |

### 2.4 Documentação

| # | Severidade | Achado | Evidência | Correção proposta |
| :--- | :--- | :--- | :--- | :--- |
| Doc1 | ... | ... | ... | ... |

## 3. Divergências documentais

| Onde | Diz | Valor correto | Fonte |
| :--- | :--- | :--- | :--- |
| ... | ... | ... | ... |

## 4. Hipóteses priorizadas (pré-registro)

### H1 — <nome>
- **Problema:** P1/P2/P3...
- **Mecanismo:** ...
- **Dado necessário:** ...
- **Métrica-alvo:** ΔR² / MASE / fase
- **Critério de aceitação:** ...
- **Custo:** P/M/G · **Risco:** ...
- **Critério de parada:** ...
- **Baseline:** campeão + persistência.

### H2 — ...
(5 a 10 hipóteses)

## 5. Plano 30/60/90

| Horizonte | Ação | Impacto | Esforço |
| :--- | :--- | :--- | :--- |
| 30 dias | ... | ... | ... |
| 60 dias | ... | ... | ... |
| 90 dias | ... | ... | ... |

## 6. O que NÃO fazer

- <lista baseada nas rejeições; evitar repetir sem novo argumento.>

## 7. Anexo de reprodutibilidade

| Item | Valor |
| :--- | :--- |
| Commit | ... |
| `bash scripts/audit_cycle.sh` | ok/falha (ver `reports/audit/preflight-*.json`) |
| ruff / mypy / pytest / constraints / pip-audit | ... |
| Comandos rodados | ... |
| Limitações da auditoria | ... |
