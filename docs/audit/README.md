# Auditoria — como rodar

Este pacote prepara uma auditoria independente (Antigravity + Neon) da **metodologia,
documentação, resultados e abordagens** do projeto.

## Arquivos

| Arquivo | Para quê |
| :--- | :--- |
| [`MISSION-BRIEF.md`](MISSION-BRIEF.md) | Estado atual, problemas P1–P10, regras e artefatos |
| [`PROMPT.md`](PROMPT.md) | Prompt pronto para o Neon (copiar/colar no `agy`) |
| [`HARNESS.md`](HARNESS.md) | Papéis/subagentes, ciclo de 8 etapas, comandos e skills |
| [`REPORT-TEMPLATE.md`](REPORT-TEMPLATE.md) | Formato do relatório de auditoria |
| `scripts/audit_cycle.sh` | Pré-voo: gates + higiene + snapshot de métricas |

## Início rápido

```bash
# 1. pré-voo (grava reports/audit/)
bash scripts/audit_cycle.sh

# 2. auditoria read-only com o Neon
agy --model gemini-4-neon-high --effort high --mode plan --sandbox \
  --add-dir . --print "$(cat docs/audit/PROMPT.md)"

# 3. (opcional) orquestração com subagentes
agy --model gemini-pro-orchestrator-neon --effort high --mode plan --sandbox \
  --add-dir . --print "$(cat docs/audit/PROMPT.md)"
```

## Regras

- A primeira passada é **somente leitura** (`--mode plan`).
- Holdout **2026** lacrado; **2025** provisório (G4 = 37,9%).
- Nenhuma mudança de código sem plano aprovado e Implementer separado.
- Quem implementa **não** verifica: o Verifier é outro subagente.

## Saída esperada

1. Achados verificáveis (arquivo:linha ou comando).
2. 5–10 hipóteses com pré-registro (critério, custo, risco, parada).
3. Divergências documentais, se houver.
4. Plano 30/60/90.

Relatório final em `docs/audit/runs/<data>/report.md`.
