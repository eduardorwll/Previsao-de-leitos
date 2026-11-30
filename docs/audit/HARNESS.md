# Harness de Auditoria — papéis, subagentes e ciclo

**Objetivo:** rodar uma auditoria independente e reproduzível da metodologia,
documentação, resultados e abordagens, com autoverificação, subagentes e um ciclo
fechado de **teste → auditoria → comparação → adaptação**.

---

## 1. Papéis (subagentes)

| Papel | Tipo | Missão | Skills sugeridas |
| :--- | :--- | :--- | :--- |
| **Orchestrator** | coordena | Divide, deduplica, prioriza e decide | `doubt-driven-development`, `planning-and-task-breakdown` |
| **Auditor-Metodologia** | read-only | Splits, leakage, pré-registro, catraca, métricas | `scientific-critical-thinking`, `experimental-design`, `statistical-analysis` |
| **Auditor-Dados** | read-only | Painel, CNES/SIH, G1–G8, LGPD, manifestos | `exploratory-data-analysis`, `database-lookup`, `uncertainty-and-units` |
| **Auditor-Resultados** | read-only | Recalcular MASE/ΔR²/fase; conferir o PDF | `statistical-analysis`, `verify-and-stop` |
| **Auditor-Documentação** | read-only | Consistência entre docs/CSV/PDF | `scientific-writing`, `documentation-and-adrs` |
| **Red Team** | read-only | Atacar conclusões, buscar vazamento/artefato | `grilling`, `peer-review`, `doubt-driven-development` |
| **Implementer** | escreve (após aprovação) | Implementa hipótese aprovada | `test-driven-development`, `incremental-implementation`, `surgical-patch` |
| **Verifier** | read-only | Gates independentes, diff review | `verify-and-stop`, `code-review-and-quality`, `security-and-hardening` |

Regra: **quem implementa não verifica**. O Verifier é sempre um subagente separado.

## 2. Ciclo (8 etapas)

```
0. PREFLIGHT  → gates + higiene + snapshot            (scripts/audit_cycle.sh)
1. AUDIT      → 4–5 subagentes read-only em paralelo
2. SYNTHESIZE → dedup, severidade × evidência, ranking
3. HYPOTHESIZE→ 5–10 ideias com pré-registro
4. EXPERIMENT → flag opt-in + régua (somente após aprovação)
5. COMPARE    → MASE, cobertura, ΔR², sinal, fase; por ano (diagnóstico)
6. DECIDE     → aceitar/rejeitar pelo critério pré-registrado
7. VERIFY     → gates + docs; commit atômico; registrar rejeição
8. RECORD     → docs/audit/runs/<data>/ + CHANGELOG/PROGRESSO
```

**Condição de parada:** o ciclo termina quando (a) as hipóteses aprovadas forem
testadas, ou (b) o orçamento/escopo acabar. Rejeições **não** são falhas — são resultado.

## 3. Comandos por etapa

### Etapa 0 — Preflight
```bash
bash scripts/audit_cycle.sh
# grava reports/audit/preflight-<ts>.json e reports/audit/metrics-<ts>.csv
```

### Etapa 1 — Auditoria (subagentes)
Use a ferramenta nativa `subagent` (OpenCode) ou `agy --print` por papel. Exemplo de
briefing por papel: `docs/audit/PROMPT.md` + foco (`metodologia|dados|resultados|docs|red-team`).

### Etapa 4 — Experimento (após aprovação)
```bash
# régua padrão (2019–2025; 2025 provisório)
uv run --no-sync previsao-leitos backtest --target uti_adulto,clinico,respiratorio \
  --folds 2019-2025 --allow-holdout --eval-max-week 44 \
  --models gbdt_agaci,<challenger> --no-report --run-id audit_<hipotese>
```

### Etapa 5 — Comparação
```bash
uv run --no-sync python - <<'PY'
import polars as pl
s = pl.read_csv("reports/runs/audit_<hipotese>/backtest_summary.csv")
print(s.select(["candidate","target","mase_median","coverage_median","delta_r2_median","sign_hit_median","peak_abs_median"]))
print(pl.read_csv("reports/runs/audit_<hipotese>/backtest_per_year.csv"))
PY
```

### Etapa 7 — Verificação
```bash
uv run --no-sync ruff check src tests scripts
uv run --no-sync mypy src
uv run --no-sync pytest -m "not bigquery" -o addopts="" -q
uv run --no-sync python scripts/check_constraints.py
uv run --no-sync pip-audit
uv sync --frozen --dry-run
```

## 4. Pré-registro (modelo)

Antes de rodar, escreva no brief do experimento:

```markdown
## Hipótese H<n>
- Mecanismo: ...
- Dado necessário: ...
- Métrica-alvo: ΔR² (primária) / MASE (secundária) / fase
- Critério de aceitação: ΔR² ≥ 0,20 E MASE não pior em nenhuma fold
- Custo: P/M/G · Risco: ...
- Critério de parada: se ganho < 5% ou fase > 3 sem., encerrar
- Baseline: campeão `gbdt_agaci` + persistência
```

## 5. Regras de ouro (anti-armadilha)

1. **Nunca** ler 2026; 2025 só truncado (≤44) enquanto G4 = FAIL.
2. **Nunca** usar médias móveis na semana-alvo (vaza o alvo) — F39.
3. **Nunca** escolher modelo por ano — F47.
4. **Nunca** mudar o critério depois de ver o resultado.
5. **Sempre** reportar pooled **e** mediana; **e** pior fold.
6. **Sempre** declarar o que foi rejeitado e por quê.
7. **Sempre** verificar o diff com um Verifier separado.

## 6. Artefatos

| Caminho | Conteúdo |
| :--- | :--- |
| `reports/audit/preflight-<ts>.json` | status dos gates, versões, SHAs |
| `reports/audit/metrics-<ts>.csv` | snapshot de métricas |
| `docs/audit/runs/<data>/report.md` | relatório final da rodada |
| `docs/features/RESULTADOS-NEGATIVOS.md` | rejeições |
| `docs/PROGRESSO.md`, `CHANGELOG.md` | estado e mudanças |

## 7. Como disparar o Neon

```bash
# passada read-only (recomendada)
agy --model gemini-4-neon-high --effort high --mode plan --sandbox \
  --add-dir . --print "$(cat docs/audit/PROMPT.md)"

# orquestração com subagentes (se disponível no agy)
agy --model gemini-pro-orchestrator-neon --effort high --mode plan --sandbox \
  --add-dir . --print "$(cat docs/audit/PROMPT.md)"
```

> O `--mode plan` mantém a sessão somente leitura; mudanças exigem uma segunda passada
> com plano aprovado e um Implementer separado.
