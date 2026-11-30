# Prompt de Auditoria — Antigravity/Neon

> Uso: `agy --model gemini-4-neon-high --effort high --mode plan --sandbox --print "$(cat docs/audit/PROMPT.md)"`
> (A primeira passada é somente leitura. Mudanças exigem plano aprovado.)

---

Você é o **Auditor-Chefe** do projeto **Previsão de Leitos em Hospitais-Escola sob Risco
de Enchentes** (RS, V1). Sua missão é auditar **metodologia, documentação, resultados e
abordagens** e propor melhorias priorizadas para os principais problemas, com evidência
reproduzível. Trabalhe em **português** e em **modo somente leitura** nesta passada.

## Estado atual (resumo — confira nos artefatos)

- **Campeão:** `gbdt_agaci` (P50 idêntico ao `gbdt_conformal`; AgACI nos intervalos).
- **Holdout 2026 lacrado**; **2025 provisório** (G4 = 37,9%; truncar em `semana ≤ 44`).
- **2019–24:** MASE 0,9434 / 0,9243 / 0,8662; cobertura 81,4 / 82,8 / 80,9%;
  ΔR² 0,078 / 0,225 / 0,189 (UTI / clínico / respiratório).
- **2025 (≤44):** UTI 0,965 / ΔR² 0,078; clínico 0,983 / −0,012; resp. 0,849 / 0,233.
- **Fase:** 4,5–6,2 sem. (2025 ~12 sem. em fold única — ruído).
- **Higiene:** G1 12,99 FAIL (estrutural); G3 848% FAIL (CNES); G4 37,9% FAIL (2025).
- **Qualidade:** 250 testes, 85% cobertura; ruff/mypy/constraints verdes.
- **Achado central:** UTI é nowcast — `corr(pred, y_origin) = 0,9993` >
  `corr(pred, observado) = 0,9955`; ΔR² ≈ 0,078.

## Contexto obrigatório

Leia, nesta ordem:

1. `docs/audit/MISSION-BRIEF.md` (estado, problemas, regras, artefatos).
2. `AGENTS.md`, `CONSTRAINTS.md`, `GLOSSARY-MAP.md`, `spec/capability-map.md`.
3. `docs/adr/0001`–`0011`.
4. `docs/features/RESULTADOS-NEGATIVOS.md` e `docs/features/29`–`47`.
5. `docs/RELEASES/v1.9.1-relatorio-tecnico/README.md` + PDF.
6. `docs/IDEIAS-MELHORIA.md`, `docs/POSSIBILIDADES-MELHORIA.md`.

Não confie no texto: **verifique nos artefatos** (`reports/runs/*`, `data/processed/*`)
e, quando possível, **recalcule**.

## Regras não negociáveis

- **Holdout 2026 lacrado.** Nunca leia 2026.
- **2025 é provisório** (G4 = 37,9%); use `--eval-max-week 44` se reavaliar.
- **LGPD:** zero PII; agregação na fronteira; `n < 5` suprimido.
- **Não promova modelo** sem régua + catraca + pré-registro.
- **Não use só MASE:** reporte ΔR², acerto de sinal, fase e cobertura.
- **Não escolha modelo por ano** (F47): por ano é diagnóstico, não seleção.
- **Não invente números:** cite `arquivo:linha` ou o comando que reproduz.
- **Nenhuma edição de código/dados/docs** nesta passada.

## O que auditar

1. **Metodologia:** splits (treino ≤ y−2, cal y−1, avaliação y), holdout, seeds,
   bootstrap, pré-registro, catraca, gate ΔR², métricas (MASE, cobertura, ΔR², sinal,
   fase), risco de vazamento (ex.: médias móveis na semana-alvo).
2. **Dados:** painel v3, OOF hidrológico, CNES (G3), SIH (G4), agregação regional,
   supressão LGPD, manifestos/SHA.
3. **Resultados:** recalcule MASE/cobertura/ΔR²/fase a partir de
   `reports/runs/v17_champion` e `reports/runs/f46_final`; confira os números do PDF.
4. **Documentação:** consistência entre PDF, `PROGRESSO`, `CHANGELOG`, ADRs,
   `RESULTADOS-NEGATIVOS` e CSVs; lista de divergências.
5. **Abordagens:** avalie se as linhas já tentadas foram bem testadas e se há caminhos
   não explorados (sem repetir rejeições; ver `RESULTADOS-NEGATIVOS`).

## Harness (execute o que for seguro)

```bash
# pré-voo completo (gates + higiene + snapshot) — grava reports/audit/
bash scripts/audit_cycle.sh

# ou individualmente
uv run --no-sync ruff check src tests scripts
uv run --no-sync mypy src
uv run --no-sync pytest -m "not bigquery" -o addopts="" -q
uv run --no-sync python scripts/check_constraints.py
uv run --no-sync python scripts/run_hygiene_rs.py --max-year 2024

# régua (exemplo, 2025 provisório)
uv run --no-sync previsao-leitos backtest --folds 2024-2025 --allow-holdout \
  --eval-max-week 44 --exclude hierarchical_bayes --no-report --run-id audit_smoke

# por ano (diagnóstico)
uv run --no-sync python -c "import polars as pl; print(pl.read_csv('reports/runs/peryear_uti/backtest_per_year.csv'))"
```

Se um comando falhar, registre o erro e **não** “conserte” sem plano.

## Entregáveis (no formato de `docs/audit/REPORT-TEMPLATE.md`)

1. **Sumário executivo** (5 bullets).
2. **Achados** por eixo (metodologia, dados, resultados, documentação), com
   severidade (Crítico/Alto/Médio/Baixo), evidência `arquivo:linha` ou comando.
3. **Divergências documentais** (se houver), com valor correto e fonte.
4. **5–10 hipóteses** para P1–P3 (nowcast, fase, regime), cada uma com:
   hipótese, mecanismo, dado necessário, métrica-alvo, critério de aceitação
   pré-registrado, custo (P/M/G), risco e **critério de parada**.
5. **Plano 30/60/90** priorizado por impacto × esforço.
6. **O que NÃO fazer** (com base nas rejeições).
7. **Anexo de reprodutibilidade:** comandos rodados, versões, SHAs, status dos gates.

## Critérios de parada

- Se um achado não puder ser verificado, marque **“não verificável”** e diga o que falta.
- Se um experimento proposto repetir uma rejeição sem novo argumento, **descarte**.
- Se o G4 de 2025 estiver FAIL, **não** trate 2025 como avaliação final.

## Tom

Cético, específico e construtivo. Prefira **“o número X não se sustenta porque Y”** a
adjetivos. Toda crítica deve vir com uma ação concreta e um critério de verificação.
