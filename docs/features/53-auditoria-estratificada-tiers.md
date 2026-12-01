# Feature 53 — Auditoria Estratificada Ex-Ante por Prontidão de Dados (Tiers 0–3) e Diagnóstico de Heterogeneidade Regional

> **Aviso de fronteira clínica e operacional:** *Not for patient care or live clinical use.* Todos os resultados desta feature são exclusivamente de pesquisa metodológica e diagnóstico científico.

## 1. Motivação e Pergunta Científica

No benchmark estadual de 30 regiões de saúde do Rio Grande do Sul (`v20_clean_baseline`, 6 folds `2019–2024`, `gbdt_agaci`), `clinico` (`MASE_macro = 0,9273`, `MASE_pooled = 0,9062`, `ΔR² = 0,2250`) e `respiratorio` (`MASE_macro = 0,8662`, `MASE_pooled = 0,8718`, `ΔR² = 0,1899`) superam consistentemente a persistência, enquanto `uti_adulto` (`MASE_macro = 0,9486`, `MASE_pooled = 0,9531`, `ΔR² = 0,0771`) permanece abaixo do piso de habilidade preditiva (`ΔR² >= 0,20`).

A Feature `F53` testa formalmente a hipótese de **restringir a cobertura regional a territórios com maior prontidão de dados**, evitando o viés de seleção (*cherry-picking*) por meio de uma arquitetura em **3 camadas** pré-registrada em [SPEC-f53-stratified-tier-audit.md](../../spec/SPEC-f53-stratified-tier-audit.md):

1. **Camada 1 (Benchmark Oficial Inalterado):** as 30 regiões do RS permanecem a régua oficial (evitando inflação artificial de métricas globais).
2. **Camada 2 (Auditoria Estratificada *Ex-Ante*, Decomposição de Erros e Ablação A/B):**
   - Classificação determinística em **Tiers 0–3** computada **estritamente sobre a janela de treino (`ano_epi <= y − 2`)** para cada fold `y` (`2019–2024` principal e `2019–2025 ≤ 44` provisório), com **holdout `2026` lacrado** (`zero_2026_verified = true`).
   - Tabela completa de atrito amostral conforme **RECORD** (`reports/runs/f53_tier_audit/attrition_table.csv`).
   - Decomposição de erro por 6 determinantes *ex-ante* (Spearman + regressão robusta Huber).
   - Ablação A/B pré-registrada: **Treino Global (30 regiões)** vs. **Treino Restrito (`Tier 1+2` e `Tier 1`)**, exigindo `ΔMASE_pooled <= −2,0%`, `Δ(ΔR²) >= +0,02`, cobertura `>= 80%` e `0` violações monotônicas.
3. **Camada 3 (Sítio Sentinela Condicional — Porto Alegre / GERINT):** sondagem em memória da disponibilidade de série histórica contínua `2021–2024` de fila regulada em `dadosabertos.poa.br`.

---

## 2. Definição Determinística dos Tiers *Ex-Ante*

Calculados exclusivamente sobre `ano_epi <= train_end_year`:

| Tier | Rótulo | Critério *ex-ante* |
|---|---|---|
| **Tier 0** | Sem oferta no alvo | `mean(ocupacao) == 0` e `mean(cnes_sus) == 0` (sem oferta nem ocupação no treino) |
| **Tier 1** | Polos Terciários / HU | Hospital-escola (`HU`), `zero_cap_rate = 0%`, `G3 < 5%` e `>= 30` leitos/dia |
| **Tier 2** | Interior Estável | `zero_cap_rate = 0%` e `>= 10` leitos/dia (não Tier 1) |
| **Tier 3** | Cadastro Frágil / Baixo Volume | Demais regiões ativas (lacunas CNES ou volume `< 10` leitos/dia) |

---

## 3. Resultados Empíricos (6 Folds `2019–2024` · `gbdt_agaci`)

### 3.1. Desempenho Estratificado por Tier

| Alvo | Tier | Regiões únicas | MASE macro | MASE pooled | ΔR² mediano | Cobertura (80%) | Fase (sem.) |
|---|---|---:|---:|---:|---:|---:|---:|
| **UTI adulto** | **Tier 1** (Polos HU) | 6 | 0,9912 | **1,0063** | **0,0212** | 81,0% | 2,0 |
| **UTI adulto** | **Tier 2** (Interior Estável) | 15 | **0,8965** | **0,9315** | **0,2240** | 81,1% | 2,0 |
| **UTI adulto** | **Tier 3** (Cadastro Frágil) | 16 | 0,9390 | 0,9799 | 0,1420 | 82,7% | 2,0 |
| **Clínico** | **Tier 1** (Polos HU) | 15 | 0,9331 | 0,9299 | 0,1315 | 82,7% | 2,0 |
| **Clínico** | **Tier 2** (Interior Estável) | 16 | 0,8897 | 0,9206 | **0,2019** | 82,7% | 2,0 |
| **Respiratório** | **Tier 2** (Interior Estável) | 1 | 0,9646 | 0,9881 | 0,0855 | 76,9% | 2,0 |
| **Respiratório** | **Tier 3** (Baixo Volume) | 29 | 0,8526 | 0,8606 | 0,2969 | 81,1% | 2,0 |

**Descoberta central — o Paradoxo dos Polos Terciários:**
1. No **Tier 2** (interior estável, sem lacunas CNES e fora da saturação crônica de capital), o `gbdt_agaci` **já ultrapassa o piso de habilidade preditiva em UTI adulto (`ΔR² = 0,2240 >= 0,20`, `MASE_macro = 0,8965`)** e em `clinico` (`ΔR² = 0,2019`).
2. No **Tier 1** (polos terciários com HU, como Região 10 — Capital/POA e Região 21 — Sul), o desempenho em `uti_adulto` é o **pior dos três estratos** (`MASE_pooled = 1,0063`, pior que persistência; `ΔR² = 0,0212`). O motivo não é falta de dados cadastrais, mas **censura física pela oferta** (ocupação crônica ~95–100%) e **demanda reprimida em fila regulada** invisível no SIH.
3. No **Tier 3**, a degradação está associada a lacunas cadastrais CNES (`zero_cap_rate`: Spearman `ρ = +0,223` com MASE; inclinação Huber `+0,022`) e baixa massa amostral.

### 3.2. Ablação Pré-Registrada: Treino Global (30 regiões) vs. Treino Restrito (`2019–2024`)

Os subconjuntos de ablação são fixados *ex-ante* sobre a janela de treino `<= 2017` de `uti_adulto` (`Tier 1+2`: `n = 13` regiões; `Tier 1`: `n = 5` regiões) e avaliados nos 6 folds `2019–2024` (`seed = 42`):

| Alvo | Subconjunto avaliado (`n`) | Global MASE | Restrito MASE | Δ MASE | ΔR² (Glob → Rest) | Cov. Rest. | Decisão |
|---|---|---:|---:|---:|---:|---:|---|
| **UTI adulto** | **Tier 1+2 (`n = 13`)** | 0,9630 | **0,9405** | **−2,34%** | 0,0606 → **0,1340** (+0,0733) | 82,1% | **`ACCEPT_RESTRICTED_TRAINING`** |
| **UTI adulto** | Tier 1 (`n = 5`) | 0,9810 | 0,9764 | −0,47% | 0,0211 → 0,0696 (+0,0485) | 81,2% | `KEEP_GLOBAL_POOLING` |
| **Clínico** | Tier 1+2 (`n = 13`) | 0,8958 | 0,8947 | −0,12% | 0,2362 → 0,2556 (+0,0194) | 81,1% | `KEEP_GLOBAL_POOLING` |
| **Clínico** | Tier 1 (`n = 5`) | 0,8688 | 0,8939 | **+2,89%** | 0,2556 → 0,2413 (−0,0143) | 81,0% | `KEEP_GLOBAL_POOLING` |
| **Respiratório** | Tier 1+2 (`n = 13`) | 0,8864 | 0,8746 | −1,33% | 0,1697 → 0,1914 (+0,0217) | 81,7% | `KEEP_GLOBAL_POOLING` |
| **Respiratório** | Tier 1 (`n = 5`) | 0,8823 | 0,8690 | −1,51% | 0,1542 → 0,1733 (+0,0192) | **79,4%** | `KEEP_GLOBAL_POOLING` |

**Interpretação científica da ablação:**
- **Vitória diagnóstica em `uti_adulto` (`Tier 1+2`, `n = 13`):** remover as 17 regiões com cadastro CNES frágil ou volume mínimo (`Tier 3`/`Tier 0`) do treinamento **passou todos os critérios pré-registrados** (`−2,34% <= −2,0%`, `+0,0733 >= +0,02`, cobertura `82,1% >= 80%`, zero violações). Isso demonstra que o ruído cadastral do `Tier 3` degrada as divisões das árvores globais em UTI.
- **Rejeição da restrição extrema (`Tier 1`, `n = 5`) e em `clinico`/`respiratorio`:** restringir demais destrói o poder estatístico do *pooling* (piorando `clinico` em `+2,89%` e derrubando a cobertura de `respiratorio` para `79,4% < 80%`) e não resolve a censura pela oferta nos polos terciários (`MASE = 0,9764` em UTI `Tier 1`).

### 3.3. Camada 3 — Sondagem do Sítio Sentinela (GERINT-POA)

A inspeção em memória do recurso oficial `gerint_solicitacoes.zip` no portal `dadosabertos.poa.br` (`HTTP 200`, `703.764` bytes, `Last-Modified: 2026-11-27`, zero persistência de microdados em disco e zero inspeção de registros `>= 2026`) confirmou que o portal publica apenas um **snapshot rolante recente** (`14.778` registros):
- **`2021–2024`: `0` registros**;
- **`2025`: `219` registros remanescentes** (apenas `14` de `UTIADULTO`);
- **`>= 2026`: `14.559` registros** (holdout lacrado, nunca lido ou persistido).

Portanto, o **critério de parada pré-registrado da Camada 3 foi acionado formalmente** (`STOP_CRITERION_TRIGGERED`, registrado em `reports/runs/f53_tier_audit/gerint_poa_probe.json`). A viabilização do experimento A/B em Porto Alegre exigirá acordo institucional (SMS-POA / SES-RS) ou solicitação via LAI para série semanal agregada `2019–2024` de fila regulada (`UTIADULTO`, sem PII, com supressão LGPD `n < 5`).

---

## 4. Artefatos e Verificação

- **Especificação formal:** [spec/SPEC-f53-stratified-tier-audit.md](../../spec/SPEC-f53-stratified-tier-audit.md)
- **Módulo de auditoria:** [src/previsao_leitos/audit/tier_analysis.py](../../src/previsao_leitos/audit/tier_analysis.py)
- **Testes unitários e *prove-it* (`C-09`):** [tests/unit/test_tier_analysis.py](../../tests/unit/test_tier_analysis.py)
- **Script executável reproduzível:** [scripts/run_f53_tier_audit.py](../../scripts/run_f53_tier_audit.py)
- **Relatório PDF editorial F53 + figuras 300 DPI:** [docs/RELEASES/f53-auditoria-tiers/Relatorio_F53_Auditoria_Estratificada_Tiers.pdf](../RELEASES/f53-auditoria-tiers/Relatorio_F53_Auditoria_Estratificada_Tiers.pdf)
- **Artefatos numéricos e manifesto SHA-256:** `reports/runs/f53_tier_audit/`
