# Ideias de Mudança e Melhoria — Previsão de Leitos

> Inventário exaustivo de todas as possibilidades: [`POSSIBILIDADES-MELHORIA.md`](POSSIBILIDADES-MELHORIA.md).
> Este documento é o resumo priorizado.

**Data:** 2026-11-30 · **Escopo:** V1 (RS, `v20_clean_baseline`) com trilha para V2 · **Fronteira:** pesquisa aberta
*Not for patient care or live clinical use.*

---

## 1. Sumário executivo

1. **O gargalo é informação, não arquitetura.** Mais de 16 experimentos foram rejeitados na régua
   (ENSO RONI/BOM/SOI, temperatura, dengue, memória do choque, ensemble, neural, duas correções
   de capacidade, delta-first, stacking condicional F37/F37b, remoção de estáticas F38b, F39 B4/B5,
   A12/A13, F43 SRAG direto e nowcast da cauda 2025). Nenhum superou o campeão de forma uniforme.
2. **UTI é nowcast, não previsão.** No baseline saneado `v20_clean_baseline` (7 folds `2019–2025 <= 44`),
   `gbdt_agaci` explica apenas `7,5%` da mudança em UTI adulto (`ΔR² = 0,075`; `0,077` em 6 folds)
   e tem `MASE = 0,9636` (`0,9486` em 6 folds). Chuva/API não contêm sinal suficiente para a mudança de UTI.
3. **Clínico e respiratório têm sinal exógeno/sazonal mais forte.** Em 6 folds (`2019–2024`),
   clínico atinge `ΔR² = 0,225` (`0,132` em 7 folds pela queda em `2025 <= 44`) e respiratório
   atinge `MASE = 0,8649` / `ΔR² = 0,195` em 7 folds.
4. **Trilha SIVEP-Gripe/SRAG encerrada na Onda 2 (`F51`, `H2`/`H3`):**
   os microdados `INFLUD19..25` foram agregados por região e semana ISO (`srag_uti_region_week.parquet` e
   `srag_non_uti_region_week_vintage.parquet`, supressão `n < 5`, raw expurgado do disco). Tanto o re-piloto
   *vintage* `DT_DIGITA <= t₀` (`H3`: UTI `ΔR² −0,025`, resp. `+0,013 < +0,02`) quanto o detector causal de
   *onset* com rótulo SRAG (`H2`: UTI `Recall@lead≥2 = 0,109 < 0,35`) falharam os critérios pré-registrados.
   Em contrapartida, **`H4` (`ridge_monotone_agaci`)** foi aceito como desafiante especializado em
   `respiratorio` (`5/6` folds, `ΔR² 0,2238`, `0` violações), enquanto `H5` (`bocpd_stacked_agaci`) falhou
   `ΔR² ≥ 0,25` em clínico por margem mínima (`0,2384`). *Wastewater* exige intervenção humana e fica adiado.
5. **Auditoria Estratificada *Ex-Ante* por Prontidão de Dados (`F53`, Tiers 0–3):**
   a estratificação causal *ex-ante* (`ano_epi <= y − 2`) revelou o **paradoxo dos polos terciários**: no `Tier 2` (interior estável sem lacunas CNES), `uti_adulto` já atinge **`ΔR² = 0,2240`** (`>= 0,20`, `MASE_macro = 0,8965`), enquanto no `Tier 1` (polos HU como POA/Sul) a censura pela oferta produz `MASE_pooled = 1,0063` e `ΔR² = 0,0212`. Na ablação pré-registrada, excluir regiões `Tier 3`/`Tier 0` do treino em `uti_adulto` (`Tier 1+2`, `n = 13`) **passou todos os critérios** (`MASE_pooled 0,9630 → 0,9405`, `−2,34%`; `ΔR² 0,0606 → 0,1340`, `+0,0733`; cov. `82,1%`; `0` viol.), enquanto restringir apenas ao `Tier 1` (`n = 5`) ou a `clinico`/`respiratorio` falha a régua. A sondagem em memória de `GERINT-POA` (`dadosabertos.poa.br`) confirmou apenas snapshot rolante (`0` registros em `2021–2024`, `219` em `2025`, `14.559` `>=2026` lacrados) → `STOP_CRITERION_TRIGGERED` (requer pedido LAI/convênio SMS-POA para série histórica semanal `2019–2024` sem PII).

---

## 2. Base de evidência (o que já sabemos)

| Achado | Evidência (`v20_clean_baseline`) | Implicação |
| :--- | :--- | :--- |
| MASE `0,9636` (7f) / `0,9486` (6f) em UTI | `ΔR² = 0,075` (7f) / `0,077` (6f) | Não chamar de previsão; é *nowcast* calibrado |
| Sinal exógeno UTI limitado | `ΔR² ≈ 0,005` só com chuva/API; F43 rejeitada | Nenhuma feature atual antecipou pico de UTI |
| Sinal clínico e respiratório real | Clínico `ΔR² 0,225` (6f); respiratório `MASE 0,8649`, `ΔR² 0,195` (7f) | Espaço para `H3` (SRAG não-UTI) e `H4` (Ridge monotônico) |
| Erro de fase `5,9` sem. (UTI 7f; `xcorr_lag = 2,0`) | Fig. 8 / F35 / `H1` | Atacar com detector de *onset* (`H2`) e `BOCPD` (`H5`) |
| Pandemia é regime, não viés | `1,83×` em 2021 vs. 2019; `ridge_pooled` viola monotonicidade | Manter `AgACI` e monotonicidade exata (`ADR-0001`/`0012`) |
| Cobertura resolvida (`ADR-0012`) | `gbdt_agaci`: `80,3%–80,9%` (7f) e `80,8%–82,7%` (6f) | `gbdt_agaci` promovido a campeão |

---

## 3. Ideias por camada

### A. Dados (única alavancagem causal não testada)

| # | Ideia | Ganho esperado | Custo | Critério de parada |
| :--- | :--- | :--- | :--- | :--- |
| A1 | **SIVEP-Gripe/SRAG** (piloto F43 → frente `H2`/`H3`) | F43 rejeitada como feature direta; `H2` (rótulo *onset*) e `H3` (não-UTI *vintage*) na Onda 2 | Concluída agregação (`n < 5`) | Critério pré-registrado Onda 2 (`H2`/`H3`) |
| A2 | **Wastewater** (SARS-CoV-2/influenza) como alternativa ao SIVEP | **Incerto**: mesmo teto; granularidade dilui | Médio | **Humano** (sem CSV aberto) → adiar/descartar |
| A3 | **Ocupação UTI COVID** (2020–2022) | Robustez, não MASE (oráculo −0,4%) | Baixo-médio | Só se for para V2/regime |
| A4 | **SINAN leptospirose** (onda 2) | Médio em eventos | Médio | Sem acesso → aguardar |
| A5 | **Mobilidade/stringência** (2020–22) | Baixo fora de pandemia | Baixo | Não priorizar |
| A6 | **CNES habilitações COVID** | Corrige capacidade 2020–21 | Baixo | Já diagnosticado; usar onde validado |

### B. Modelagem

| # | Ideia | Ganho esperado | Custo | Critério |
| :--- | :--- | :--- | :--- | :--- |
| B1 | **Empilhar só o P50 + AgACI (`stacked_delta_agaci`)** | Testado (F37b rejeitado na catraca); referência `MASE 0,9402` (7f) com `0` viol. | Baixo | Base para `H5` (`BOCPD`/EWMA causal na Onda 2) |
| B2 | **Peso condicionado à volatilidade recente** | Testado em F37b; limiar congelado em `cal_df` (M7) | Baixo | Evoluir com detector causal `BOCPD`/EWMA (`H5`) |
| B3 | **Modelo de timing do pico** (`SurgeTimingModel`, F40) | Produtizado (F40): precisão `0,92`, recall `0,16` | Concluído (F40) | Evoluir com rótulo SRAG em `H2` (Onda 2) |
| B4 | **Multi-horizonte direto** (`h=1–6`, F39) | Rejeitado em F39 (`ΔR² ≈ 0,03` UTI) | Concluído (F39) | Encerrado |
| B5 | **Change-point/nowcast semanal** | F39 rejeitado (`B5`); retomado como `BOCPD`/EWMA causal (`H5`) | Médio | Pré-registrado Onda 2 (`H5`) |
| B6 | **Pooling hierárquico** para regiões pequenas (bayes já existe) | Reduz erro em regiões pequenas | Médio | ΔR² maior sem piorar MASE |
| B7 | **Modelo delta dedicado para clínico** (com âncora parcial) | +3–5% MAE | Baixo | ΔR² ≥ 0,25 |

### C. Avaliação (barato e alto valor)

| # | Ideia | Por quê |
| :--- | :--- | :--- |
| C1 | **ΔR² e `sign_hit` como métricas primárias de “previsão”** (já instrumentados) | MASE é dominado pela âncora |
| C2 | **Recall e lead time de eventos** (surtos, picos) | É o que importa operacionalmente |
| C3 | **Erro de fase como gate** (≤ 2 semanas para “previsão”) | Hoje todos reprovam |
| C4 | **Relatar pooled e mediana entre folds** | Evita escolher o número conveniente |
| C5 | **Pré-registro por experimento** (mantido) | Evita racionalização *post hoc* |
| C6 | **Testes placebo** (choque aleatório, região trocada) | Detecta vazamento/artefato |

### D. Produto

| # | Ideia | Ganho |
| :--- | :--- | :--- |
| D1 | Comunicar **nowcast + incerteza** (não “previsão de demanda”) | Honestidade e utilidade |
| D2 | **Simulação de contingência** (SimPy) com bandas calibradas | Apoio a cenários, não decisão |
| D3 | Limiares de alerta baseados em **probabilidade de ultrapassar capacidade** | Métrica acionável |
| D4 | Relatório por região com **fase e incerteza** explícitas | Transparência |

### E. Engenharia e escala (V2)

| # | Ideia | Ganho |
| :--- | :--- | :--- |
| E1 | Extração nacional **incremental por UF** com `dry_run` e teto de custo | V2 sem estourar orçamento |
| E2 | Data lake 2 níveis (Polars) já implementado | Escala sem Dask |
| E3 | Reprodutibilidade (manifest, seeds, hash) | Auditoria |
| E4 | Monitoramento de deriva (PSI/KS por região) | Detecta regime novo cedo |

---

## 4. Priorização (impacto × esforço)

| Prioridade | Item | Impacto | Esforço |
| :--- | :--- | :--- | :--- |
| **1** | `H4` (`Constrained Ridge` monotônico + `AgACI`, Onda 2) | Médio (reduzir violações e melhorar respiratório) | Baixo |
| **2** | `H5` (`BOCPD`/EWMA causal no `stacked_delta_agaci`, Onda 2) | Médio (calibração/regime) | Baixo-médio |
| **3** | `H2` (detector de *onset* com rótulo SRAG `B19/D11`, Onda 2) | Médio-alto (fase/eventos) | Médio |
| **4** | `H3` (re-piloto SRAG não-UTI + corte *vintage* `DT_DIGITA <= t₀`, Onda 2) | Médio (respiratório) | Médio |
| **5** | `H7` / `H8` / `H6` (CNES HB, triângulo diárias SIH, Zenodo+GEFS — Onda 3 condicional) | Médio | Médio-alto |
| **6** | E1 V2 incremental por UF (após V1 fechado) | Alto (longo prazo) | Alto |
| **7** | A3/A5 pandemia | Baixo (robustez) | Baixo |

---

## 5. Roadmap pós-`v20_clean_baseline` (Ondas 2 e 3)

**Onda 1 (concluída — `v20_clean_baseline`)**
- Saneamento `M1–M12`, `D1–D5`, `H1` (`xcorr_lag`), testes *Prove-It* (`C-09`), separação imutável de painéis (`<= 2024` vs `2025`), agregados SRAG com supressão `n < 5` + expurgo de `INFLUD*.parquet` e `ADR-0012` (`gbdt_agaci`).

**Onda 2 (concluída — `F51`, [51-onda2-experimentos-h4-h5-h2-h3.md](features/51-onda2-experimentos-h4-h5-h2-h3.md))**
- `H4` (`ridge_monotone_agaci`): ✅ **aceito como desafiante especializado em `respiratorio`** (`5/6` folds, `MASE_pooled 0,8640`, `ΔR² 0,2238`, fase `5,50` sem., cobertura `80,5%`, `0` violações); `gbdt_agaci` permanece campeão global.
- `H5` (`bocpd_stacked_agaci`): ❌ **rejeitado por margem mínima** (`clinico` `MASE_worst 0,9962` `-2,34%`, mas `ΔR² 0,2384 < 0,25`; UTI `MASE_worst` inalterado).
- `H2` (`OnsetSurgeDetector` + rótulo SRAG `B19/D11`): ❌ **rejeitado** (critério de parada em UTI: `Recall@lead≥2 = 0,109 < 0,35`).
- `H3` (SRAG não-UTI *vintage* `DT_DIGITA <= t₀`): ❌ **rejeitado** (UTI `ΔR² −0,025`; resp. `+0,013 < +0,02`, `xcorr_lag` inalterado; trilha SRAG encerrada).

**Onda 3 (concluída — `F52`, [52-onda3-dados-h7-h8-h6.md](features/52-onda3-dados-h7-h8-h6.md))**
- `H7` (`CNES HB` + `capacity_median` com `AgACI`): ❌ **rejeitado para modelagem** (`HB` reduz `G3` em `-55%` e `zero_cap 1,01% → 0,44%`, mas derruba `ΔR²` em `-41%..-97%`; `capacity_median` piora `uti_total` `+0,21%`; mantidos `ADR-0009`/`0010`).
- `H8` (triângulo de diárias SIH validado em `2024`): ❌ **rejeitado na cauda 8 sem.** (`WMAPE 16,07%` UTI / `12,57%` PD `>> 5%` por aceleração fiscal de dezembro; reforça `ADR-0011` `2025 <= sem. 44`).
- `H6` (cotas Zenodo `16929471` + `NOAA GEFS` no `F03`): ❌ **encerrado por critério de parada** (Zenodo cobre apenas 3 eventos `2023/2024`; `GEFS` quebra `v11→v12` em `2020-09`).

---

## 6. O que **não** fazer

- Mais variantes de árvore/GBDT (esgotado).
- ENSO, temperatura, capacidade — rejeitados com evidência.
- Perseguir MASE: ele é dominado pela âncora.
- V2 nacional antes do sinal — escala amplia o erro.
- Escolher peso/base por regime **depois** de ver o resultado.

---

## 7. Como medir sucesso (`v20_clean_baseline` → Onda 2)

| Métrica | `v20_clean_baseline` (7f / 6f) | Meta Onda 2 |
| :--- | ---: | ---: |
| ΔR² UTI adulto | `0,075` / `0,077` | ≥ 0,20 (ou manter como *nowcast* com fase melhor) |
| ΔR² clínico | `0,132` / `0,225` | ≥ 0,25 |
| ΔR² respiratório | `0,195` / `0,190` | ≥ 0,25 (com `H3`/`H4`) |
| Erro de fase UTI (`peak_abs_median`) | `5,9` / `4,6` sem. (`xcorr_lag 2,0`) | ≤ 3 sem. |
| Cobertura P10–P90 (4 alvos) | `80,3%–80,9%` (7f) / `80,8%–82,7%` (6f) | ≥ 80% sem regredir |
| MASE UTI adulto | `0,9636` / `0,9486` | ≤ 0,94 sem piorar folds |

O sucesso deve ser medido em **ΔR², fase e eventos** — não em MASE, que já está no seu limite
estrutural sem informação nova.
