# F52 — Onda 3 (Condicional): Dados e Governança Física (`H7`, `H8` e `H6`)

> **Status:** ✅ Concluída (`3/3` hipóteses rejeitadas ou encerradas por critério de parada pré-registrado) | **Baseline:** `v20_clean_baseline` | **Holdout:** `2026` lacrado (`zero_2026_verified: true`) | **Fronteira:** *Not for patient care or live clinical use.*

## 1. Objetivo e Protocolo Pré-Registrado

Encerrada a Onda 2 ([F51](51-onda2-experimentos-h4-h5-h2-h3.md)), a Onda 3 avaliou condicionalmente as três frentes de dados e governança física mapeadas na auditoria ([report.md](../audit/runs/2026-11-30/report.md)), obedecendo integralmente: (a) **selo do holdout `2026`** (zero linhas ou arquivos `>= 2026`), (b) **consultas BigQuery parametrizadas** (`ScalarQueryParameter`, `dry_run=True` e respeito estrito ao teto `PREVISAO_MAX_BQ_MB = 2000 MB`), e (c) **critérios de parada pré-registrados**.

---

## 2. `H7` — Habilitações CNES `HB` + `capacity_median` com `AgACI`

- **Extração BigQuery (`<= 2025`, zero 2026):** `basedosdados.br_ms_cnes.habilitacao` (`data/raw/cnes_habilitacao_rs_2010_2025.parquet`, `330.676` linhas, `2010–2025`, SHA-256 `401011f258f5`) e `basedosdados.br_ms_cnes.dicionario` (`374` linhas, códigos UTI adulto `2601`, `2604`, `2696`, `2608`, `2609`, `2699` e UTI Adulto COVID-19 `2612`).
- **Artefatos:** `reports/runs/wave3_h7_capacity/{h7a_capacity_ab_folds.csv,h7b_g3_summary.json,h7b_cnes_hb_folds.csv}`.
- **Critério pré-registrado:** redução material do gate `G3` sem piorar `MASE` em nenhum alvo e mantendo cobertura `>= 0,80` com `gbdt_agaci`.

### 2.1 `H7a` — A/B `capacity_fallback=capacity_median` com `gbdt_agaci` (6 folds `2019–2024` e 7 folds `2019–2025 <= 44`)

| Alvo | Configuração (`basis__fallback`) | `MASE_macro` (6f) | `MASE_pooled` (6f) | Cobertura (6f) | `ΔR²` (6f) | `event_mae` (6f) | `MASE_pooled` (7f) | `ΔR²` (7f) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `uti_adulto` | `sus__demand_mean` (default) | `0,9486` | `0,9531` | `0,8179` | `0,0771` | `42,82` | `0,9715` | `0,0747` |
| `uti_adulto` | `sus__capacity_median` | **`0,9473`** | **`0,9516`** | `0,8176` | **`0,0819`** | **`42,04`** | **`0,9616`** | **`0,0946`** |
| `uti_adulto` | `existing__capacity_median` | `0,9465` | `0,9586` | `0,8199` | `-0,0326` | `41,73` | `0,9757` | `0,0107` |
| `uti_total` | `sus__demand_mean` (default) | **`0,9415`** | **`0,9516`** | `0,8141` | `0,0770` | `54,84` | **`0,9815`** | `0,0431` |
| `uti_total` | `sus__capacity_median` | `0,9433` | `0,9536` (`+0,21%`) | `0,8147` | `0,0766` | `54,90` | `0,9856` | `0,0422` |
| `uti_total` | `existing__capacity_median` | `0,9483` | `0,9715` | `0,8151` | `-0,0483` | `56,34` | `0,9854` | `0,0126` |
| `clinico` / `respiratorio` | `sus__demand_mean` vs. `capacity_median` | idêntico | idêntico | idêntico | idêntico | idêntico | idêntico | idêntico |

### 2.2 `H7b` — Impacto de CNES Habilitações (`HB`) no Gate `G3` e no `gbdt_agaci` (`uti_adulto`)

| Denominador (`uti_adulto`) | `G3` `max_ratio` (`2010–24`) | Violações `> 1,30` (`2010–24` / `2020–22`) | Lacunas `cap <= 0` (`2010–24`) | `MASE_pooled` 6f (`demand_mean` / `cap_median`) | `ΔR²` 6f (`demand_mean` / `cap_median`) | Cobertura 6f |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `cnes_uti_sus_leitos` (baseline) | `8,4847` (`FAIL`) | `1.187` / `1.089` | `238` (`1,01%` `FAIL`) | **`0,9531`** / **`0,9516`** | **`0,0771`** / **`0,0819`** | `0,8179` / `0,8176` |
| `cnes_uti_exist_leitos` | `8,4847` (`FAIL`) | `401` / `382` | `221` (`0,94%` `FAIL`) | `0,9586` (`cap_median`) | `-0,0326` | `0,8199` |
| `cnes_uti_sus_plus_covid_hb` (`+2612`) | **`3,8103`** (`FAIL`) | **`542` / `444`** (`-54%`) | `108` (`0,46%` `PASS`) | `0,9540` / `0,9570` | `0,0454` / `0,0268` | `0,8208` / `0,8196` |
| `cnes_uti_sus_max_hb` (`max(sus, HB)`) | **`3,8103`** (`FAIL`) | **`542` / `444`** (`-54%`) | **`103` (`0,44%` `PASS`)** | `0,9567` / `0,9635` | `0,0449` / `0,0126` | `0,8160` / `0,8173` |
| `cnes_uti_sus_union_hb` | **`3,8103`** (`FAIL`) | **`542` / `444`** (`-54%`) | **`103` (`0,44%` `PASS`)** | `0,9563` / `0,9642` | `0,0426` / `0,0020` | `0,8160` / `0,8170` |

- **Mecanismo:** `CNES HB` reduz drasticamente o `G3` (`max_ratio` `-55,1%`, violações `-54,3%`, lacunas de capacidade zero abaixo do teto `0,50%`: `1,01% → 0,44%`), **mas piora `MASE_pooled` e derruba `ΔR²` em `-41%` a `-97%` em todas as variantes 6-fold** porque portarias de habilitação introduzem degraus administrativos abruptos/retroativos no denominador `y / cap`. Já `capacity_median` melhora `uti_adulto` (`+0,0048 ΔR²`), mas piora `uti_total` (`+0,21%` MASE).
- **Veredito `H7`:** **❌ REJEITADO para promoção no pipeline preditivo** — mantidos os defaults de [ADR-0009](../adr/0009-capacidade-permanece-sus.md) (`sus`) e [ADR-0010](../adr/0010-fallback-capacidade-permanece-demand-mean.md) (`demand_mean`). `CNES HB` permanece útil exclusivamente como indicador diagnóstico administrativo de capacidade.

---

## 3. `H8` — Triângulo de Atraso de Diárias SIH Validado em `2024`

- **Extração BigQuery (`<= 2025`, zero 2026):** consulta parametrizada mínima de 6 colunas em `basedosdados.br_ms_sih.aihs_reduzidas` (`ano BETWEEN 2024 AND 2025`, dentro do teto `PREVISAO_MAX_BQ_MB = 2000 MB`), salva em `data/raw/sih_delay_triangle_diarias_rs_2024_2025.parquet` (`1.481` linhas, `ano_epi 2024–2025`, `max_cmpt = 2025`, SHA-256 `f2e58e9817ab`). *(Tentativa inicial com `2020–2025` e 8 colunas foi bloqueada automaticamente pelo guardrail `maximum_bytes_billed` em `5,32 GB`.)*
- **Artefatos:** `reports/runs/wave3_h8_delay_diarias/{h8_summary.json,h8_2024_tail_validation.csv,h8_2024_monthly_wom_validation.csv,h8_2025_tail_diagnostic.csv}`.
- **Critério pré-registrado:** validação retrospectiva na cauda censurada simulada de `2024` (`W45–W52`, corte estrito `ano_cmpt == 2024` vs. verdade madura `ano_cmpt <= 2025`) com **`WMAPE < 5%`** e superioridade sobre `ChainLadder` de internações (`F46`).

### 3.1 Completude empírica mensal (`2024 M1–M10`, estritamente `ano_cmpt == 2024`)

| Defasagem mensal (`m_lag`) | Internações (`adm`) | Pacientes-dia (`pd`) | Diárias UTI (`uti`) |
| :---: | :---: | :---: | :---: |
| `0` mês (mesma competência) | `47,18%` | `40,68%` | **`32,96%`** |
| `1` mês | `86,92%` | `84,04%` | **`79,66%`** |
| `>= 2` meses | `100,00%` | `100,00%` | `100,00%` |

*(Confirma a causa estrutural do fracasso de `F46`: internações com UTI têm permanência maior e são faturadas significativamente mais tarde que internações gerais.)*

### 3.2 Validação retrospectiva na cauda de `2024` (`W45–W52`, corte `2024-12`)

| Método | Alvo | `WMAPE` (`W45–W52`) | Viés (`W45–W52`) | `WMAPE` Nov (`W45–W48`, `m_lag=1`) | `WMAPE` Dez (`W49–W52`, `m_lag=0`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Bruto censurado (`ano_cmpt == 2024`) | Diárias UTI | `50,88%` | `-50,88%` | — | — |
| `ChainLadder` semanal (`F46` admissões) | Diárias UTI | `20,70%` | `+18,83%` | — | — |
| `ChainLadder` semanal direto (`H8`) | Diárias UTI | `68,53%` | `+68,53%` | — | — |
| `ChainLadder` mensal plano (`H8`) | Diárias UTI | `26,05%` | `-12,65%` | — | — |
| `ChainLadder` mensal `week-of-month` (`F46` adm.) | Diárias UTI | `21,60%` | `-21,60%` | — | — |
| **`ChainLadder` mensal `week-of-month` (`H8`)** | **Diárias UTI** | **`16,07%`** (`> 5%`) | `+14,48%` | **`2,66%`** (`-0,46%`) | **`30,07%`** (`+30,07%`) |
| Bruto censurado (`ano_cmpt == 2024`) | Pacientes-dia | `42,92%` | `-42,92%` | — | — |
| **`ChainLadder` mensal `week-of-month` (`H8`)** | **Pacientes-dia** | **`12,57%`** (`> 5%`) | `+10,15%` | **`2,59%`** (`-2,05%`) | **`23,39%`** (`+23,39%`) |

- **Mecanismo (descoberta-chave):** o faturamento SIH é **mensal** (`ano_cmpt, mes_cmpt`) e apresenta **aceleração não-estacionária de fechamento fiscal em dezembro** (`W49–W52`, `m_lag = 0`): a fração faturada no próprio mês em dezembro excede em até `+57%` a média de jan–ago, gerando sobrestimação de `+23%` a `+30%` na cauda final, mesmo quando novembro (`W45–W48`, `m_lag = 1`) atinge `2,6%` de WMAPE.
- **Veredito `H8`:** **❌ REJEITADO na régua de 8 semanas (`WMAPE 16,07%` UTI e `12,57%` PD `>> 5%`)**. Não aplicado a `2025`; reforça diretamente a política de truncamento de [ADR-0011](../adr/0011-transicao-avaliacao-2025.md) Opção A (`2025` em `semana_epi <= 44` até o fechamento com competências futuras).

---

## 4. `H6` — Cotas Zenodo IPH-UFRGS + `GEFS` no `F03` Hidrológico

- **Artefato:** `reports/runs/wave3_h6_hydro_probe/h6_feasibility.json`.
- **Critério de parada pré-registrado:** encerrar se a cobertura temporal dos *hindcasts* `GEFS` não cobrir `2019–2025` sem viés de reanálise ou sem série contínua para `F03` OOF causal.
- **Evidência verificada diretamente nas fontes oficiais:**
  1. **Zenodo IPH-UFRGS (`10.5281/zenodo.16929471`, `4.6_DESCRIÇÃO_METADADOS/Dicionário de dados.pdf`):** cobre exclusivamente a caracterização e modelagem MGB dos **3 eventos extremos** de setembro/2023, novembro/2023 e maio/2024 (*Paiva et al., 2025*), **sem série contínua `2010–2022`** necessária para treino causal *out-of-fold* das folds `2019–2024`.
  2. **NOAA `GEFS` (S3 público verificado ao vivo):** `noaa-gefs-retrospective/GEFSv12/reforecast/` encerra em **`2020/`** (reanálise congelada), enquanto `noaa-gefs-pds/` sofre **quebra estrutural de modelo/resolução em `2020-09-23`** (`GEFSv11` `pgrb2a` em `2019–2020-09` → `GEFSv12` `atmos` em `2020-09–2025`), violando estacionariedade entre treino e teste.
  3. **Evidência prévia de teto (`F41` / `A13`):** mesmo um **oráculo perfeito de chuva futura** sem ruído não elevou `ΔR²` na demanda hospitalar.
- **Veredito `H6`:** **❌ ENCERRADO POR CRITÉRIO DE PARADA PRÉ-REGISTRADO** (sem baixar ~2,8 GB de arquivos de evento único nem introduzir viés de reanálise no `F03`).

---

## 5. Síntese das Ondas 1–3 (`V1 RS`)

Com a conclusão da Onda 3 (`F52`), todas as hipóteses mapeadas no plano 30/60/90 da auditoria (`M0`–`M5`, `H1`–`H8`) foram executadas com pré-registro, verificação independente e selo intacto do holdout `2026`:
- **Campeão unificado V1 RS:** `gbdt_agaci` ([ADR-0012](../adr/0012-promocao-gbdt-agaci.md)), defaults `sus` ([ADR-0009](../adr/0009-capacidade-permanece-sus.md)) e `demand_mean` ([ADR-0010](../adr/0010-fallback-capacidade-permanece-demand-mean.md)), avaliação `2025` truncada em `semana <= 44` ([ADR-0011](../adr/0011-transicao-avaliacao-2025.md) Opção A).
- **Desafiante especializado aceito:** `ridge_monotone_agaci` (`H4`, `F51`) para `respiratorio` (`5/6` folds, `ΔR² 0,2238`, `0` violações).
- **Gargalo estrutural confirmado em UTI adulto:** sem indicador líder clínico pré-hospitalar de baixo atraso (e com SRAG, CNES `HB`, triângulo SIH e chuva futura esgotados), UTI adulto permanece um ***nowcast* calibrado (`ΔR² ≈ 0,075–0,077`)** com intervalos adaptativos válidos (`>= 80%`).
