# Feature 55 — Higienização Cirúrgica, Consolidação Norte, Calibração Conformal e Efeito Espelho: Sul, Norte e Metropolitana

> **Fronteira clínica e privacidade:** *Not for patient care or live clinical use.* Holdout **`2026` lacrado** (`zero_2026_verified = true`), avaliação `2025` truncada em `semana_epi <= 44` (`ADR-0011` Opção A) e conformidade **LGPD** zero PII e supressão `n < 5` (`ADR-0005` Opção B).

## 1. Escopo e Motivação

Foco exclusivo nas **3 super-regiões críticas** identificadas pela `F54` — **Sul (`2` regiões)**, **Norte (`6` regiões)** e **Metropolitana (`7` regiões)** (`15` das `30` regiões de saúde do RS = 50% do estado), corrigindo o excesso do Filtro C (preservando `R07 Vale dos Sinos`) e executando 4 experimentos controlados sobre `2019–2024` + validação prospectiva `2024` e `2025 <= 44` (`gbdt_agaci`, `seed = 42`).

---

## 2. Resultados Empíricos dos 4 Experimentos

### 2.1. Exp. 1 — Treino Global (`M0`) vs. Global Cirúrgico (`M1`) vs. Corredor (`M2`)

Avaliados sobre exatamente o mesmo conjunto de `10` regiões cirúrgicas de Sul, Norte e Metropolitana (fixado *ex-ante* em `<= 2017`):

| Regime (`n` treino) | 6-fold `2019–2024` MASE (`Δ`) | 6-fold `ΔR²` | `2024` MASE / `ΔR²` | `2025 ≤ 44` MASE / `ΔR²` | Decisão |
|---|---:|---:|---:|---:|---|
| **`M0` Global (`30`)** | 0,9611 (ref.) | 0,0433 | 1,0228 / 0,0086 | 0,9886 / 0,0742 | Baseline |
| **`M1` Global Cirúrgico (`23`)** | **0,9560** (`−0,52%`) | 0,0663 (`+0,0230`) | **1,0045** / **0,0318** | **0,9648** (`−2,41%`) / **0,0835** | `KEEP_GLOBAL_POOLING` *(melhor generalização prospectiva)* |
| **`M2` Corredor S+N+M (`10`)** | 0,9553 (`−0,59%`) | 0,1135 (`+0,0702`) | 1,0034 / 0,1300 | **1,0139** (`+2,56%`) / **0,0202** | `KEEP_GLOBAL_POOLING` *(overfit em 2025 ≤ 44)* |

### 2.2. Exp. 2 — Sub-Estratos Internos + Consolidação Espacial Conservativa na Norte (`R18+R19+R20 → R17`)

- **Sub-estratos internos (UTI adulto, `2019–2024`):**
  - **Metropolitana:** `Entorno Limpo` (`R04, R05, R07`, `n = 3`) atinge **`MASE_pooled = 0,9033`, `ΔR² = 0,2282`** (`>= 0,20`) vs. `Núcleo Saturado` (`R08, R10`: `1,0053`, `ΔR² = 0,0178`) e `Cadastro Degenerado` (`R06, R09`: `1,0181`).
  - **Sul:** `Pampa Estável` (`R22`) atinge `MASE_pooled = 0,9100`, `ΔR² = 0,1645` vs. `Polo Saturado` (`R21`: `1,0243`, `ΔR² = −0,0454`).
  - **Norte:** `Micro Intermitente` (`R19, R20`, `0,7` leitos/dia) tem `MASE_pooled = 1,0370` (`mase_median = 1,3890`).
- **Consolidação Espacial Conservativa na Norte (`R18+R19+R20 → R17 Planalto`):**
  - Preserva **100% da massa de leitos** (zero pacientes descartados) e **reduz o `MASE_pooled` da Macrorregião Norte em `6` de `6` anos consecutivos (`2019–2024`)**: `2019: −1,12%`, `2020: −1,73%`, `2021: −0,55%`, `2022: −2,12%`, `2023: −0,34%`, `2024: −2,42%` (`ΔR² 0,104 → 0,149`), com `0` violações monotônicas.

### 2.3. Exp. 3 — Calibração Conformal Causal por Macrorregião (Correção de Cobertura `< 80%`)

| Macrorregião | Fator causal mediano | Cobertura Antes | Cobertura Depois | Largura P10–90 (leitos/dia) |
|---|---:|---:|---:|---:|
| **Metropolitana** | `1,139×` | 76,5% | **80,9%** | `21,4 → 26,1` |
| **Sul** | `1,064×` | 78,4% | **82,7%** | `16,3 → 18,0` |
| **Norte** | `1,000×` | 86,4% | **86,4%** | `6,9 → 6,9` |

Todas as 3 super-regiões passam a operar **`>= 80%`** causalmente e com **`0` violações monotônicas**.

### 2.4. Exp. 4 — O Efeito Espelho (`UTI adulto` vs. `Clínico` vs. `Respiratório`)

Os três maiores polos terciários das super-regiões críticas **lideram em `clinico`** (`R17 Planalto`: `MASE 0,781 / ΔR² 0,408`; `R10 Capital/POA`: `MASE 0,862 / ΔR² 0,270`; `R21 Sul`: `MASE 0,856 / ΔR² 0,190`), confirmando que sua limitação em `uti_adulto` é exclusivamente censura pela oferta de leitos intensivos.

---

## 3. Artefatos e Reprodutibilidade

- **Especificação:** [spec/SPEC-f55-sul-norte-metro-focus.md](../../spec/SPEC-f55-sul-norte-metro-focus.md)
- **Módulo e Testes (*Prove-It* `C-09`):** [src/previsao_leitos/audit/focus_macroregions.py](../../src/previsao_leitos/audit/focus_macroregions.py) · [tests/unit/test_focus_macroregions.py](../../tests/unit/test_focus_macroregions.py)
- **Scripts:** [scripts/run_f55_sul_norte_metro.py](../../scripts/run_f55_sul_norte_metro.py) · [scripts/build_relatorio_f55.py](../../scripts/build_relatorio_f55.py)
- **Relatório PDF Editorial F55 (`9` págs., `8` figuras 300 DPI):** [docs/RELEASES/f55-sul-norte-metropolitana/Relatorio_F55_Sul_Norte_Metropolitana_RS.pdf](../RELEASES/f55-sul-norte-metropolitana/Relatorio_F55_Sul_Norte_Metropolitana_RS.pdf)
- **Artefatos numéricos e manifesto SHA-256:** `reports/runs/f55_sul_norte_metro/`
