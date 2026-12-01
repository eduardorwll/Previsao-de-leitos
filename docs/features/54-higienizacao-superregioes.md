# Feature 54 — Higienização Estrutural por Macrorregião de Saúde (7 Super-Regiões RS) e Análise *Leave-Region-Out*

> **Fronteira clínica e privacidade:** *Not for patient care or live clinical use.* Holdout **`2026` lacrado** (`zero_2026_verified = true`), avaliação `2025` truncada em `semana_epi <= 44` (`ADR-0011` Opção A) e conformidade **LGPD** com zero PII e supressão `n < 5` (`ADR-0005` Opção B).

## 1. Motivação e Separação Anti-Viés

A Feature `F54` investiga o desempenho degradado de super-regiões específicas (**7 Macrorregiões de Saúde oficiais da SES-RS**: Centro-Oeste, Metropolitana, Missioneira, Norte, Serra, Sul e Vales) e quantifica exatamente o que acontece ao retirar regiões com defeitos estruturais — sem incorrer em *cherry-picking* pós-hoc (`PROBAST+AI` Domínio 1):

1. **Braço A — Higienização *Ex-Ante* (Filtros A, B e C sobre `ano_epi <= y − 2`):**
   - **Filtro A (Cadastro CNES frágil / baixo volume / intermitência):** `zero_cap_rate > 0%` OU `volume_beds < 5,0` leitos/dia OU `demand_cv > 1,5`.
   - **Filtro B (Polo terciário saturado sem fila regulada aberta):** `has_hu == True` E `volume_beds >= 40,0` leitos/dia em `uti_adulto`.
   - **Filtro C (Quebra estrutural / anomalia cadastral):** `g3_viol_rate >= 5,0%` OU salto administrativo CNES `> 2,0×` YoY.
   - Avaliado em dois modos: **Avaliação-only** (modelo global treinado nas 30 regiões) vs. **Re-treino Higienizado** (`gbdt_agaci`, `seed = 42`, 6 folds `2019–2024` + verificação prospectiva `2024` e `2025 <= 44`).
2. **Braço B — Diagnóstico de Influência *Leave-Region-Out* (LRO):** quantifica o impacto exato da retirada isolada de cada região sobre sua Macrorregião e sobre o estado.

---

## 2. Principais Resultados Empíricos (`2019–2024`, `gbdt_agaci`)

### 2.1. Antes vs. Depois por Macrorregião (UTI Adulto · `clean_abc` · Avaliação-only)

| Macrorregião (RS) | Regiões (Antes → Depois) | `MASE_pool` Antes | `MASE_pool` Depois | Δ MASE | `ΔR²` Antes | `ΔR²` Depois |
|---|---:|---:|---:|---:|---:|---:|
| **Metropolitana** | `7 → 2` | 0,9787 | **0,8794** | **−10,15%** | 0,1401 | **0,2536** |
| **Sul** | `2 → 1` | 0,9881 | **0,9100** | **−7,90%** | 0,1144 | **0,1645** |
| **Norte** | `5 → 2` | 0,9833 | 0,9705 | −1,30% | 0,1216 | 0,1107 |
| **Centro-Oeste** | `3 → 2` | 0,9816 | 1,0087 | +2,75% | 0,1583 | 0,0526 |
| **Serra** | `4 → 3` | 0,9550 | 0,9834 | +2,98% | 0,1892 | 0,0804 |
| **Vales** | `4 → 4` | 0,9589 | 0,9718 | +1,34% | 0,1648 | 0,1595 |
| **Missioneira** | `4 → 4` | 0,9642 | 0,9664 | +0,23% | 0,0852 | 0,1313 |
| **RS (Total Estadual)** | `29 → 18` | 0,9745 | **0,9603** | **−1,45%** | 0,1413 | **0,1648** |

### 2.2. Maiores Influências *Leave-Region-Out* (Braço B)
- **UTI adulto:** `R21 Sul` puxa a Macro **Sul** em **`−7,90%`** (`0,9881 → 0,9100`); `R10 Capital e Vale do Gravataí` puxa a **Metropolitana** em **`−2,27%`** (`0,9787 → 0,9565`) e o **estado inteiro** em **`−0,77%`**; `R01 Verdes Campos` (`−1,87%` Centro-Oeste), `R23 Caxias` (`−1,83%` Serra) e `R17 Planalto` (`−1,80%` Norte).
- **Clínico:** `R03 Fronteira Oeste` (`−3,16%` Centro-Oeste), `R23 Caxias` (`−3,08%` Serra), `R16 Alto Uruguai` (`−1,89%` Norte) e `R28 Vinte e Oito` (`−1,74%` Vales).

### 2.3. Avaliação-Only vs. Re-Treino Higienizado (`2019–2024` + Prospectivo `2024`/`2025 ≤ 44`)

| Alvo | Cenário (`n`) | Aval.-only MASE | Re-treino MASE | Δ MASE | ΔR² (Aval → Ret) | Cov. | Decisão |
|---|---|---:|---:|---:|---:|---:|---|
| **UTI adulto** | **Sem Filtro A (`n = 22`)** | 0,9509 | **0,9370** | **−1,46%** | 0,0730 → 0,0783 (+0,0053) | 82,0% | `KEEP_GLOBAL_POOLING` |
| **UTI adulto** | Sem Filtro B (`n = 22`) | 0,9223 | 0,9356 | **+1,45%** | 0,1494 → 0,1122 (−0,0372) | 81,7% | `KEEP_GLOBAL_POOLING` |
| **UTI adulto** | Higienizado A+B+C (`n = 18`) | 0,9207 | 0,9322 | **+1,25%** | 0,1443 → 0,1130 (−0,0313) | 80,8% | `KEEP_GLOBAL_POOLING` |
| **Respiratório** | Sem Filtro A / A+B+C (`n = 3`) | 0,9298 | 0,9526 | **+2,45%** | 0,1274 → 0,0899 (−0,0375) | 80,9% | `KEEP_GLOBAL_POOLING` |

**Descoberta científica central:**
- **Remover cadastro frágil (`Filtro A`) ajuda o re-treino** de forma consistente em `2019–2024` (`−1,46%`), `2024` (`1,0028 → 0,9886`, `ΔR² +0,0123`) e `2025 <= 44` (`0,9792 → 0,9707`, `ΔR² +0,0041`).
- **Remover polos terciários grandes (`Filtro B`) do treinamento PIORA o modelo** (`+1,45%` MASE, `ΔR² −0,0372`, e `−0,0534` em `2025 <= 44`): polos saturados são ruins de *prever* (censura pela oferta), mas carregam massa estatística sazonal valiosa para o *treinamento* global.

---

## 3. Artefatos e Reprodutibilidade

- **Especificação:** [spec/SPEC-f54-macroregion-hygiene-sensitivity.md](../../spec/SPEC-f54-macroregion-hygiene-sensitivity.md)
- **Módulo e Testes (*Prove-It* `C-09`):** [src/previsao_leitos/audit/macroregion_hygiene.py](../../src/previsao_leitos/audit/macroregion_hygiene.py) · [tests/unit/test_macroregion_hygiene.py](../../tests/unit/test_macroregion_hygiene.py)
- **Scripts:** [scripts/run_f54_macroregion_hygiene.py](../../scripts/run_f54_macroregion_hygiene.py) · [scripts/build_relatorio_f54.py](../../scripts/build_relatorio_f54.py)
- **Relatório PDF Editorial F54 (`10` págs., `8` figuras 300 DPI):** [docs/RELEASES/f54-higienizacao-superregioes/Relatorio_F54_Higienizacao_Superregioes_RS.pdf](../RELEASES/f54-higienizacao-superregioes/Relatorio_F54_Higienizacao_Superregioes_RS.pdf)
- **Artefatos numéricos e manifesto SHA-256:** `reports/runs/f54_macroregion_hygiene/`
