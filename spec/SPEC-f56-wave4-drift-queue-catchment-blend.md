# Especificação V1 — Feature `F56` (Onda 4): Correção Causal de Deriva Online (`H9`), Física de Fila/Folga `CNES_EXIST` (`H10`), Conformal por Regime de Utilização (`H11`), Consolidação Funcional `W_ref` (`H12`) e Blend Convexo Cross-Família (`H13`)

- **Status:** `implemented` *(bateria experimental, testes `C-09`, relatório PDF editorial de 9 páginas e documentação científica concluídos em 2026-12-01; campeão `gbdt_agaci` preservado)*
- **Etapa / Feature:** Etapa 3 (Onda 4 de Modelagem e Física Hospitalar V1 RS → transferível V2 Brasil) — Feature `F56 — Wave 4 Pre-Registered Hypotheses (H9–H13)`
- **ADRs de Referência:** [ADR-0001](../docs/adr/0001-structural-monotonicity.md), [ADR-0003](../docs/adr/0003-causal-ex-ante-splits-and-calibration.md), [ADR-0005](../docs/adr/0005-data-layer-and-lgpd.md) (Opção B), [ADR-0009](../docs/adr/0009-capacidade-permanece-sus.md), [ADR-0010](../docs/adr/0010-fallback-capacidade-permanece-demand-mean.md), [ADR-0011](../docs/adr/0011-transicao-avaliacao-2025.md) (Opção A), [ADR-0012](../docs/adr/0012-promocao-gbdt-agaci.md)
- **Diretrizes Científicas e de Engenharia:** `TRIPOD+AI`, `PROBAST+AI`, `RECORD`, `CONSTRAINTS.md` (`C-01`–`C-09`), DAG acíclico de pacotes (`domain` folha estrita; zero ciclo `demand ↔ audit`; `C-07` *lazy-torch* preservado)

> **Fronteira Clínica e Governança Obrigatória:** Todos os modelos, simulações, relatórios e figuras gerados sob esta especificação destinam-se exclusivamente a **pesquisa e avaliação metodológica** (*"Not for patient care or live clinical use"*). O **holdout `2026` permanece 100% lacrado** (`zero_2026_verified = true`); `2025` é avaliado exclusivamente em modo provisório (`semana_epi <= 44`, `ADR-0011` Opção A); zero PII e supressão **LGPD (`n < 5`)** em todas as saídas publicadas (`ADR-0005` Opção B).

---

## 1. Motivação Empírica Consolidada (`F50`–`F55` + Sondagem Residual)

A consolidação de `v20_clean_baseline` (`F50`), Ondas 2–3 (`F51–F52`) e a trilogia diagnóstica regional (`F53–F55`), somada à auditoria exploratória sobre `8.454` região-semanas fora da amostra (`2019–2024`), isolou **cinco sinais reais ainda inexplorados** pelo campeão `gbdt_agaci`:

1. **Deriva de patamar em `P50` não corrigida online:** o erro observável na origem $t_0$ ($e_{t_0} = y_{t_0} - \hat{p}_{50, t_0 \mid t_0-2}$) apresenta autocorrelação de **`+0,275` em `uti_adulto`**, **`+0,283` em `uti_total`** e **`+0,307` em `clinico`** com o erro em $t_0 + 2$, porque `AgACI` atualiza apenas a largura `P10–P90` e mantém `P50` estático.
2. **Regime de *Overflow* (`> 105% CNES_SUS`) e folga suplementar `CNES_EXIST`:** nas `2.058` semanas (`24,3%`) em que `orig_util = (y_origin / 7) / cnes_uti_sus_leitos > 1,05`, `gbdt_agaci` perde da persistência (`MASE_pool = 1,0390` vs. `0,8593` em `< 70% SUS`) e sofre sub-cobertura severa (`75,4%`). Em **`66,4%` das semanas de *overflow* SUS**, a ocupação permanece limitada por `cnes_uti_exist_leitos` (leitos totais existentes).
3. **Giro hospitalar / Lei de Little (`adm / censo`):** a razão causal de entradas por estoque na origem (`uti_adulto_internacoes / (y_origin + 1)`) correlaciona **`+0,140`** com o resíduo não explicado de `gbdt_agaci` e hoje está ausente de `DYNAMIC_FEATURE_COLS`.
4. **Bacias funcionais de referência no grafo `W_ref` (`<= 2022`):** todas as micro-regiões (`< 5` leitos/dia ou `zero_cap_rate > 5%`) enviam **`57,4%` a `90,7%`** de suas diárias externas de UTI a um único polo terciário receptor (`R09→R10: 90,7%`, `R18→R17: 89,2%`, `R26→R23: 83,1%`, `R19→R17: 80,8%`, `R06→R10: 66,6%`, `R20→R17: 61,8%`, `R02→R01: 57,4%`), generalizando nacionalmente o ganho `6/6` obtido na Norte em `F55`.
5. **Diversidade funcional cross-família (`GBDT` + `Ridge Monotônico`):** combinar convexamente `gbdt_agaci` e `ridge_monotone_agaci` (`F51 H4`, `err_corr = 0,916`) preserva monotonicidade exata (`0` violações por convexidade) e reduziu preliminarmente o erro estadual em `uti_adulto` (`0,9531 → 0,9415`, `ΔR²: 0,0771 → 0,1000`) e `respiratorio` (`0,8718 / 0,8640 → 0,8608`).

---

## 2. Regras Inegociáveis de Desenho Experimental e Arquitetura

1. **Causalidade temporal estrita na origem $t_0$ (`h = 2` semanas):** para prever a semana-alvo $t = t_0 + 2$, nenhum modelo, rastreador online, *feature* ou calibrador conformal pode ler observações posteriores a $t_0$ (`target_week - 2`). Para qualquer estatística estrutural (`LOS`, `W_ref`, limiares de regime ou pesos de *blend*), o ajuste ocorre exclusivamente em `train_df` (`<= y − 2`) ou `cal_df` (`= y − 1`).
2. **Preservação integral de `ADR-0001`, `ADR-0009` e `ADR-0010`:**
   - Zero violações monotônicas em todas as *features* hidrológicas (`MONOTONE_POSITIVE_PREFIXES`); correções aditivas causais em `P50` ou pesos convexos $w \in [0, 1]$ não podem depender negativamente de variáveis hidrológicas.
   - O denominador canônico permanece `cnes_*_sus_leitos` (`ADR-0009`) com *fallback* `demand_mean` (`ADR-0010`).
3. **Integridade do DAG de pacotes (`test_architecture_invariants.py`):**
   - `domain` permanece folha estrita; `demand` jamais importa `audit`; `hydrology/__init__.py` permanece preguiçoso (`C-07`, sem carregar `torch`/`lightning` em `import previsao_leitos.hydrology.device`).
4. **Avaliação unificada e honesta:**
   - Régua primária: **6 folds completos (`2019–2024`)** sobre as **30 regiões de saúde do RS** (`seed = 42`), acompanhada obrigatoriamente da **7ª fold provisória (`2025 <= sem. 44`)**.
   - Todo experimento que falhar seu gate pré-registrado permanece fora do campeão (mantido apenas como candidato opt-in se útil) e é registrado integralmente em `docs/features/RESULTADOS-NEGATIVOS.md`.

---

## 3. Especificação Técnica das 5 Hipóteses (`H9`–`H13`)

### `H9` — Correção Online Causal de Deriva de Nível em `P50` (`OnlineDriftAgACIForecaster`)
- **Módulo:** `src/previsao_leitos/demand/wave4_models.py` (registrado em `demand/registry.py` como `gbdt_drift_agaci`, `online=True`).
- **Formulação matemática:**
  - Na semana-alvo $t$ (origem $t_0 = t - h$, com $h = 2$), o último resíduo observável da entidade $i$ é $e_{i, t_0} = y_{i, t_0} - \hat{p}_{50, i, t_0 \mid t_0 - h}$.
  - Define-se o estimador causal de deriva local por média móvel/EWMA sobre janela $W \in \{4, 8\}$ semanas até $t_0$:
    $$\bar{e}_{i, t_0} = \frac{1}{|J_{i, t_0}|} \sum_{u \in J_{i, t_0}} \left(y_{i, u} - \hat{p}_{50, i, u \mid u - h}\right), \quad J_{i, t_0} = \{u : t_0 - W + 1 \le u \le t_0\}$$
    (com $\bar{e}_{i, t_0} = 0$ quando $J_{i, t_0} = \emptyset$).
  - O parâmetro de encolhimento $\theta \in [0, 0.8]$ (e a escolha de $W$) é estimado **exclusivamente sobre `cal_df` (`ano_epi = y - 1`)** minimizando MAE (com regularização L2 para evitar *overshoot* em reversões).
  - Previsão corrigida: $\tilde{p}_{q, i, t} = \max(0, \hat{p}_{q, i, t} + \theta \bar{e}_{i, t_0})$ para $q \in \{10, 50, 90, 95\}$ seguida de `enforce_non_crossing_non_negative` e atualização `AgACI` estritamente causal (`lag >= h`).
  - **Invariância `ADR-0001`:** como $\bar{e}_{i, t_0}$ depende apenas de realizações passadas $\le t_0$ e é constante em relação às perturbações hidrológicas da origem atual, $\partial \tilde{p}_{50} / \partial x_{\text{hidro}} = \partial \hat{p}_{50} / \partial x_{\text{hidro}} \ge 0$ (`0` violações garantidas).
- **Gate de aceitação `H9`:** reduzir `MASE_pooled` mediano (6 folds) em `<= −2,0%` **e** elevar `ΔR²` em `>= +0,02` em ao menos um alvo principal (`clinico` ou `uti_adulto`), com cobertura `>= 80,0%`, `0` violações monotônicas e sem degradar `MASE_pooled` em `2025 <= 44` em mais de `+0,5%`.

---

### `H10` — Desequilíbrio de Fila de Little + Folga Suplementar `CNES_EXIST`
- **Módulo:** função pura causal `attach_queue_and_headroom_features(...)` em `src/previsao_leitos/demand/wave4_models.py` (ou `demand/modeling.py` via flag opt-in `queue_headroom_features: bool = False`, sem alterar o default do campeão antes do veredito).
- **Features estritamente causais na origem $t_0$ (calculadas sem tocar o denominador `capacidade_sem`):**
  1. `origin_turnover_ratio`: $\text{adm}_{i, t_0} / (y_{i, t_0} + 1,0)$ (taxa semanal de renovação de leitos na origem);
  2. `little_queue_imbalance`: $(\text{adm}_{i, t_0} \cdot \widehat{\text{LOS}}_{i, \le \text{train}} - y_{i, t_0}) / (\text{cap\_sem}_{i, t_0} + 1,0)$, onde $\widehat{\text{LOS}}_{i, \le \text{train}} = \sum_{t \le \text{train}} y_{i,t} / \max(1, \sum_{t \le \text{train}} \text{adm}_{i,t})$ é congelado exclusivamente em `train_df` (`<= y − 2`);
  3. `origin_sus_utilization`: $(y_{i, t_0} / s_{\text{alvo}}) / \max(1,0, \text{cnes\_sus}_{i, t_0})$ ($s_{\text{alvo}} = 7$ para diárias semanais);
  4. `supplementary_cnes_headroom`: $\max(0, \text{cnes\_exist}_{i, t_0} - y_{i, t_0} / 7,0) / \max(1,0, \text{cnes\_sus}_{i, t_0})$ (aplicável a `uti_adulto` e `uti_total`; `0,0` quando `cnes_exist` não se aplica).
- **Ablação obrigatória (4 braços):** `Base (M0)` vs. `+Little (1,2)` vs. `+Headroom (3,4)` vs. `+Ambos (1..4)` em `uti_adulto`, `uti_total`, `clinico` e `respiratorio`, auditando também o recorte condicional *Overflow* (`origin_sus_utilization > 1,05`) e o sensor `G1` (VIF).
- **Gate de aceitação `H10`:** `MASE_pooled <= −2,0%` **e** `ΔR² >= +0,02` globalmente em `uti_adulto`/`uti_total` (ou redução `>= −3,0%` de `MASE_pooled` no estrato *Overflow* sem piorar `< 90% SUS`), cobertura `>= 80%` e `0` violações monotônicas.

---

### `H11` — Calibração Conformal Mondrian por Regime de Utilização *Ex-Ante* (`UtilMondrianAgACICalibrator`)
- **Módulo:** `src/previsao_leitos/demand/wave4_models.py` (candidato `gbdt_util_mondrian`, `online=True`).
- **Mecanismo (independente de nomes geográficos, 100% compatível com V2 Brasil):**
  - Particiona cada linha na origem $t_0$ em 3 estratos universais de utilização SUS *ex-ante*:
    - `low`: `origin_sus_utilization < 0,70`;
    - `nominal`: `0,70 <= origin_sus_utilization <= 1,05`;
    - `overflow`: `origin_sus_utilization > 1,05`.
  - Estima fatores multiplicativos conformais causais por estrato sobre os resíduos de `cal_df` (`ano_epi = y - 1`, com *shrinkage* hierárquico para o quantil global quando $n_g < 30$) combinados à adaptação online `AgACI` respeitando `lag >= h`, preservando `P50` idêntico e `0 <= P10 <= P50 <= P90 <= P95`.
- **Gate de aceitação `H11`:** cobertura empírica mediana `>= 79,5%` em **todos os 3 estratos de utilização** e `>= 80,0%` no agregado estadual (corrigindo `76,5%` em `low` e `75,4%` em `overflow`), com aumento da largura média `P10–P90 <= +15%` frente a `gbdt_agaci`, melhora ou neutralidade no *Winkler Score* (`alpha = 0,20`) e `0` violações monotônicas.

---

### `H12` — Consolidação Funcional Automática via Grafo `W_ref` (`CatchmentGraphConsolidator`)
- **Módulo:** `src/previsao_leitos/audit/catchment_consolidation.py` (exportado em `audit/__init__.py`).
- **Regra determinística *ex-ante* e nacionalmente escalável (zero seleção manual):**
  1. Em `train_df` (`ano_epi <= train_end_year`), identifica regiões com cadastro frágil ou volume sub-limiar no alvo (`zero_cap_rate > 5%` ou `volume_beds < 5,0` leitos/dia).
  2. No grafo externo `W_ref` restrito à janela `<= train_end_year`, calcula para cada região frágil $u$ a participação $\pi_{u \to v}$ de diárias externas enviadas a cada polo receptor elegível $v \neq u$.
  3. Se $\max_v \pi_{u \to v} \ge 0,55$ (dominância funcional majoritária), consolida $u \to v^*$ somando todas as colunas extensivas (internações, diárias, capacidade CNES) e verificando conservação exata de massa (`max_abs_diff == 0,0`).
- **Avaliação:** compara na mesma massa estadual total (100% dos pacientes SUS do RS) o backtest `2019–2024` + `2025 <= 44` na malha funcional `W_ref` (congelada em `<= 2017`) contra a malha administrativa bruta de 30 regiões, reportando ganho por Macrorregião e no agregado estadual (como trilha complementar à régua administrativa oficial de 30 regiões).
- **Gate de aceitação `H12` (como visão funcional recomendada para V1.x / V2 Brasil):** vencer em `>= 5/6` folds (`2019–2024`) **e** em `2025 <= 44` no `MASE_pooled` estadual com `max_abs_diff == 0,0` e `0` violações monotônicas.

---

### `H13` — Blend Convexo Cross-Família Monotônico (`ConvexMonotonicBlendForecaster`)
- **Módulo:** `src/previsao_leitos/demand/wave4_models.py` (candidato `convex_gbdt_ridge_agaci`, `online=True`).
- **Mecanismo:**
  - Ajusta em `train_df` (`<= y − 2`) dois membros de famílias estruturalmente distintas, ambos com `0` violações monotônicas (`ADR-0001`):
    1. `QuantileGBDTForecaster` (árvores não-lineares *location-scale*);
    2. `ConstrainedMonotonicRidgeForecaster` (`L-BFGS-B` linear convexo com cotas `>= 0` sobre `MONOTONE_POSITIVE_PREFIXES`).
  - Otimiza o peso convexo $w \in [0, 1]$ **exclusivamente em `cal_df` (`ano_epi = y - 1`)** minimizando o MAE de $w \hat{p}_{50}^{\text{GBDT}} + (1 - w) \hat{p}_{50}^{\text{Ridge}}$ (em grade fina de `0,00` a `1,00`, passo `0,05`), acoplado a `AgACIConformalCalibrator` sobre os resíduos do *blend* em `cal_df`.
  - **Garantia matemática `ADR-0001`:** combinação convexa ($w \ge 0, 1 - w \ge 0$) de funções monotonicamente não-decrescentes é exatamente não-decrescente (`0` violações).
- **Gate de aceitação `H13`:** superar `gbdt_agaci` na catraca formal (`MASE_pooled <= −2,0%` **ou** [`MASE_pooled <= −1,0%` **e** `ΔR² >= +0,02` com `>= 5/6` vitórias de fold]), cobertura `>= 80,0%`, `0` violações monotônicas e sem regressão material em `2025 <= 44`.

---

### Etapa Integradora Condicional — Combinação dos Vencedores (`Wave4SynthesizedCandidate`)
- Apenas as hipóteses individualmente aprovadas em seus gates entre `{H9, H10, H11, H13}` são combinadas em um único teste ablativo adicional (`wave4_combined`) para verificar se seus ganhos são aditivos ou redundantes na régua oficial de 30 regiões (`2019–2024` + `2025 <= 44`). Se nenhuma vencer, esta etapa registra `SKIPPED_NO_INDIVIDUAL_WINNER` sem forçar modelo composto.

---

## 4. Testes *Prove-It* (`C-09`) e Entregáveis Obrigatórios

1. **Testes Unitários e *Prove-It* (`tests/unit/test_wave4_h9_h13.py`):**
   - `C-09` `H9`: perturbar `target_y` em $t > t_0$ não altera `pred_p50` na semana $t_0 + 2$; perturbar variáveis hidrológicas para cima nunca reduz `pred_p50` (`0` violações).
   - `C-09` `H10`: perturbar `ano_epi > train_end_year` não altera $\widehat{\text{LOS}}_{i, \le \text{train}}$; denominador `capacidade_sem` permanece idêntico a `ADR-0009`.
   - `C-09` `H11`: calibração Mondrian usa apenas `cal_df` e histórico `<= t_0`, mantendo `0 <= P10 <= P50 <= P90 <= P95`.
   - `C-09` `H12`: `CatchmentGraphConsolidator` bloqueia `>= 2026`, depende apenas de `<= train_end_year` e conserva 100% da massa estadual (`max_abs_diff == 0.0`).
   - `C-09` `H13`: $w \in [0, 1]$ depende apenas de `cal_df` e preserva `0` violações monotônicas.
2. **Execução e Artefatos (`scripts/run_f56_wave4.py` → `reports/runs/f56_wave4/`):**
   - `h9_drift_folds.csv`, `h10_queue_headroom_ablation.csv`, `h11_util_mondrian_coverage.csv`, `h12_wref_catchment_consolidation.csv`, `h13_convex_blend_folds.csv`, `wave4_decisions.json`, `prospective_2025_w44.csv` e `run_manifest.json` (com hashes SHA-256 e `zero_2026_verified: true`).
3. **Relatório PDF Editorial Completo (`scripts/build_relatorio_f56.py`):**
   - `docs/RELEASES/f56-onda4-hipoteses/Relatorio_F56_Onda4_Hipoteses_H9_H13_RS.pdf` (e espelho em `~/Downloads/`), seguindo `docs/guides/padrao-relatorio-tecnico-pdf.md` (capa + 6 capítulos, >= 8 figuras 300 DPI Okabe-Ito, simulações em leitos/dia, zero Markdown/LaTeX cru, rodapé contínuo com aviso clínico).
4. **Documentação e Governança:**
   - `docs/features/56-onda4-hipoteses-h9-h13.md`, `docs/RELEASES/f56-onda4-hipoteses/README.md`, atualização de `docs/PROGRESSO.md`, `CHANGELOG.md` e registro transparente de todas as hipóteses rejeitadas em `docs/features/RESULTADOS-NEGATIVOS.md`.
