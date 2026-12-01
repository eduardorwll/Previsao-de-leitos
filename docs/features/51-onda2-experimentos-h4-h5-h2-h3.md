# F51 — Onda 2: Experimentos Pré-Registrados (`H4`, `H5`, `H2` e `H3`)

> **Status:** ✅ Concluída (`1` desafiante especializado aceito · `3` hipóteses rejeitadas com evidência) | **Baseline:** `v20_clean_baseline` | **Holdout:** `2026` lacrado (`2025` provisório `<= sem. 44`) | **Fronteira:** *Not for patient care or live clinical use.*

## 1. Objetivo e Protocolo Pré-Registrado

Após o saneamento completo da Onda 1 (`v20_clean_baseline`, `F48–F50`), a Onda 2 avaliou sequencialmente **quatro hipóteses pré-registradas** sobre a régua limpa (`2019–2024` primária de 6 folds + `2025 <= 44` provisório como 7ª fold diagnóstica, `seed = 42`, zero leitura de `2026`):

1. **`H4` (`ridge_monotone_agaci`):** Ridge em delta-ocupação com restrição exata de monotonicidade hidrológica (`scipy.optimize.minimize(..., method="L-BFGS-B", bounds=...)` com `bounds >= 0` em todas as features hidrológicas e projeção pós-otimização) + intervalos conformais adaptativos `AgACI`.
2. **`H5` (`bocpd_stacked_agaci`):** empilhamento causal com detector online de mudança de regime (`CUSUM`/`EWMA` estritamente sobre inovações passadas de `y_origin <= t₀`, limiar congelado em `cal_df`) + `AgACI`.
3. **`H2` (`OnsetSurgeDetector`):** correção do alvo `argmax` pós-pico de `F40` para detecção real de *onset* (região calma em `t₀` entrando em surto `>= 1,15 × roll12` em `t+1..t+3`), avaliado tanto em leitos ocupados/dia quanto no rótulo externo de onda viral SRAG (`B19`/`D11`).
4. **`H3` (SRAG não-UTI *vintage*):** re-piloto de features SIVEP-Gripe não-UTI estritamente *vintage* (`DT_DIGITA <= fim(t₀)`, sem vazamento de revisão futura e com supressão LGPD `n < 5`) diretamente na régua oficial (`2021–2024` + `2025 <= 44`).

**Regra de decisão:** critérios pré-registrados são congelados antes da execução; não há promoção global sem ganho uniforme sem regressão; candidatos que falham o gate estrito são registrados em [RESULTADOS-NEGATIVOS.md](RESULTADOS-NEGATIVOS.md).

---

## 2. `H4` — `ConstrainedMonotonicRidgeForecaster` + `AgACI` (`ridge_monotone_agaci`)

- **Implementação:** [wave2_models.py](../../src/previsao_leitos/demand/wave2_models.py), registrado como `ridge_monotone_agaci` em [registry.py](../../src/previsao_leitos/demand/registry.py) e testado em [test_wave2_h4_h5.py](../../tests/unit/test_wave2_h4_h5.py).
- **Artefatos:** `reports/runs/wave2_h4_h5/backtest_folds.csv` e `backtest_summary.csv`.
- **Critério pré-registrado (`respiratorio`, 6 folds `2019–2024`):** superar `gbdt_agaci` em `MASE_pooled`, `ΔR² >= +0,02`, cobertura `>= 0,80`, `0` violações monotônicas e regressão máxima por fold `<= +1,0%`.

### Resultados observados (6 folds `2019–2024` e diagnóstico `2025 <= 44`)

| Alvo | Modelo | `MASE_macro` (6f) | `MASE_pooled` (6f) | `MASE_worst` (6f) | Cobertura (6f) | `ΔR²` (6f) | `sign_hit` (6f) | Fase `peak_abs` (6f) | `xcorr_lag` (6f) | `event_mae` (6f) | Violações | `2025 <= 44` (`MASE_pool` / `ΔR²`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`respiratorio`** | **`ridge_monotone_agaci`** | **`0,8649`** | **`0,8640`** | **`0,8832`** | **`0,8048`** | **`0,2238`** | `0,6817` | **`5,50`** | `2,00` | **`13,21`** | **`0`** | **`0,8511` / `0,2772`** |
| `respiratorio` | `gbdt_agaci` (campeão) | `0,8662` | `0,8718` | `0,8946` | `0,8080` | `0,1899` | `0,6928` | `6,40` | `2,00` | `14,15` | `0` | `0,8650` / `0,2346` |
| `respiratorio` | `ridge_pooled` (legado) | `0,8658` | `0,8653` | `0,8841` | `0,7628` | `0,2208` | `0,6789` | `5,58` | `2,00` | `13,16` | `1.494` | `0,8513` / `0,2758` |
| `uti_adulto` | `ridge_monotone_agaci` | `0,9558` | `0,9678` | `1,1770` | `0,7952` | `0,0642` | `0,6179` | `5,50` | `2,00` | `41,40` | `0` | `0,9608` / `0,0847` |
| `uti_adulto` | `gbdt_agaci` (campeão) | `0,9486` | `0,9531` | `1,0752` | `0,8179` | `0,0771` | `0,6232` | `4,63` | `2,00` | `42,82` | `0` | `0,9715` / `0,0747` |
| `clinico` | `ridge_monotone_agaci` | `0,9745` | `0,9804` | `1,0660` | `0,8375` | `-0,0121` | `0,6280` | `5,18` | `1,93` | `153,41` | `0` | `1,0215` / `-0,0358` |
| `clinico` | `gbdt_agaci` (campeão) | `0,9273` | `0,9062` | `1,0200` | `0,8266` | `0,2250` | `0,6528` | `4,85` | `2,00` | `136,53` | `0` | `1,0018` / `-0,0216` |

- **Comparação fold a fold em `respiratorio` (`2019–2024`):** `ridge_monotone_agaci` vence `gbdt_agaci` em **`5/6` folds**, com regressão máxima de **`+0,52%`** (`<= +1,0%`), eleva **`ΔR²` em `+0,0339`** (`0,1899 → 0,2238`, cruzando o piso `0,20`), reduz o erro de pico em **`-0,90` semana** (`6,40 → 5,50`; em 7 folds `4,83` vs. `6,40`) e `event_mae` em **`-6,6%`** (`14,15 → 13,21`), eliminando **100% das `1.494` violações monotônicas** de `ridge_pooled` (`2.800` em 7 folds) e corrigindo sua subcobertura (`76,3% → 80,5%`).
- **Veredito `H4`:** **✅ ACEITO como desafiante especializado em `respiratorio`** (`--models ridge_monotone_agaci`). **Não promovido como campeão global** por perder para `gbdt_agaci` em `uti_adulto` (`wins = 2/6`, `max_reg = +11,99%`) e `clinico` (`wins = 0/6`, `max_reg = +9,96%`). `gbdt_agaci` permanece campeão unificado ([ADR-0012](../adr/0012-promocao-gbdt-agaci.md)).

---

## 3. `H5` — `ChangePointStackedAgaciForecaster` (`bocpd_stacked_agaci`)

- **Implementação:** [wave2_models.py](../../src/previsao_leitos/demand/wave2_models.py), registrado como `bocpd_stacked_agaci` em [registry.py](../../src/previsao_leitos/demand/registry.py) com teste *Prove-It* (`C-09`) de invariância a perturbações futuras em [test_wave2_h4_h5.py](../../tests/unit/test_wave2_h4_h5.py).
- **Artefatos:** `reports/runs/wave2_h4_h5/backtest_folds.csv`.
- **Critério pré-registrado (`clinico` / `uti_adulto`, 6 folds `2019–2024`):** reduzir `MASE_worst >= 2%`, atingir `ΔR² >= 0,25` em `clinico`, manter cobertura `>= 0,80`, `0` violações e regressão máxima por fold `<= +1,0%`.

### Resultados observados (6 folds `2019–2024` e diagnóstico `2025 <= 44`)

| Alvo | Modelo | `MASE_macro` (6f) | `MASE_pooled` (6f) | `MASE_worst` (6f) | Cobertura (6f) | `ΔR²` (6f) | Fase `peak_abs` (6f) | `max_reg` (6f) | Violações | `2025 <= 44` (`MASE_pool` / `ΔR²`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `clinico` | `bocpd_stacked_agaci` | `0,9144` | `0,8949` | **`0,9962`** (`-2,34%`) | `0,8266` | **`0,2384`** (`< 0,25`) | `4,00` | `+0,58%` | `0` | `0,9896` / `-0,0284` |
| `clinico` | `stacked_delta_agaci` (limpo M7) | `0,9134` | `0,8952` | `0,9562` | `0,8266` | `0,2419` | `4,12` | `+0,44%` | `0` | `0,9762` / `+0,0017` |
| `clinico` | `gbdt_agaci` (campeão) | `0,9273` | `0,9062` | `1,0200` | `0,8266` | `0,2250` | `4,85` | — | `0` | `1,0018` / `-0,0216` |
| `uti_adulto` | `bocpd_stacked_agaci` | `0,9456` | `0,9518` | `1,0752` (`0,00%`) | `0,8179` | `0,0764` | `4,60` | `+0,14%` | `0` | `0,9675` / `0,0775` |
| `uti_adulto` | `gbdt_agaci` (campeão) | `0,9486` | `0,9531` | `1,0752` | `0,8179` | `0,0771` | `4,63` | — | `0` | `0,9715` / `0,0747` |

- **Diagnóstico:** em `clinico`, o detector causal reduz `MASE_worst` abaixo de `1,00` (`1,0200 → 0,9962`, `-2,34%`), melhora `MASE_pooled` (`-1,25%`), melhora fase (`4,85 → 4,00` sem.) e respeita `max_reg = +0,58% <= +1,0%` com `0` violações. Contudo, **`ΔR² = 0,2384` falha o gate pré-registrado (`>= 0,25`) por `0,0116`**, e em `uti_adulto` não reduz `MASE_worst` (`1,0752` em 2020 porque a calibração 2019 pré-pandêmica seleciona `w_max = 0`).
- **Veredito `H5`:** **❌ REJEITADO para promoção por margem mínima** (disciplina de pré-registro preservada; registrado em [RESULTADOS-NEGATIVOS.md](RESULTADOS-NEGATIVOS.md) e mantido apenas como candidato opt-in `--models bocpd_stacked_agaci`).

---

## 4. `H2` — `OnsetSurgeDetector` (Onset Causal + Rótulo SRAG `B19`/`D11`)

- **Implementação:** [onset_detector.py](../../src/previsao_leitos/demand/onset_detector.py), com testes unitários e de não-vazamento em [test_wave2_h2_h3.py](../../tests/unit/test_wave2_h2_h3.py).
- **Artefatos:** `reports/runs/wave2_h2_onset/{h2a_uti_base,h2b_uti_srag,h2c_resp_srag,h2d_srag_wave_b19}.csv` e `h2_summary.json`.
- **Definição corrigida de *onset*:** região fora de surto em `t₀` (`y₀ < 1,05 × roll12`, `roll12 >= 1,0` leito/dia; `>= 5,0` casos/sem. em `B19`) que cruza `>= 1,15 × roll12` em `t+1..t+3`. Elimina o defeito pós-pico (`argmax`) de `F40` e bloqueia estritamente qualquer coluna `*_final` na matriz de features `X`.
- **Critério pré-registrado:** `PR-AUC > prevalência` em `>= 4/6` folds, `Recall@lead>=2 >= 0,45` com `Precisão >= 0,60`, `Lead mediano >= 2,0` sem. **Critério de parada:** `Recall@lead>=2 < 0,35` em UTI.

### Resultados observados (medianas entre folds causais)

| Cenário | Folds | `PR-AUC > prev` | Prevalência | `PR-AUC` | Precisão | Recall | `Recall@lead>=2` | Lead mediano (sem.) | `FAR` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`h2a_uti_base`** (`uti_leitos_dia`, base) | `6` (`2019–2024`) | `6/6` | `0,1209` | `0,3829` | `0,4544` | `0,1173` | **`0,1092`** (`< 0,35`) | `2,0` | `0,0180` |
| **`h2b_uti_srag`** (`uti_leitos_dia`, `+SRAG`) | `4` (`2021–2024`) | `4/4` | `0,1155` | `0,2968` | `0,1250` | `0,0029` | **`0,0000`** | `1,0` | `0,0020` |
| **`h2c_resp_srag`** (`resp_leitos_dia`, `+SRAG`) | `4` (`2021–2024`) | `4/4` | `0,2649` | `0,6057` | `0,5809` | `0,4427` | `0,3722` | `1,5` | `0,1025` |
| **`h2d_srag_wave_b19`** (`srag_non_uti_final`, sem `*_final` em `X`) | `4` (`2021–2024`) | `1/4` | `0,1652` | `0,1458` | `0,1496` | `0,0689` | `0,0621` | `2,0` | `0,0593` |

- **Veredito `H2`:** **❌ REJEITADO (disparou critério de parada em UTI: `Recall@lead>=2 = 0,1092 < 0,35`, `Precisão = 0,4544 < 0,60`).** Ao corrigir o bug pós-pico de `F40`, a discriminação de ranking ainda supera a prevalência em `6/6` folds (`3,17×`), porém o *recall* antecipado em UTI cai para `~11%`, e incluir SRAG vintage degrada UTI (`Recall@lead>=2 = 0,00%`). Em respiratório o sinal é moderado (`PR-AUC = 0,6057`, `Recall = 0,4427`), mas abaixo da meta pré-registrada (`Prec >= 0,60`, `Rec@lead>=2 >= 0,45`, `Lead >= 2,0`).

---

## 5. `H3` — Re-Piloto SRAG Não-UTI com Corte *Vintage* (`DT_DIGITA <= t₀`)

- **Implementação:** `attach_srag_non_uti_vintage_features` ([onset_detector.py](../../src/previsao_leitos/demand/onset_detector.py)) acoplada via parâmetro opt-in `srag_non_uti_vintage=False` em [modeling.py](../../src/previsao_leitos/demand/modeling.py) e [backtest.py](../../src/previsao_leitos/audit/backtest.py).
- **Artefatos:** `reports/runs/wave2_h3_srag_vintage/{h3_summary.json,h3_per_fold.csv}`.
- **Critério pré-registrado (`2021–2024`):** `ΔR² >= +0,04` (ou cruzar `0,20/0,25`), `MASE_pooled` melhor em `>= 3/4` folds com `max_reg <= +1,0%`, cobertura `>= 0,80`, `0` violações. **Critério de parada:** `ΔR² < +0,02` ou redução em `xcorr_lag < 0,5` sem.

### Resultados observados (`2021–2024` e diagnóstico `2025 <= 44`)

| Alvo | Modelo | `MASE_pooled` (`base → +SRAG`) | `ΔR²` (`base → +SRAG`) | Ganho `ΔR²` | `xcorr_lag` | Vitórias (`2021–24`) | `max_reg` | `2025 <= 44` (`ΔR² base → +SRAG`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `uti_adulto` | `gbdt_agaci` | `0,9531 → 0,9829` | `0,0771 → 0,0524` | **`-0,0247`** | `2,00 → 2,00` | `1/4` | `+7,28%` | `0,0747 → 0,0633` (`-0,0114`) |
| `uti_adulto` | `ridge_monotone_agaci` | `0,9678 → 0,9833` | `0,0642 → 0,0529` | **`-0,0113`** | `2,00 → 2,00` | `1/4` | `+76,06%` | `0,0847 → 0,0501` (`-0,0346`) |
| `respiratorio` | `gbdt_agaci` | `0,8782 → 0,8740` | `0,1766 → 0,1898` | **`+0,0132`** (`< +0,02`) | `2,00 → 2,00` | `2/4` | `+0,96%` | `0,2346 → 0,2434` (`+0,0088`) |
| `respiratorio` | `ridge_monotone_agaci` | `0,8659 → 0,8807` | `0,2238 → 0,1983` | **`-0,0255`** | `2,00 → 2,00` | `0/4` | `+31,20%` | `0,2772 → 0,2809` (`+0,0038`) |

- **Veredito `H3`:** **❌ REJEITADO (trilha SRAG/SIVEP como feature de demanda encerrada).** Sob corte estritamente *vintage* (`DT_DIGITA <= t₀`), o atraso real de digitação (mediana `9,0` dias, p90 `22,0` dias) elimina qualquer ganho em UTI (`-0,025` em `ΔR²`) e produz ganho abaixo do critério de parada em respiratório (`+0,013 < +0,02`, `0,0` semana em `xcorr_lag`, `wins = 2/4`). A flag permanece `False` por padrão e não é exposta na CLI operacional.

---

## 6. Reprodutibilidade

- **H4 & H5:** `uv run --no-sync previsao-leitos backtest --folds 2019-2025 --eval-max-week 44 --models persistencia,gbdt_agaci,ridge_pooled,stacked_delta_agaci,ridge_monotone_agaci,bocpd_stacked_agaci --targets uti_adulto,clinico,respiratorio --seed 42 --no-report --run-id wave2_h4_h5`
- **H2 & H3:** artefatos gravados em `reports/runs/wave2_h2_onset/` e `reports/runs/wave2_h3_srag_vintage/`.
- **Testes unitários e *Prove-It* (`C-09`):** `tests/unit/test_wave2_h4_h5.py` e `tests/unit/test_wave2_h2_h3.py`.
