# Resultados Negativos e Higienização do Repositório

> **Status:** Consolidado pós-auditoria (`v2.0.0` / `v20_clean_baseline`) | **Fronteira:** *Not for patient care or live clinical use.*

Este documento consolida **todos os experimentos rejeitados pela régua** e explica **o que foi
removido** do código na higienização. O objetivo é manter só os **melhores métodos** (o campeão
`gbdt_agaci`, promovido via [ADR-0012](../adr/0012-promocao-gbdt-agaci.md), e o pipeline que o sustenta) e preservar a memória científica das hipóteses que
não funcionaram.

## 1. Experimentos rejeitados (e removidos)

Todos foram testados na **mesma régua de 6 folds** (`2019–2024`, `train ≤ y−2`, calibração `y−1`)
e **rejeitados** por não atingirem `MASE ≤ −2%` **ou** `erro de fase ≤ −1 semana`, com `0` violações
monotônicas.

| Experimento | Método | Resultado na régua | Veredito | Por quê |
| :--- | :--- | :--- | :--- | :--- |
| **F20 — Memória do choque** | `shock_cum_4w/8w`, `shock_max_8w`, `shock_ewm_4w` | `MASE ±0,3%`, fase `0,1–0,3` sem. | ❌ | O pico é sazonal; o choque muda amplitude, não fase |
| **F22 — Ensemble calibrado** | `ensemble_top3` (pesos ∝ 1/MAE) | Perde em 4/5 alvos | ❌ | Membros correlacionados → sem diversificação |
| **F25 — Dengue (SINAN)** | `dengue_casos` | `+0,2%` a `+3,7%` (pior) | ❌ | Correlação era sazonalidade compartilhada |
| **F26 — RONI (ENSO relativo)** | `roni_c`/`roni_regime` (lag 2 meses) | `+0,13%` a `+0,86%` (pior) | ❌ | Redundante com `el_nino_intensity` (ONI) |
| **F27 — SOI (ENSO atmosférico)** | `soi_std` (lag 1 mês) | `-0,09%` a `+1,04%` | ❌ | Redundante com ONI |
| **F28 — BOM Niño 3.4 semanal** | `bom_rnino` (lag 1 sem.) | `-0,27%` a `+0,63%` | ❌ | Redundante com ONI |
| **F31 — Temperatura média** | `temp_media_sem_c` | `-0,18%` máx., fase `-0,45` sem. | ❌ | Redundante com harmônicos sazonais |
| **F32 — Neural quantílico (MLP)** | MLP P10–P95 (pinball) | `+2,5%` a `+12,1%` (pior; pior que a persistência em UTI/clínico) | ❌ | Nova classe sem líder **não** quebra a persistência |
| **F33-b — Capacidade `existente`** | `--capacity-basis existing` | `+0,56%` (UTI adulto) e `+1,14%` (UTI total) de MASE | ❌ | Corrige o G3 (−66% violações) mas piora a acurácia; candidato opt-in ([ADR-0009](../adr/0009-capacidade-permanece-sus.md)) |
| **F33-c — Fallback `capacity_median`** | `--capacity-fallback capacity_median` | MASE `−0,11%` (melhor) mas coverage `−0,0006` | ❌ | Melhora acurácia, falha critério de cobertura; candidato opt-in ([ADR-0010](../adr/0010-fallback-capacidade-permanece-demand-mean.md)) |
| **F36 — Delta-first exógeno (clínico)** | `--models delta_first` | ΔR² 0,160 (vs 0,225) e MAE pior em 3/6 folds | ❌ | Substituir a âncora piora; sinal exógeno é complementar. Blend fixo (−3,1% MAE) piora 3 folds; próximo passo é stacking condicional ([36](36-delta-first-clinico.md)) |
| **F37 — Stacking condicional** | `--models stacked_delta` | ΔR² 0,238 (< 0,25) e MAE pior em 3/6 folds | ❌ | Melhora mediana e folds pandêmicas, mas não uniformemente; empilhar só P50 com intervalos AgACI é o próximo passo ([37](37-stacking-condicional.md)) |
| **F37b — Stacking com AgACI + gate de volatilidade** | `--models stacked_delta_agaci` | ΔR² 0,241 (< 0,25) e MAE pior em 2/6 folds | ❌ | MASE 0,9109 (−1,45%) e cobertura mantida, mas critério estrito falha por margem mínima ([38](38-analise-vif-g3-forense-b1b2.md)) |
| **F38b — Remover features colineares (G1)** | 3 estáticas derivadas | VIF 12,99→2,05, mas MASE +0,6% (clínico) e ΔR² −24% (UTI) | ❌ | Colinearidade ≠ redundância; o FAIL do G1 é estrutural e não deve ser corrigido removendo features ([38](38-analise-vif-g3-forense-b1b2.md)) |
| **F39 — B3 timing do pico** | Fase | MAE de tempo −15–20% vs base, mas recall@3 baixo (0,09–0,37) | ⚠️ | Flag de surto com alta precisão (0,7–1,0) possível; não reduz a fase do nível sem integração ([39](39-b3-b5-b4-nowcast.md)) |
| **F41 — A12 calendário** | Feriados/inverno | Ganhos e perdas alternam entre anos | ❌ | Sem melhora consistente ([41](41-a12-a13-b15.md)) |
| **F43 — SRAG (SIVEP) como leading indicator** | Feature viral semanal | ΔR² misto: ganho em 2022, contraditório em 2023/2024; inútil em 2020/21 (sem histórico) | ❌ | Última alavanca causal aberta fechada; lag de 10 dias corrói o lead ([43](43-piloto-srag.md)) |
| **F45 — e-SUS SG (nowcast sindrômico)** | Microdados SG | Objetos SGL com 403; API autenticada | ❌ | Além do acesso, sem histórico pré-2020: não pode ajudar as folds 2020/21 ([45](45-a17-sgl-bloqueado.md)) |
| **F41 — A13 previsão de chuva** | Chuva futura (oráculo) | ΔR² não melhora nem com chuva futura perfeita | ❌ | Não vale adquirir fonte aberta |
| **F41 — B15 spillover espacial** | Fluxos de referência | 81% de nulos; caro e sem evidência de lead | ⏸️ | Adiado |
| **F39 — B5 tendência curta** | ΔR² | Sem ganho confiável após corrigir vazamento | ❌ | Médias móveis na semana-alvo vazam o alvo; campeão já tem nível+momento |
| **F39 — B4 multi-horizonte** | ΔR²/fase | UTI ΔR² ≈ 0,03 em todo h; clínico ≤ 0,12 (reversão à média) | ❌ | Não cria habilidade que não existe no dado |
| **F51 — H5 (`bocpd_stacked_agaci`)** | Detector causal CUSUM/EWMA + stacking AgACI | Clínico `MASE_worst 1,020 → 0,996` (`-2,34%`), `ΔR² 0,2384 < 0,25`; UTI `MASE_worst` inalterado (`1,075`) | ❌ | Falha gate pré-registrado `ΔR² ≥ 0,25` por `0,0116`; mantido como opt-in (`--models bocpd_stacked_agaci`) ([51](51-onda2-experimentos-h4-h5-h2-h3.md)) |
| **F51 — H2 (`OnsetSurgeDetector` + B19)** | Classificador causal de *onset* real (`t+1..t+3`) | UTI `PR-AUC 0,383` (`6/6`), mas `Recall@lead≥2 = 0,109 < 0,35` (parada) e `Prec 0,454`; Resp. `0,372` / `0,581` | ❌ | Corrigir `argmax` pós-pico de F40 elimina viés otimista; sem líder sem lag, *recall* antecipado em UTI é insuficiente ([51](51-onda2-experimentos-h4-h5-h2-h3.md)) |
| **F51 — H3 (SRAG não-UTI *vintage*)** | Features SIVEP `DT_DIGITA ≤ fim(t₀)` (`2021–2024`) | UTI `ΔR² −0,025` (`MASE +3,1%`); Resp. `ΔR² +0,013 < +0,02`, `wins 2/4`, `xcorr_lag 2,0 → 2,0` | ❌ | Lag real de digitação (mediana `9,0d`, p90 `22,0d`) anula ganho; trilha SRAG como feature de demanda encerrada ([51](51-onda2-experimentos-h4-h5-h2-h3.md)) |
| **F52 — H7 (`CNES HB` + `capacity_median` c/ `AgACI`)** | Habilitações CNES (`330,7k` linhas) + `capacity_median` | `HB` reduz G3 (`8,48→3,81`, `zero 1,01%→0,44%`), mas derruba `ΔR²` em `-41%` a `-97%` e piora MASE; `capacity_median` piora `uti_total` (`+0,21%`) | ❌ | Portarias administrativas inserem degraus artificiais no denominador `y/cap`; mantidos `ADR-0009`/`ADR-0010` ([52](52-onda3-dados-h7-h8-h6.md)) |
| **F52 — H8 (Triângulo de diárias SIH em `2024`)** | `ChainLadder` em pacientes-dia/UTI (`W45–W52`) | Melhor `week-of-month` CL: `WMAPE 16,07%` (UTI) e `12,57%` (PD) `>> 5%` (`2,66%` em Nov, mas `+30,07%` em Dez) | ❌ | Aceleração fiscal de faturamento em dezembro gera não-estacionariedade; confirma truncamento `2025 ≤ sem. 44` ([ADR-0011](../adr/0011-transicao-avaliacao-2025.md), [52](52-onda3-dados-h7-h8-h6.md)) |
| **F52 — H6 (Zenodo IPH-UFRGS + `GEFS` no `F03`)** | Cotas MGB Zenodo `16929471` + `NOAA GEFS` | Critério de parada disparado na viabilidade temporal | ❌ | Zenodo `16929471` cobre só 3 cheias (`2023/2024`, sem série `2010–2022`); `GEFS` tem quebra `v11→v12` em `2020-09` (`reforecast` acaba em `2020`) e oráculo `F41` já teve ganho nulo ([52](52-onda3-dados-h7-h8-h6.md)) |
| **F53 — Treino restrito ao `Tier 1` (`n=5`) e em `clinico`/`respiratorio`** | Ablação *pooling* estadual vs. subconjunto *ex-ante* | `clinico Tier 1`: `+2,89%` MASE; `respiratorio Tier 1`: cov. `79,4% < 80%`; `uti Tier 1`: `−0,47%` (`MASE 0,9764`) | ❌ | Restringir excessivamente destrói poder do *pooling* e não supera censura pela oferta nos polos terciários; `GERINT-POA` aberto sem série `2021–2024` (`STOP_CRITERION_TRIGGERED`) ([53](53-auditoria-estratificada-tiers.md)) |
| **F54 — Re-treino removendo Polos HU (`Filtro B`) e `clean_abc`** | Higienização *ex-ante* por Macrorregião (Filtros A/B/C) | `uti Sem B`: `+1,45%` MASE (`ΔR² −0,037`); `uti clean_abc`: `+1,25%` (`2025 ≤44: ΔR² −0,068`); `resp.`: `+2,45%` | ❌ | Polos terciários grandes são difíceis de *prever* (censura pela oferta), mas valiosos no *treinamento* global; apenas remover ruído cadastral (`Filtro A`) melhora o treino (`−1,46%`, sub-limiar `−2%`) ([54](54-higienizacao-superregioes.md)) |
| **F55 — Treino isolado no corredor `M2` (`Sul+Norte+Metro`, `n=10`)** | Especialização geográfica do treino (`gbdt_agaci`) | `2019–24`: `−0,59%` MASE (sub-limiar); `2025 ≤44`: **`+2,56%`** (`0,9886→1,0139`, `ΔR² 0,074→0,020`) | ❌ | Isolar o treino às 10 regiões cirúrgicas do corredor sobreajusta em 2024 e degrada 2025 ≤44; preferir `M1` Global Cirúrgico + Consolidação Norte + Conformal por Macrorregião ([55](55-foco-sul-norte-metropolitana.md)) |
| **F56 — `H9` (`gbdt_drift_agaci`, deriva causal P50)** | Média móvel causal de resíduos `lag>=2`, `W∈{4,8}`, `θ∈[0,0.8]` em `cal_df` | Clínico: `−0,769%` (`5/6` folds); UTI: `0,000%` (`2/6`); `2025 ≤44`: `−0,92%` a `−1,15%` (`3/4` alvos); `0` viol. | ❌ | Regularização L2 em `cal_df` encolhe `θ→0` em anos estacionários para evitar *overshoot*; fica abaixo do gate `−2,0%`; mantido opt-in ([56](56-onda4-hipoteses-h9-h13.md)) |
| **F56 — `H10` (`+Little`, `+Headroom CNES_EXIST`, `+Ambos`)** | Features causais de giro/fila (LOS em `<= train`) e folga `CNES_EXIST` | UTI `+Little`: `−1,368%` MASE, **`+0,0287 ΔR²`**, Ov `−1,452%`; UTI `+Headroom`: `+0,491%` (`+0,745%` UTI Total); `0` viol. | ❌ | `+Headroom` (`CNES_EXIST`) adiciona ruído cadastral de leitos privados (confirma `ADR-0009`); `+Little` tem sinal real mas ficou abaixo de `−2,0%` global / `−3,0%` Overflow ([56](56-onda4-hipoteses-h9-h13.md)) |
| **F56 — `H11` (`gbdt_util_mondrian`, conformal por utilização)** | Calibração Mondrian *ex-ante* (`low <0,70`, `nominal`, `overflow >1,05`) + `AgACI` | **Clínico PASSOU** (`80,96%`, `−4,33%` larg.); UTI: cov `77,02%` (Ov `79,85%`, Winkler `118,37→114,41`, mas **Low `69,21%`**); `0` viol. | ❌ | Corrige *Overflow* e reduz Winkler Score em UTI, mas encolhe demais os intervalos no estrato `low (<70% SUS)` em anos de transição; mantido opt-in ([56](56-onda4-hipoteses-h9-h13.md)) |
| **F56 — `H12` (`CatchmentGraphConsolidator`, `W_ref` 30→23)** | Consolidação funcional *ex-ante* (`<=2017`, 7 fusões `>=55%` `W_ref`, massa `9,31e-10`) | UTI: **`−1,004%`** (`5/6` folds `2019–2024`), mas **`+0,130%`** em `2025 ≤44`; UTI Total `1/6` (`+0,320%`); `0` viol. | ❌ | Falhou o gate por `0,13 p.p.` no prospectivo `2025 ≤44`; segue promissor como malha funcional complementar em V2 Brasil ([56](56-onda4-hipoteses-h9-h13.md)) |
| **F56 — `H13` (`convex_gbdt_ridge_agaci`, blend convexo)** | Combinação convexa `w*GBDT + (1-w)*RidgeMonotone` (`w` em `cal_df`) + `AgACI` | **Resp.: `−0,961%` (`6/6` folds, `+0,0288 ΔR²`, `−1,320%` em `2025*`)**; UTI: `0,000%` 6f (`−2,232%` em `2025*`); `0` viol. | ❌ | Ficou a apenas **`0,039 p.p.`** do limiar `−1,00%` em Respiratório e concentrou `w_GBDT≈0,70–0,80` em UTI; mantido opt-in ([56](56-onda4-hipoteses-h9-h13.md)) |

> **F53 — Treino restrito `Tier 1+2` em `uti_adulto` (`n = 13`, aceito como achado diagnóstico validado):**
> excluir as 17 regiões de cadastro CNES frágil ou baixo volume (`Tier 3`/`Tier 0`) do treinamento em `uti_adulto`
> **passou todos os critérios pré-registrados** (`MASE_pooled 0,9630 → 0,9405`, `−2,34% <= −2,0%`;
> `ΔR² 0,0606 → 0,1340`, `+0,0733 >= +0,02`; cobertura `82,1% >= 80%`; `0` violações — `ACCEPT_RESTRICTED_TRAINING`).
> O benchmark estadual completo (30 regiões) permanece a régua oficial (Camada 1), enquanto `Tier 1+2` é registrado
> como achado diagnóstico de que ruído cadastral CNES no `Tier 3` contamina as árvores globais de UTI ([53](53-auditoria-estratificada-tiers.md)).

> **F51 — H4 (`ridge_monotone_agaci`, aceito como desafiante especializado em `respiratorio`):**
> `ConstrainedMonotonicRidgeForecaster` + `AgACI` venceu `gbdt_agaci` em **`5/6` folds** de `respiratorio`
> (`MASE_pooled 0,8640` vs. `0,8718`, `ΔR² 0,2238` vs. `0,1899` [`+0,0339`], fase `5,50` vs. `6,40` sem.,
> cobertura `80,5%`, **`0` violações** vs. `1.494` em `ridge_pooled`). Permanece como desafiante opt-in
> (`--models ridge_monotone_agaci`); **`gbdt_agaci`** segue campeão global por vencer em `uti_adulto` e `clinico`.

> **F23 (momentum de internações)** foi **parcialmente aceito** (ganho em respiratório, `−5,7%`
> no F04.1) e **permanece** como flag opt-in `--admissions-momentum`.

## 2. O que foi removido do código (higienização v1.5)

| Removido | Onde estava | Motivo |
| :--- | :--- | :--- |
| Flags `--dengue`, `--shock-memory`, `--roni`, `--soi`, `--bom`, `--temperature` | `cli/main.py`, `modeling.py`, `backtest.py` | Experimento rejeitado |
| `DENGUE_FEATURE_COLS`, `SHOCK_MEMORY_COLS`, `RONI/SOI/BOM/TEMPERATURE_FEATURE_COLS` | `demand/modeling.py` | Constantes órfãs |
| `parse_noaa_roni_table`, `parse_noaa_soi_table`, `parse_bom_rnino_table` | `geo/enso_teleconnections.py` | Código morto (só usavam as flags) |
| `build_causal_roni/soi/bom_*` | `geo/enso_teleconnections.py` | Idem |
| `fetch_noaa_roni_monthly`, `fetch_noaa_soi_monthly`, `fetch_bom_rnino_weekly` | `ingestion/wave2a_clients.py` | Idem |
| Joins RONI/SOI/BOM/dengue + colunas de memória do choque | `scripts/build_rs_modeling_panel.py` | Painel mais limpo |

**Mantido (melhores métodos):** `gbdt_agaci` (campeão; P50 idêntico ao `gbdt_conformal`), `parse_noaa_oni_table` /
`build_causal_enso_weekly_features` (ENSO **ONI**, que alimenta `el_nino_intensity`), hidrologia de
enchente, conformal (`Flood`/`AgACI`/`SPCI`), `PyMC` hierárquico, `SimPy`/`pareto`, LOS com riscos
competitivos agregado, régua de backtest, catraca e dossiê M1.

> **F32 (spike neural) — mantido como candidato, rejeitado:** o MLP quantílico
> (`NeuralQuantileForecaster`, `demand/neural_quantile.py`, `--models neural_quantile`) foi testado
> contra o campeão nas 6 folds e ficou **pior** em todos os alvos (`+2,5%` a `+12,1%` de MASE; pior
> que a persistência em UTI/clínico) e com fase pior. **Conclusão:** uma nova classe de modelo
> (neural) **não** quebra a persistência sem um indicador líder — reforça o F30. O código é mantido
> como candidato opt-in transparente (não promovido, fora de `--models champion`).

## 3. Por que a redução é segura

- O campeão **nunca** usou as flags opcionais (default **off**); o comportamento observável não muda.
- Os 6 folds da régua dependiam só de `DYNAMIC_FEATURE_COLS` + `admissions_momentum`.
- A infraestrutura ENSO **ONI** (a única com sinal) foi mantida.

## 4. Referências preservadas

Os estudos analíticos que valem a leitura continuam em:
- [F24 — Fontes ENSO e vintage](24-enso-fontes-e-vintage.md) (por que ONI × RONI discordam).
- [F29 — Diagnóstico de higiene/fase](29-diagnostico-higiene-fase-e-v2.md) (G1/G4 e persistência).
- [F30 — Estratégias de fase](30-estrategias-fase-analise.md) (o que não funciona e por quê).
- [F17 — Régua de backtest](17-regua-backtest-origem-movel.md) e [docs/benchmark/](../benchmark/README.md).
