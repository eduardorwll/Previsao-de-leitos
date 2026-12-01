# Possibilidades de Melhoria — Inventário Completo

**Data:** 2026-11-30 · **Escopo:** V1 (RS, `v20_clean_baseline`) → V2 (Brasil) · **Fronteira:** pesquisa aberta
*Not for patient care or live clinical use.*

Este documento lista **todas** as possibilidades de melhoria identificadas, organizadas
por camada, com justificativa (evidência), ganho esperado, custo, risco e status.
Priorização executiva em [`IDEIAS-MELHORIA.md`](IDEIAS-MELHORIA.md).

---

## A. Dados — o gargalo real

| # | Possibilidade | Por quê (evidência) | Ganho | Custo | Risco | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| A1 | SIVEP-Gripe/SRAG (UTI e não-UTI) | F43 e F51 (`H2`/`H3` *vintage* `DT_DIGITA ≤ t₀`) rejeitadas; lag de digitação (`9d` med., `22d` p90) anula lead em UTI (`ΔR² −0,025`) e fica abaixo do limiar em resp. (`+0,013`) | **Nulo/Negativo (UTI)** · Sub-limiar (resp.) | Médio | Lag (~9–22d) | **Encerrado (F43 + F51 `H2`/`H3`)** |
| A2 | Wastewater (SARS-CoV-2/influenza) | Alternativa ao SRAG; granularidade ≠ região de saúde | **Baixo–Médio (MASE)** · Médio (fase) | Médio | Sem CSV aberto; contato CEVS/UFRGS/Feevale | **Humano; adiar/descartar** |
| A3 | SINAN leptospirose (onda 2) | Pressiona UTI D+7–30 pós-enchente | Médio | Médio | Subnotificação | Bloqueado no ambiente (F46 / A16) |
| A4 | Ocupação UTI COVID (2020–22) | Robustez a regime (oráculo −0,4% MASE) | Baixo | Baixo | Só histórico | Opcional |
| A5 | Vacinação COVID (SI-PNI) | Modificador de regime (onda) | Médio | Médio | Doses vs cobertura | Opcional |
| A6 | Casos e-SUS Notifica / SG (A17) | Incidência para nowcasting | Médio | Médio | 403 nos SGL; sem histórico pré-2020 | **Encerrado (F45)** |
| A7 | Mobilidade Google / stringência OxCGRT | Comportamento (2020–22) | Baixo | Baixo | Só pandemia | Não priorizar |
| A8 | CNES habilitações COVID + vocabulário `categoria_leito` | Corrige G3 (`-55%`, `zero 0,44%`), mas derruba `ΔR²` (`-41%..-97%`) no modelo | Nulo/Negativo (modelo) | Médio | Degraus adm. | **Encerrado para modelo (F52 `H7`)** |
| A9 | Variantes (GISAID/Fiocruz) | Explica onda gama (2021) | Baixo | Baixo | Retrospectivo | Opcional |
| A10 | ANA HidroWeb (cotas/vazões) | Sinal físico de enchente; Zenodo `16929471` cobre apenas 3 cheias (`2023/24`) | Médio | Médio | API 401 / cobertura | **Encerrado V1 (F52 `H6`)** |
| A11 | SIM mortalidade (CID U07) | Severidade/validação | Baixo | Baixo | Atraso | Opcional |
| A12 | Calendário (feriados, eventos) | Sazonalidade fina | Baixo | Baixo | — | **Rejeitado (F41)** |
| A13 | Previsão de chuva 1–2 semanas (GEFS/ECMWF/MERGE) | Oráculo perfeito sem ganho (`F41`); `GEFS` quebra `v11→v12` em `2020-09` | Nulo | Alto | Quebra de regime | **Encerrado (F41 + F52 `H6`)** |
| A14 | S2iD/FIDE (decretos, danos, desabrigados) | Deslocamento e dano à rede | Médio | Médio | CSV trava | Pendente |
| A15 | Fluxos de referência interestadual (W_ref expandido) | Transbordamento V2 | Médio | Alto | Só V2 | Planejado |
| A24 | Fila regulada histórica GERINT-POA (`2019–2024`) | `F53` comprovou que `dadosabertos.poa.br` publica só snapshot rolante (`0` reg. `2021–2024`, `219` em `2025`); necessário para quebrar censura pela oferta no `Tier 1` | **Alto (UTI polos HU)** | Baixo (LAI/convênio) | Acesso institucional | **Parada aberta (`F53`); requer LAI/SMS-POA** |

## B. Modelagem

| # | Possibilidade | Evidência | Ganho | Custo | Risco | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| B1 | P50 stacking (campeão × delta-first) | F37b: MASE 0,9109 | Médio | Baixo | 2 folds piores | Rejeitado por margem |
| B2 | Peso por volatilidade/regime (1 parâmetro) | F37b | Médio | Baixo | Overfit | Rejeitado por margem |
| B3 | Modelo de timing do pico (`SurgeTimingModel`) | Produtizado em F40 (precisão 0,92, recall 0,16) | Médio-alto | Médio | — | **Feito (F40) → `H2` (rótulo SRAG)** |
| B4 | Multi-horizonte direto (h=1–6) | F39 rejeitado (`ΔR² ≈ 0,03` UTI) | Médio | Médio | — | **Rejeitado (F39)** |
| B5 | Change-point / regime-switching | F39 B5 rejeitado; `BOCPD`/EWMA causal planejado (`H5`) | Médio | Alto | Identificabilidade | **F39 rejeitado → `H5` (Onda 2)** |
| B6 | Nowcasting diferencial (Δ com exógenas) | Sinal exógeno clínico | Médio | Baixo | — | F36 |
| B7 | Hierárquico/reconciliação (região ⊂ bacia) | Regiões pequenas | Médio | Médio | — | Bayes existe |
| B8 | Quantile Regression Forests / mais árvores | Esgotado | Baixo | Baixo | — | Não |
| B9 | Sequenciais profundos (TFT, N-HiTS, PatchTST) | Neural rejeitado (F32) | Baixo | Alto | Sem líder não ajuda | Não |
| B10 | Foundation model (TimesFM 2.5) | Regiões sem histórico | Médio | Médio | Zero-shot | Estudar |
| B11 | Contagem zero-inflada estendida | Esparsidade | Baixo | Baixo | — | Hurdle existe |
| B12 | Sobrevivência/riscos competitivos (LOS) | Já existe | Baixo | Baixo | — | Feito |
| B13 | Ensemble regime-aware de candidatos | Diversidade | Médio | Médio | Overfit | Estudar |
| B14 | Decomposição COVID × não-COVID | Interpretabilidade | Alto | Alto | Células esparsas | Requer A1/A4 |
| B15 | Espacial (spillover entre regiões) | Transbordamento | Médio | Alto | Identificabilidade | Estudar |
| B16 | Regularização ridge/PCA nas estáticas (G1) | VIF 12,99 | Baixo | Médio | Perda de sinal (F38b) | Não |
| B17 | Interações chuva × exposição (features) | Não-linearidade | Baixo | Baixo | Overfit | Não testado |
| B18 | Thresholds de saturação (API/chuva) | Física | Baixo | Baixo | Overfit | Não testado |

## C. Incerteza / conformal

| # | Possibilidade | Ganho | Custo | Status |
| :--- | :--- | :--- | :--- | :--- |
| C1 | AgACI tuning (γ, janela) | Médio | Baixo | Feito em parte |
| C2 | Conformal por regime (Mondrian) | Médio | Baixo | Existe |
| C3 | Cauda EVT (GPD) para extremos | Médio | Médio | Existe |
| C4 | CQR (conformalized quantile) | Médio | Médio | Não testado |
| C5 | Cobertura adaptativa por porte | Baixo | Baixo | Não testado |

## D. Avaliação / protocolo

| # | Possibilidade | Ganho | Custo | Status |
| :--- | :--- | :--- | :--- | :--- |
| D1 | ΔR² e sign_hit como primários | Alto | Baixo | Feito |
| D2 | Recall e lead time de eventos (surtos) | Alto | Médio | Não testado |
| D3 | Erro de fase como gate (≤ 2 sem) | Alto | Baixo | Proposto |
| D4 | Relatar pooled + mediana | Médio | Baixo | Feito |
| D5 | Pré-registro por experimento | Alto | Baixo | Feito |
| D6 | Testes placebo (choque aleatório, região trocada) | Médio | Baixo | Não testado |
| D7 | Diebold–Mariano / comparação formal | Médio | Baixo | Feito em F35 |
| D8 | Janela deslizante com retreino periódico | Médio | Alto | Não |
| D9 | Leave-1-region-out / leave-1-year-out | Médio | Médio | Não |

## E. Produto

| # | Possibilidade | Ganho | Status |
| :--- | :--- | :--- | :--- |
| E1 | Comunicar nowcast + incerteza (não "previsão") | Alto | Feito no relatório |
| E2 | Simulação de contingência (SimPy) | Médio | Existe |
| E3 | Probabilidade de ultrapassar capacidade | Alto | Não |
| E4 | Relatório por região com fase/incerteza | Médio | Parcial |
| E5 | Alertas com lead time honesto | Médio | Não |

## F. Engenharia / escala (V2)

| # | Possibilidade | Ganho | Custo | Status |
| :--- | :--- | :--- | :--- | :--- |
| F1 | Extração nacional incremental por UF (teto de custo) | Alto | Alto | Bloqueado |
| F2 | Data lake 2 níveis (Polars) | Médio | Feito | ADR-0008 |
| F3 | Atualização semanal automatizada | Médio | Médio | Não |
| F4 | Monitoramento de deriva (PSI/KS por região) | Médio | Baixo | Não |
| F5 | Feature store / versionamento | Médio | Alto | Não |
| F6 | CI/CD + reprodutibilidade | Médio | Feito em parte | Gates verdes |

## G. Governança / científico

| # | Possibilidade | Status |
| :--- | :--- | :--- |
| G1 | TRIPOD+AI / PROBAST+AI / RECORD | Em parte |
| G2 | LGPD (`n < 5` saídas/SRAG, zero PII, raw expurgado) | Feito (`ADR-0005` Opção B) |
| G3 | ADRs (`0001`–`0012`) | Feito |
| G4 | Auditoria externa (review independente) | Não |
| G5 | Publicação/open-science (reprodutibilidade) | Em parte |

---

## Síntese pós-Ondas 1–3 (`v20_clean_baseline` + `F51` + `F52`)

- **Onda 2 concluída (`F51`):** `H4` (`ridge_monotone_agaci`) foi **aceito como desafiante
  especializado em `respiratorio`** (`5/6` folds, `ΔR² 0,2238`, `0` violações vs. `1.494` em
  `ridge_pooled`). `H5` (`bocpd_stacked_agaci`, `ΔR² 0,2384 < 0,25`), `H2` (`OnsetSurgeDetector`,
  `Recall@lead≥2 = 0,109 < 0,35`) e `H3` (SRAG não-UTI *vintage*, `ΔR² −0,025` UTI / `+0,013` resp.)
  foram **rejeitados** na régua pré-registrada.
- **Onda 3 concluída (`F52`):** `H7` (`CNES HB` corta `G3` `-55%` e `zero_cap 0,44%`, mas degrada
  `ΔR²` em `-41%..-97%`; `capacity_median` piora `uti_total`), `H8` (triângulo de diárias SIH:
  `WMAPE 16,07%` UTI / `12,57%` PD por aceleração fiscal de dezembro, confirmando `ADR-0011` `<= sem. 44`)
  e `H6` (Zenodo `16929471` só 3 cheias `2023/24` + quebra `GEFS v11→v12`) foram **rejeitados/encerrados**.
- **Trilhas encerradas com evidência:** variantes GBDT sem líder (F32/F36/F37), ENSO RONI/BOM/SOI,
  temperatura, dengue, remoção de estáticas colineares (F38b), F39 B4/B5, A12/A13, SIVEP/SRAG
  (F43 + F51 `H2`/`H3`), e-SUS SG (F45), CNES `HB`/capacidade no modelo (F33-b/c + F52 `H7`),
  *nowcasting* de cauda SIH em dezembro (F46 + F52 `H8`) e Zenodo/GEFS (F52 `H6`).
- **Próximo marco:** aguardar fechamento de `2025` (`G4 <= 10%`) para descongelamento único do
  holdout `2026` (`M2`), mantendo `gbdt_agaci` como campeão unificado V1 RS (`ADR-0012`) e
  `ridge_monotone_agaci` como desafiante especializado em `respiratorio` (`F51`).
- **Princípio orientador:** medir sucesso em `ΔR²`, fase (`peak_abs_weeks`, `xcorr_lag`),
  cobertura (`>= 80%`) e `mase_pooled`/`event_mae`.
