# Possibilidades de Melhoria — Inventário Completo

**Data:** 2026-11-28 · **Escopo:** V1 (RS) → V2 (Brasil) · **Fronteira:** pesquisa aberta
*Not for patient care or live clinical use.*

Este documento lista **todas** as possibilidades de melhoria identificadas, organizadas
por camada, com justificativa (evidência), ganho esperado, custo, risco e status.
Priorização executiva em [`IDEIAS-MELHORIA.md`](IDEIAS-MELHORIA.md).

---

## A. Dados — o gargalo real

| # | Possibilidade | Por quê (evidência) | Ganho | Custo | Risco | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| A1 | SIVEP-Gripe/SRAG (internações UTI por vírus) | Único sinal causal não testado; oráculo limita MASE a ~−0,4% | **Baixo–Médio (MASE)** · Médio (fase/eventos) | Médio | Lag; viral ≈1,5% da UTI | **Aberto (microdados); piloto viável** |
| A2 | Wastewater (SARS-CoV-2/influenza) | Alternativa ao SRAG; granularidade ≠ região de saúde | **Baixo–Médio (MASE)** · Médio (fase) | Médio | Sem CSV aberto; contato CEVS/UFRGS/Feevale | **Humano; adiar/descartar** |
| A3 | SINAN leptospirose (onda 2) | Pressiona UTI D+7–30 pós-enchente | Médio | Médio | Subnotificação | Pendente |
| A4 | Ocupação UTI COVID (2020–22) | Robustez a regime (oráculo −0,4% MASE) | Baixo | Baixo | Só histórico | Opcional |
| A5 | Vacinação COVID (SI-PNI) | Modificador de regime (onda) | Médio | Médio | Doses vs cobertura | Opcional |
| A6 | Casos e-SUS Notifica | Incidência para nowcasting | Médio | Médio | Lag/duplicidade | Opcional |
| A7 | Mobilidade Google / stringência OxCGRT | Comportamento (2020–22) | Baixo | Baixo | Só pandemia | Não priorizar |
| A8 | CNES habilitações COVID + vocabulário `categoria_leito` | Corrige G3 na fonte | Médio | Médio | Só 2020–22 | Pesquisa aberta |
| A9 | Variantes (GISAID/Fiocruz) | Explica onda gama (2021) | Baixo | Baixo | Retrospectivo | Opcional |
| A10 | ANA HidroWeb (cotas/vazões) | Sinal físico de enchente | Médio | Médio | API 401 | Fallback Zenodo |
| A11 | SIM mortalidade (CID U07) | Severidade/validação | Baixo | Baixo | Atraso | Opcional |
| A12 | Calendário (feriados, eventos) | Sazonalidade fina | Baixo | Baixo | — | Rápido |
| A13 | Previsão de chuva 1–2 semanas (GEFS/ECMWF/MERGE) | Antecipa o driver | Médio | Alto | Qualidade | Estudar |
| A14 | S2iD/FIDE (decretos, danos, desabrigados) | Deslocamento e dano à rede | Médio | Médio | CSV trava | Pendente |
| A15 | Fluxos de referência interestadual (W_ref expandido) | Transbordamento V2 | Médio | Alto | Só V2 | Planejado |

## B. Modelagem

| # | Possibilidade | Evidência | Ganho | Custo | Risco | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| B1 | P50 stacking (campeão × delta-first) | F37b: MASE 0,9109 | Médio | Baixo | 2 folds piores | Rejeitado por margem |
| B2 | Peso por volatilidade/regime (1 parâmetro) | F37b | Médio | Baixo | Overfit | Rejeitado por margem |
| B3 | Modelo de timing do pico (classificador) | Fase 4,5–6,2 sem | Médio-alto | Médio | — | Não testado |
| B4 | Multi-horizonte direto (h=1–6) | Erro cresce com h | Médio | Médio | — | Não testado |
| B5 | Change-point / regime-switching | Pandemia é regime | Médio | Alto | Identificabilidade | Não testado |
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
| G2 | LGPD (n < 5, zero PII) | Feito |
| G3 | ADRs (0001–0010) | Feito |
| G4 | Auditoria externa (review independente) | Não |
| G5 | Publicação/open-science (reprodutibilidade) | Em parte |

---

## Síntese da reanálise (F44)

- **SRAG como feature falhou (F43), mas a base não está esgotada:** serve como **rótulo
  de onda** e para **avaliação por evento** (B19/D11).
- **Novo sinal precoce aberto:** **e-SUS SG (A17)** — mais precoce que o SRAG, com API.
- **Onda 2:** **SINAN notificações (A16)** antecede as internações que o painel já usa.
- **GEFS (A19)** pode ajudar o **modelo de enchente (F03)**, não a demanda.

## Síntese

- **Maior valor esperado entre as não testadas (magnitude incerta):** A1 (SIVEP/SRAG), que é
  **aberto nos microdados** — piloto viável agora. O oráculo limita o ganho de MASE a ~−0,4% na
  mediana; o ganho plausível está em **fase e eventos durante ondas epidêmicas**, não em acurácia
  o ano todo (causa viral ≈1,5% da UTI). A2 (wastewater) exige intervenção humana e fica adiado.
- **Ganho realista sem dado novo:** B3 (timing do pico) e D2/D3 (eventos + fase como
  gates) — melhoram o resultado **operacional** relatado sem mudar o MASE.
- **O que já se esgotou:** variantes de árvore (F32/F36/F37), ENSO, temperatura,
  capacidade, remoção de features colineares (F38b) — todos rejeitados com evidência.
- **Princípio orientador:** medir sucesso em ΔR², fase e eventos — não em MASE.
