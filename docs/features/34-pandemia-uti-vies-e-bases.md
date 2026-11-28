# F34 — Pandemia, viés de UTI e bases do período 2020–2022

**Status:** estudo concluído (sem mudança de modelo) · **Data:** 2026-11-28
**Escopo:** V1 (RS) · **Fronteira:** pesquisa; *not for patient care or live clinical use*

## 1. Pergunta

As folds de 2020–2021 são as mais instáveis (Fig. 3 do relatório v1.5.0). Isso vem de
**viés nos dados de UTI** (capacidade CNES subcontada) ou de **regime nunca visto**?
Incluir dados da pandemia reduziria o erro nesses anos?

## 2. Diagnóstico quantitativo

| Evidência | Valor |
| :--- | :--- |
| Ocupação UTI adulto no estado, 2020/2019 | **1,32×** |
| Ocupação UTI adulto no estado, 2021/2019 | **1,83×** (pico) |
| Ocupação UTI adulto no estado, 2022/2019 | 1,34× (retorno) |
| Mediana regional do choque 2021/2019 | **2,03×** |
| Regiões que ganharam UTI nova (2019≈0 → 2021>0) | 3 de 30 (3% da demanda) |

Fold a fold (UTI adulto):

| Fold | MASE | Cobertura P10–P90 | Viés relativo | Treino termina em |
| :--- | ---: | ---: | ---: | :--- |
| 2019 | 0,822 | 0,837 | — | 2017 |
| **2020** | **1,095** | **0,599** | **−5,3%** (subestima) | 2018 |
| **2021** | **1,059** | **0,626** | +0,8% | 2019 |
| 2022 | 0,902 | 0,915 | +0,5% | 2020 |
| 2023 | 0,895 | 0,882 | −0,6% | 2021 |
| 2024 | 0,984 | 0,700 | +0,4% | 2022 |

**Teste decisivo:** correlação entre o MAE regional em 2020–2021 e a fração de semanas com
ocupação >130% da capacidade CNES é **Spearman = −0,035** — ou seja, **o erro pandêmico não é
explicado pelo déficit de capacidade**. A subcontagem CNES é real (F33), mas não é a causa da
instabilidade preditiva.

**Causa real:** extrapolação para um regime com (i) nível 1,8–2× acima do treino, (ii) leitos
novos em regiões sem série histórica e (iii) composição de casos diferente. O modelo de 2020
treina até 2018 e o de 2021 até 2019 — **nunca viu a pandemia**.

## 3. O que "incluir dados da pandemia" pode e não pode fazer

- **Não pode** melhorar as folds 2020/2021 via *treino*: por construção, o treino termina antes
  do evento. Um indicador de regime (`is_covid_era`) não tem suporte no treino e não ensina nada
  ao modelo para a primeira fold pandêmica.
- **Pode** melhorar via **indicadores ex-ante contemporâneos**, disponíveis na origem `t−2`:
  internações SRAG/UTI, ocupação UTI COVID, cobertura vacinal, stringência/mobilidade e
  dominância de variante. Esses sinais carregam o nível do choque no momento da previsão.
- **Pode** melhorar 2022+ via ponderação por regime e calibração adaptativa (já parcialmente
  disponível).

Expectativa honesta: o componente de **viés** é pequeno (5,3% em 2020); o ganho de MASE com
covariáveis pandêmicas tende a ser de poucos por cento. O ganho **grande** é de **calibração**
(hoje 0,60 de cobertura), e esse já tem solução.

## 4. Mitigação imediata já disponível (sem dado novo)

O conformal adaptativo **AgACI** recalibra online e mantém o P50 intacto:

| Fold | MASE (conformal) | Cobertura (conformal) | Cobertura (AgACI) |
| :--- | ---: | ---: | ---: |
| 2020 | 1,095 | 0,599 | **0,793** |
| 2021 | 1,059 | 0,626 | **0,803** |
| 2024 | 0,984 | 0,700 | **0,797** |

O AgACI não muda a acurácia pontual, mas elimina o "confiantemente errado" nos anos de regime
novo. É o candidato natural para a **camada de intervalos**, independentemente dos dados novos.

## 5. Opções de modelagem (custo × risco × ganho)

| # | Opção | Dado necessário | Ganho esperado | Risco |
| :--- | :--- | :--- | :--- | :--- |
| 1 | Promover AgACI para intervalos | nenhum | Cobertura ~80% em todos os regimes | Baixo |
| 2 | Decomposição UTI = COVID + não-COVID (dois estágios) | SRAG/UTI COVID, vacinação | Alto nas folds pandêmicas | Células esparsas; exige supressão |
| 3 | Covariáveis ex-ante de pandemia | SRAG, ocupação COVID, stringência | Moderado (poucos %) | Vazamento por atraso de notificação |
| 4 | Ponderação por recência/regime | nenhum | Baixo a moderado | Overfitting; exige pré-registro |
| 5 | Capacidade `existente` só em 2020–2021 | CNES | +0,02 MASE em 2020, −0,04 em 2023 | Seleção *post hoc* de regime |

A opção 5 é explicitamente **não recomendada**: o ganho em 2020 vem com perda em 2023 e a escolha
do regime é feita depois de ver o resultado.

## 6. Guia de bases do período (o que buscar e onde)

| Base | Publicador | O que entrega | Grânulo | Campos-chave | Uso no projeto |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **SRAG (SIVEP-Gripe) 2020–2024** | OpenDataSUS | Microdados de SRAG hospitalizado, com UTI e evolução | Estabelecimento/data | `DT_SIN_PRI`, `DT_ENTUTI`, `UTI`, `EVOLUCAO`, `CLASSI_FIN`, `VACINA_COV` | Internações UTI por SRAG/COVID na semana → indicador líder |
| **Leitos e ocupação UTI COVID-19** | OpenDataSUS / Painel Coronavírus | Leitos existentes e ocupados COVID | UF (e município em snapshots) | `data`, `leitos_existentes`, `leitos_ocupados`, `percentual_ocupacao` | Nível do choque por semana |
| **Casos COVID-19 (e-SUS Notifica)** | OpenDataSUS | Notificações individuais anonimizadas | Município/data | `dt_notific`, `dt_sin_pri`, `municipio`, `evolucao` | Incidência semanal; base para nowcasting |
| **Vacinação COVID-19 (SI-PNI)** | OpenDataSUS | Doses aplicadas por faixa etária | Município/data | `vacina_descricao`, `dose`, `data_aplicacao` | Modificador de regime (cobertura) |
| **CNES — habilitações COVID** | OpenDataSUS / MS | Leitos COVID habilitados por portaria | Estabelecimento/mês | `cnes`, `competencia`, `leitos_habilitados` | Corrige capacidade 2020–2021 |
| **SIM — mortalidade** | DATASUS | Óbitos por causa (CID U07) | Município/mês | `CAUSABAS`, `DTOBITO` | Severidade e validação |
| **OxCGRT** | Oxford | Índice de stringência de políticas | UF/dia | `StringencyIndex` | Mudança de comportamento |
| **Google Mobility** | Google (arquivo) | Mobilidade por categoria | Município/dia | `retail_and_recreation`, `transit_stations`, `residential` | Proxy de circulação (2020–2022) |
| **GISAID / Fiocruz** | Fiocruz | Dominância de variantes | UF/semana | `lineage`, `collection_date` | Explica onda gama (2021) |
| **Painel COVID RS** | SES-RS | Ocupação UTI por macrorregião | Região/dia | `ocupacao_uti`, `leitos_uti` | Validação regional (pode estar arquivado) |
| **Brasil.IO** | Brasil.IO | Espelhos dos datasets acima | Vários | — | Fallback se o endpoint oficial cair |
| **OWID COVID** | Our World in Data | Série harmonizada (casos, mortes, vacinas) | País/UF | `new_cases`, `vaccination_rate` | Checagem cruzada rápida |

### Como buscar (passo a passo)

1. **Catálogo OpenDataSUS**: `https://opendatasus.saude.gov.br/dataset` — procure por
   "SRAG", "leitos", "vacinação", "notifica".
2. **DATASUS Transferência de Arquivos**: `https://datasus.saude.gov.br/transferencia-de-arquivos/`
   — SIH, SIM e CNES históricos.
3. **OxCGRT**: `https://github.com/OxCGRT/covid-policy-dataset` (CSV versionado).
4. **Google Mobility**: relatórios arquivados em `https://www.google.com/covid19/mobility/`.
5. **Fiocruz BigData**: `https://bigdata.icict.fiocruz.br/` (variantes e SRAG).
6. **SES-RS**: `https://coronavirus.rs.gov.br/` — se fora do ar, usar Wayback Machine
   (`web.archive.org`) para snapshots semanais.
7. **Brasil.IO**: `https://brasil.io/dataset/covid19/` — espelhos com data de extração.

### Cuidados metodológicos obrigatórios

- **Atraso de publicação:** só usar registros com data de digitação/notificação `≤ t−2`.
  Construir a distribuição de atraso (`DT_DIGITA − DT_SIN_PRI`) antes de qualquer feature.
- **LGPD:** agregar imediatamente em região-semana; nunca persistir microdados com
  estabelecimento/data; suprimir células `n < 5`.
- **Dupla contagem:** SRAG e SIH podem se sobrepor; escolher **uma** fonte para o alvo e usar a
  outra como validação.
- **Join:** `id_municipio` IBGE → `id_regiao_saude` (mapa já versionado); semana epidemiológica
  ISO consistente com o painel.

## 7. Critério de aceitação proposto (antes de rodar)

1. **Primário:** MASE em 2020 e 2021 **não piora** e a média geral não piora.
2. **Secundário:** cobertura P10–P90 em 2020–2021 ≥ 0,75.
3. **Guarda de vazamento:** nenhuma feature usa registro publicado depois de `t−2`.
4. **Catraca:** se falhar, volta como candidato opt-in e fica documentado.

Antes da integração completa, rodar um **teste oráculo** com a ocupação UTI COVID em `t−2`
(se obtida) para estimar o teto de ganho — evita meses de ETL para um ganho marginal.

## 8. Custo-benefício de consumir as bases (teste oráculo)

Antes de investir em ETL, medi o **teto de ganho**: se tivéssemos um indicador perfeito de nível
(oráculo), quanto o MASE melhoraria? O oráculo usa o erro médio do próprio ano de avaliação —
é vazamento por construção, portanto serve apenas como **limite superior**.

| Fold | MASE atual | Oráculo: viés global | Oráculo: viés por região |
| :--- | ---: | ---: | ---: |
| 2020 | 1,095 | 1,117 (pior) | **1,012** (−7,6%) |
| 2021 | 1,059 | 1,057 | 1,038 (−2,0%) |
| 2024 | 0,984 | 0,984 | 0,975 (−0,9%) |

O oráculo **global** piora 2020 porque o viés é heterogêneo entre regiões; o oráculo **por região**
é o limite realista de um indicador regional.

**Consequência para a métrica do campeão:** com o oráculo regional, as folds passariam a
`0,822 / 1,012 / 1,038 / 0,902 / 0,895 / 0,975`; a **mediana** iria de 0,943 para ~0,939 —
**−0,4%**. Ou seja, mesmo com um indicador perfeito, o ganho de MASE é pequeno, porque as folds
pandêmicas são 2 de 6 e o erro residual (não-viés) domina.

| Dimensão | Ganho estimado | Custo |
| :--- | :--- | :--- |
| Acurácia pontual (MASE) | ≈0,4% na mediana; até 7,6% na fold 2020 | Alto (4 bases, ETL, lag, LGPD) |
| Cobertura/incerteza | Já resolvido pelo AgACI (0,79–0,80) | Zero |
| Robustez a novas pandemias | Alto (não mensurável hoje) | Alto |
| Decomposição COVID × não-COVID | Alto (interpretabilidade) | Alto |
| Transferência para V2 | Médio | Médio |

**Decisão recomendada:** não consumir o guia inteiro em busca de acurácia. Fazer um **piloto
barato** — apenas SRAG (SIVEP) no RS, 2020–2021 — com teste oráculo/two-stage. Critério de parada:
se o ganho de MASE na fold 2020 for **< 5%** ou o atraso de publicação impedir `t−2`, encerrar e
registrar como resultado negativo. O valor remanescente das bases é de **robustez e
interpretabilidade**, não de métrica.

## 9. O que não fazer

- Não incluir `ano` ou dummy de regime como feature: não há suporte no treino e vira
  extrapolação disfarçada.
- Não escolher a base de capacidade por regime depois de ver o resultado (opção 5).
- Não tratar a instabilidade pandêmica como falha de dados: o teste mostra que o déficit CNES
  **não** explica o erro (Spearman ≈ 0).
