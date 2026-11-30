# F42 — Reanálise das fontes com acesso como critério

**Status:** concluído · **Data:** 2026-11-30 · **Escopo:** V1 (RS) → V2
**Fronteira:** pesquisa; *not for patient care or live clinical use*

## 1. Correção central

A análise anterior tratava **SIVEP/SRAG como bloqueado**. Isso estava **errado**:

- Os **microdados anonimizados de SRAG (2019–2026) são abertos** em
  `dadosabertos.saude.gov.br/dataset/srag-2019-a-2026` (CSV, banco vivo).
- O que exige solicitação institucional é o **perfil estadual** (campos restritos),
  não os microdados.
- Portanto **A1 é executável agora**, com ETL médio — não é item de "intervenção
  humana" para o uso agregado que o projeto precisa.

## 2. Classificação por acesso

| Fonte | Acesso | Grânulo | Lag | Relevância | Decisão |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **SRAG (SIVEP) microdados** | **Aberto (CSV)** | estabelecimento/data | 1–2 sem | Alta (UTI/respiratório) | **Prioridade 1** |
| **e-SUS Notifica (SG/COVID)** | **Aberto + API** | município/data | 1–2 sem | Média-alta (incidência) | Prioridade 2 |
| **SINAN leptospirose** | **Aberto (DATASUS)** | município/semana | 2–4 sem | Média (onda 2) | Prioridade 3 |
| **Vacinação COVID (SI-PNI)** | **Aberto** | município/data | 1 sem | Média (regime) | Prioridade 4 |
| **CNES habilitações/leitos** | **Aberto (LT/HB + API)** | estabelecimento/mês | 1 mês | Média (corrige G3) | Prioridade 5 |
| **Mobilidade/OxCGRT** | **Aberto** | UF/dia | — | Baixa (só 2020–22) | Não priorizar |
| **GEFS (NOAA)** | **Aberto (S3)** | grade | — | Baixa (A13 já rejeitado) | Não fazer |
| Wastewater SARS-CoV-2 | **Intervenção humana** (CEVS/UFRGS/Feevale; sem CSV) | — | — | Incerta | Adiar/descartar |
| S2iD/FIDE | **Intervenção humana** (login/extração manual) | — | — | Média | Adiar |
| GISAID/variantes | **Intervenção humana** (cadastro/export) | — | — | Baixa | Adiar |
| ECMWF TIGGE histórico | **Intervenção humana** (licença) | — | — | Nula (A13 rejeitado) | Não fazer |
| Perfil estadual SRAG | **Intervenção humana** (SES-RS) | — | — | Só campos restritos | Desnecessário |

## 3. O que muda

- **A1 sobe de "bloqueado" para "prioridade 1 executável"**: a maior alavanca causal
  deixa de depender de resposta institucional.
- **Wastewater cai** para "adiar/descartar": sem CSV aberto e sem série histórica
  padronizada, o custo humano é alto para valor incerto.
- **A13 (chuva) permanece rejeitado** pelo oráculo — o item ECMWF TIGGE é irrelevante.
- **S2iD/GISAID** ficam em segundo plano: valor menor que SRAG/e-SUS.

## 4. O que NÃO muda (expectativa calibrada)

O **oráculo continua valendo**: mesmo um indicador perfeito de nível move a mediana do
MASE em ~0,4%. O ganho do SRAG deve aparecer em:

- **fase e recall de eventos** (ondas respiratórias),
- **alvo respiratório** (onde o sinal viral é diretamente causal),
- **componente epidêmico** da UTI/clínico — não na linha de base anual.

Ou seja: **A1 é a prioridade por ser o único sinal causal aberto**, mas a promessa é
modesta e deve ser testada com critério de parada (ganho < 5% → parar).

## 5. Plano concreto do A1 (aberto)

1. **Baixar** os CSVs de SRAG 2020–2024 (banco vivo) e o dicionário de dados.
2. **Agregar** para `srag_uti_adm` por `id_municipio` × semana (`DT_SIN_PRI`), com:
   - filtro de SRAG com UTI (`UTI == 1` / `DT_ENTUTI`),
   - classificação (`CLASSI_FIN`: COVID/influenza/outro),
   - **lag de publicação**: usar `DT_DIGITA` para medir o atraso e treinar só com
     registros disponíveis em `t−2`.
3. **Join** município → região de saúde (mapa IBGE já versionado).
4. **LGPD**: agregar na fronteira, suprimir `n < 5`, não persistir microdados com
   estabelecimento/data.
5. **Teste**: adicionar como feature opt-in (`--pandemic-features` ou similar) e rodar
   as folds 2020–2021 e 2022–2024, medindo ΔR², fase e MASE.
6. **Critério**: ΔR² UTI ≥ 0,20 **ou** fase ≤ 3 sem; MASE não pior. Senão, parar.

## 6. Reordenação final

| Ordem | Item | Acesso | Valor esperado |
| :--- | :--- | :--- | :--- |
| 1 | SRAG/SIVEP (piloto) | Aberto | Fase/eventos (incerto em MASE) |
| 2 | e-SUS Notifica | Aberto | Nowcast sindrômico |
| 3 | SINAN leptospirose | Aberto | Onda 2 |
| 4 | Vacinação | Aberto | Regime |
| 5 | CNES habilitações | Aberto | G3 na fonte |
| — | Wastewater/S2iD/GISAID/TIGGE | Humano | Adiar/descartar |

## 7. Artefatos

- Atualiza `POSSIBILIDADES-MELHORIA.md` e `IDEIAS-MELHORIA.md` quanto ao status do A1.
- Próximo passo: piloto SRAG com o critério acima.
