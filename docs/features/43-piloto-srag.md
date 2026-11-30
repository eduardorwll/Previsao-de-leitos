# F43 — Piloto SRAG (SIVEP-Gripe): resultado real

**Status:** concluído · **Data:** 2026-11-30 · **Escopo:** V1 (RS)
**Fronteira:** pesquisa; *not for patient care or live clinical use*

## 1. Aquisição (aberta, sem intervenção humana)

- Fonte: OpenDataSUS / SIVEP-Gripe, Parquet anual (2019–2024).
- 6 arquivos, **291 MB**, baixados para `data/raw/srag/` (gitignored).
- Microdados anonimizados; nenhum dado pessoal persistido.

## 2. Construção da série

`scripts/build_srag_region_week.py`:

- Filtro: residentes no RS (`CO_MUN_RES` começa com `43`) **e** `UTI == 1`.
- **67.581** registros com UTI (2019–2024), agregados em **6.786** semanas-região.
- Join município (6 dígitos) → região de saúde (mapa IBGE versionado): **0 sem região**.
- Saída: `data/processed/srag_uti_region_week.parquet` (gitignored).

### Lag de publicação

| Métrica | Valor |
| :--- | ---: |
| Mediana (`DT_DIGITA − DT_SIN_PRI`) | **10 dias** |
| p90 | **25 dias** |

Ou seja: no `t−2` do modelo, uma fração relevante dos casos ainda não está digitada.

## 3. Sinal

Correlação entre SRAG-UTI (por semana de sintoma) e ocupação UTI do painel:

| Escopo | Correlação |
| :--- | ---: |
| Pooled 2019–2024 | 0,598 |
| 2020 | **0,841** |
| 2021 | **0,740** |
| 2022 | 0,675 |
| 2023 | 0,826 |
| 2024 | **0,841** |

Há sinal real dentro do ano. A pergunta é se ele **acrescenta** ao modelo ancorado.

## 4. Teste decisivo (ΔR² da mudança)

Modelo causal (features ≤ t, alvo `y_(t+2) − y_t`), com SRAG no oráculo (sem lag) e
com defasagem de publicação (`srag_lag2`):

**UTI adulto**

| Ano | Base | +SRAG oráculo | +SRAG lag2 |
| :--- | ---: | ---: | ---: |
| 2020 | −0,117 | −0,117 | −0,117 |
| 2021 | −0,138 | −0,161 | −0,138 |
| 2022 | 0,073 | **0,155** | **0,123** |
| 2023 | 0,061 | −0,026 | **0,121** |
| 2024 | 0,052 | 0,016 | 0,029 |

**Respiratório**

| Ano | Base | +SRAG oráculo | +SRAG lag2 |
| :--- | ---: | ---: | ---: |
| 2021 | 0,232 | 0,175 | 0,188 |
| 2022 | 0,220 | 0,223 | 0,221 |
| 2023 | 0,205 | 0,221 | 0,222 |
| 2024 | 0,177 | 0,172 | 0,179 |

## 5. Veredito: **rejeitado**

1. **Estrutural:** o SRAG só existe em escala a partir de 2020. As folds **2020 e 2021
   treinam até 2018/2019** — não há histórico para o modelo aprender. Justamente as
   folds que motivaram o exercício são as que **não podem** usar a feature.
2. **Onde há histórico (2022+), o ganho é misto:** positivo em 2022, contraditório em
   2023 (oráculo pior, lag2 melhor) e nulo/negativo em 2024.
3. **Lag de publicação** (mediana 10 dias, p90 25) corrói o lead.
4. **Respiratório não melhora:** o componente epidêmico já é capturado pela
   autorregressão (ΔR² ~0,2).

## 6. O que isso significa

O SRAG era a **última alavanca causal aberta**. O piloto mostrou que, com dados reais,
ela **não resolve o nowcast** — nem na métrica, nem nas folds onde importaria. Isso
fecha a linha de "adicionar sinal viral" para o V1.

O nowcast está no seu **limite informacional** com os dados existentes. O produto
defensável continua sendo: previsão calibrada de curto prazo + flag de surto (B3),
comunicada como nowcast, não como antecipação.

## 7. Artefatos

- `scripts/build_srag_region_week.py` (reprodutível)
- `data/raw/srag/` (291 MB, gitignored) e `data/processed/srag_uti_region_week.parquet`
- Perfil de lag em `.profile.json`
