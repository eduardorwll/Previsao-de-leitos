# F47 — Benchmark por ano: possibilidade e aplicabilidade

**Status:** estudo + artefato implementado · **Data:** 2026-11-30 · **Escopo:** V1 (RS)
**Fronteira:** pesquisa; *not for patient care or live clinical use*

## 1. Pergunta

Vale a pena avaliar o benchmark **ano a ano**, em vez de apenas pela mediana entre folds?

## 2. Possibilidade (viabilidade)

- A régua **já calcula** métricas por fold (`backtest_folds.csv`): MASE, cobertura,
  ΔR², sinal, fase, WMAPE.
- **Implementado:** cada run passa a gravar `backtest_per_year.csv`
  (`eval_year × candidate` com MASE, cobertura, ΔR² e fase).
- **Custo:** baixo. Um benchmark de 4 candidatos × 7 folds × 1 alvo roda em ~5 s
  (GBDT/ridge/persistência). O custo dominante é o treino por fold, que já existe.

## 3. Achados (2019–2025, 4 candidatos, 3 alvos)

### UTI adulto — ranking estável, mas com regime

| Ano | gbdt_agaci | ridge | persistência |
| ---: | ---: | ---: | ---: |
| 2019 | **0,819** | 0,863 | 1,000 |
| 2020 | 1,084 | 1,123 | **1,000** |
| 2021 | 1,065 | 1,180 | **1,000** |
| 2022 | **0,902** | 0,909 | 1,000 |
| 2023 | **0,893** | 0,947 | 1,000 |
| 2024 | **0,984** | 0,997 | 1,000 |
| 2025 | **0,991** | 0,993 | 1,000 |

O campeão perde para a persistência em **2 de 7 anos** (2020/2021) — a mediana (0,943)
esconde isso.

### Clínico — estável, exceto 2021

O campeão vence em 6 de 7 anos; perde em 2021 (1,019 vs 1,000).

### Respiratório — **ranking instável**

| Ano | gbdt_agaci | ridge |
| ---: | ---: | ---: |
| 2021 | 0,865 | **0,858** |
| 2022 | 0,898 | **0,869** |
| 2023 | 0,869 | **0,860** |
| 2025 | 0,866 | **0,859** |

O **ridge simples vence o campeão em 4 dos 7 anos** no respiratório. A mediana agregada
não revela isso.

## 4. Aplicabilidade

| Uso | Veredito |
| :--- | :--- |
| **Diagnóstico de regime** (onde o modelo perde) | ✅ Alto valor |
| **Transparência** (não esconder anos ruins na mediana) | ✅ Alto valor |
| **Seleção de modelo por ano** | ❌ Não — overfitting, n pequeno, comparações múltiplas |
| **Promoção de campeão** | ❌ Manter no agregado (mediana + pior fold + ΔR²) |
| **Comunicação** | ✅ Tabela/figura por ano no relatório |

## 5. Riscos

- **n pequeno por ano:** 30 regiões × 52 semanas; 1 fold por ano.
- **Fase ruidosa:** o erro de fase em fold única varia muito (ex.: 11,9 sem. em 2025).
- **Comparações múltiplas:** escolher o melhor por ano infla o falso positivo.
- **Mudança de regime:** um ano não representa o seguinte (pandemia).

## 6. Recomendação

1. **Manter** o artefato `backtest_per_year.csv` em todo run (feito).
2. **Adicionar ao relatório** uma tabela e uma figura por ano (small multiples/heatmap),
   com a ressalva de que é diagnóstico, não seleção.
3. **Pré-registrar:** a promoção continua no agregado; o por-ano **não** pode escolher
   modelo. Se um modelo perde em um ano, isso é registrado, não corrigido por seleção.
4. **Critério de leitura:** reportar mediana **e** pior ano **e** nº de anos em que o
   campeão perde para a persistência.

## 7. Artefatos

- `backtest_per_year.csv` (novo) em cada run.
- Este estudo; a figura/tabela no relatório fica como próximo passo.
