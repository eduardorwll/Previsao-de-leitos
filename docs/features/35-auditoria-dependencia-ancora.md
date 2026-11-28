# F35 — Auditoria de dependência da âncora: há previsão real?

**Status:** concluído · **Data:** 2026-11-28 · **Escopo:** V1 (RS)
**Fronteira:** pesquisa; *not for patient care or live clinical use*

## 1. Pergunta

As trajetórias ex-ante parecem espelhar os leitos observados. Isso é previsto porque o modelo
**antecipa** a ocupação, ou porque ele apenas repete a ocupação de duas semanas antes (`y_origin`)?

## 2. Método

O painel entrega ao modelo `y_origin`, `y_roll4`, `y_roll12` e `y_dev_roll12` como features
(`demand/datasets.py`). Portanto o modelo é, por construção, **ancorado**. A auditoria mede
quanto ele acrescenta além da âncora:

- **R²(obs ~ y_origin)** vs **R²(obs ~ pred)**: variância explicada pela âncora e pelo modelo.
- **Correção mediana** `|pred − y_origin| / y_origin`.
- **corr(Δpred, Δreal)** e **R² do delta**: habilidade em prever a *mudança*, não o nível.
- **Acerto de sinal** do delta (50% = moeda).
- **Ganho de MAE** sobre a persistência e **Diebold–Mariano** com HAC (lag 4).
- **Teste de horizonte** h = 1, 2, 3, 4, 6 semanas, contra persistência e climatologia.

## 3. Resultado (6 folds, 2019–2024)

| Alvo | R² âncora | R² modelo | ΔR² | Correção mediana | corr(Δ) | R²(Δ) | Sinal | Ganho MAE | DM |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **UTI adulto** | 0,9910 | 0,9910 | **0,00 pp** | 5,4% | 0,193 | **3,7%** | 60,7% | **+1,9%** | −2,23 |
| Clínico | 0,9902 | 0,9914 | +0,12 pp | 4,7% | 0,365 | 13,4% | 64,1% | +7,4% | −7,27 |
| Respiratório | 0,8219 | 0,8552 | +3,34 pp | 29,1% | 0,474 | 22,5% | 63,9% | +12,9% | −16,18 |

Ganho de MAE por fold (UTI adulto):
`2019 +17,8% · 2020 −9,5% · 2021 −5,9% · 2022 +9,8% · 2023 +10,5% · 2024 +1,6%`.

### Teste de horizonte (UTI adulto)

| h | MAE modelo | MAE persistência | MASE mediana | corr(Δ) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 15,0 | 15,2 | 0,958 | 0,22 |
| 2 | 21,1 | 21,5 | 0,943 | 0,29 |
| 3 | 24,1 | 25,1 | 0,928 | 0,32 |
| 4 | 26,5 | 27,6 | 0,935 | 0,29 |
| 6 | 30,7 | 32,1 | 0,936 | 0,31 |

A climatologia regional tem MAE ~77 — o modelo está muito longe dela, mas seu erro **cresce com o
horizonte** (15 → 31). A vantagem sobre a persistência aumenta porque a persistência degrada mais
rápido, não porque o modelo antecipe o futuro.

## 4. Veredito

**A suspeita está correta para UTI adulto.** O modelo não acrescenta variância explicada (ΔR² = 0,00 pp),
corrige a âncora em apenas 5,4% e explica **3,7% da mudança** semana a semana. É um **nowcast
calibrado**, não uma antecipação: a semelhança visual com o observado é a autocorrelação de 2 semanas
(corr ≈ 0,995), não habilidade preditiva.

**A suspeita é parcialmente correta para clínico** (13,4% da variância do delta, ganho de 7,4%,
significativo) e **incorreta para respiratório** (22,5% do delta, +3,3 pp de R², ganho de 12,9%,
ganho positivo em todas as folds).

O ganho de MASE mediano (0,943) **superestima** a habilidade: o ganho de MAE pooled é 1,9% em UTI,
e nas folds pandêmicas o modelo é **pior** que a persistência (−9,5% em 2020, −5,9% em 2021).

## 5. Implicações

1. **Vocabulário:** para UTI, o correto é “nowcast de 2 semanas com correção calibrada”, não
   “previsão de demanda”. Para respiratório, “previsão de curto prazo” é defensável.
2. **Métrica da régua:** MASE mediano não basta. Adicionar **ΔR²** e **acerto de sinal** ao
   sumário do backtest, para que a habilidade real não seja mascarada pela âncora.
3. **Critério de “previsão real” (pré-registro sugerido):** ΔR² ≥ 0,20 **e** erro de fase ≤ 2
   semanas. Hoje: UTI reprova; clínico e respiratório também reprovam em fase.
4. **Produto:** a banda calibrada (AgACI) tem valor operacional mesmo sem antecipação — ela diz
   “quanto pode variar”, não “o que vai acontecer”.
5. **Onde investir:** apenas indicadores líderes (SRAG/wastewater) podem mudar o ΔR² da UTI.

## 6. Instrumentação (implementada)

A régua agora calcula, por fold e por candidato:

- **`delta_r2`** = `1 − SSE(d_real − d_pred) / SSE(d_real)`, com `d = valor − y_origin`.
  O denominador é o baseline de “não mudar” (persistência): 0 = nenhuma habilidade sobre a mudança.
- **`sign_hit`** = fração de semanas em que o sinal da mudança prevista coincide com o observado
  (exclui mudanças nulas).

O sumário expõe `delta_r2_median` e `sign_hit_median` (mediana entre folds). Medido em 2026-11-28:

| Alvo | MASE mediano | `delta_r2_median` | `sign_hit_median` |
| :--- | ---: | ---: | ---: |
| UTI adulto | 0,943 | **0,078** | 0,627 |
| Clínico | 0,924 | **0,225** | 0,648 |
| Respiratório | 0,866 | **0,189** | 0,697 |

> **Nota de agregação:** os valores *pooled* (todos os folds juntos) são 3,7% / 13,4% / 22,5%;
> a mediana entre folds é mais generosa porque folds pequenos pesam igual. Os dois devem ser
> lidos juntos — a mediana responde “em uma fold típica”, o pooled responde “no volume total”.

## 7. Próximo passo sugerido

- Reavaliar o texto do relatório: separar explicitamente “nível (nowcast)” de “mudança (previsão)”.
- Manter a catraca sobre MASE, mas **adicionar ΔR² como gate secundário** para qualquer novo modelo
  que se proponha a “antecipar” a demanda.
