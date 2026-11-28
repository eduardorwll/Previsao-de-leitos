# F38 — Análise G1/G3, prova forense da âncora e B1+B2

**Status:** concluído · **Data:** 2026-11-28 · **Escopo:** V1 (RS)
**Fronteira:** pesquisa; *not for patient care or live clinical use*

## 1. Redução do VIF no G1 (colinearidade)

O gate G1 (VIF máximo) está em **FAIL = 12,99** sobre as 11 features do campeão. O
culpado é uma **família colinear de estáticas derivadas do MapBiomas**, centrada em
`indice_aterro_varzea`:

| Par correlacionado | r |
| :--- | ---: |
| `indice_aterro_varzea` × `frac_urbano` | +0,93 |
| `indice_aterro_varzea` × `frac_area_polder_regiao` | +0,85 |
| `indice_aterro_varzea` × `perda_banhado_rel` | +0,82 |
| `indice_aterro_varzea` × `expansao_urbana_rel` | +0,78 |
| `indice_aterro_varzea` × `exposicao_aterro_ativa` | +0,81 |
| `prob_enchente_f03_oof` × `severidade_hidro_f03_oof` | +0,86 |

**Proposta:** remover `indice_aterro_varzea`, `exposicao_aterro_ativa` e
`severidade_hidro_f03_oof` (um índice composto, um índice derivado e uma das duas
saídas do modelo F03). Resultado medido:

| Conjunto | VIF máximo | Status |
| :--- | ---: | :--- |
| Campeão (11 features) | 12,99 | FAIL |
| Reduzido (8 features) | **2,05** | **PASS** |

Todos os VIF individuais ficam ≤ 2,05. **Isso é uma mudança de feature** — exige
régua A/B antes de adotar (não é correção gratuita).

## 2. G3 (razão de ocupação) não é VIF — é dado

O G3 mede a razão de ocupação, não colinearidade. A razão máxima **8,48×** não cai
com o denominador `existente` (continua 8,48×): o caso extremo (Região 06/2021) tem
`sus == exist == 8` leitos. A causa é **estabelecimentos que faturam UTI sem declarar
cama no CNES** (F33). Redução real exige corrigir o vocabulário `categoria_leito` do
CNES ou imputar habilitações COVID — não é ajuste de gate.

## 3. Prova forense: a previsão copia a semana anterior

| Alvo | corr(pred, y_origin) | corr(pred, observado) | corr(y_origin, observado) | ΔR² |
| :--- | ---: | ---: | ---: | ---: |
| UTI adulto | **0,9993** | 0,9955 | 0,9955 | **−0,001** |
| Clínico | 0,9988 | 0,9957 | 0,9951 | 0,119 |

O número-chave: **`corr(pred, y_origin) > corr(pred, observado)`**. A previsão está,
literalmente, mais próxima do valor de duas semanas atrás do que do que realmente
aconteceu. Em UTI, o ΔR² é negativo — não há previsão da mudança; em clínico, há um
sinal fraco (ΔR² 0,119). Isso confirma o F35 e refuta a leitura "as curvas se
parecem porque o modelo acerta".

## 4. B1+B2 — empilhamento P50 com gate de volatilidade e intervalos AgACI

Implementado `stacked_delta_agaci` (`RegimeStackedAgaciForecaster`): P50 empilhado
campeão×delta, com peso aplicado apenas em semanas de alta volatilidade, mantendo os
intervalos do AgACI.

| Modelo | MASE | ΔR² | Cobertura | Sinal |
| :--- | ---: | ---: | ---: | ---: |
| Campeão `gbdt_agaci` | 0,9243 | 0,2254 | 0,8282 | 0,648 |
| `stacked_delta_agaci` | **0,9109** | **0,2408** | 0,8282 | 0,647 |

MAE por fold (campeão → stacked): `2019 61,7→61,7` · `2020 89,3→87,1` ·
`2021 103,4→96,1` · `2022 66,1→66,3` · `2023 59,7→59,9` · `2024 127,3→126,5`.

**Veredito: REJEITADO** pelo critério pré-registrado — o ΔR² (0,241) fica 0,009 abaixo
do piso de 0,25 e o MAE piora em duas folds (2022 e 2023) por 0,2 leitos/semana.

### O que o B1+B2 demonstrou

- **B1 funcionou:** a cobertura voltou a 0,8282 (idêntica ao campeão), resolvendo a
  queda do F37.
- **B2 funcionou em parte:** o gate de volatilidade concentrou o ganho nas semanas de
  choque (2020, 2021), sem degradar a cobertura.
- **Ganho real de MASE** (0,9243 → 0,9109, −1,45%) e de ΔR² (+0,015) — os maiores da
  série, mas ainda insuficientes e não uniformes.

## 5. Próximos passos

1. **F38b — reduzir features do G1** (3 remoções) e rodar a régua A/B; critério: MASE
   não pior e ΔR² não cai. Se passar, o G1 vira PASS sem custo de acurácia.
2. **Refinar o B1+B2:** ajustar o gate (janela de volatilidade, peso por região) ou
   adicionar o sinal SRAG — hoje o ganho de ΔR² está no limite do critério.
3. **G3:** corrigir na fonte (CNES), não no gate.

## 6. Artefatos

- `RegimeStackedAgaciForecaster` em `demand/models.py`; candidato `stacked_delta_agaci`.
- Testes: `tests/unit/test_demand_delta_first.py`.
- Régua: `reports/runs/f37b_clinico`.
- Registro: `RESULTADOS-NEGATIVOS` (F37b).

## 7. F38b — remover features colineares (rejeitado)

Testado remover `indice_aterro_varzea`, `exposicao_aterro_ativa` e
`severidade_hidro_f03_oof` (VIF 12,99 → 2,05). Régua 6 folds, 3 alvos:

| Alvo | MASE base | MASE sem 3 features | ΔR² base | ΔR² sem 3 |
| :--- | ---: | ---: | ---: | ---: |
| UTI adulto | 0,9434 | 0,9406 | 0,078 | **0,059** |
| Clínico | 0,9243 | **0,9302** | 0,225 | 0,226 |
| Respiratório | 0,8662 | 0,8638 | 0,189 | 0,195 |

**Veredito: REJEITADO.** MASE piora em clínico (+0,6%) e ΔR² cai em UTI (−24%
relativo). **Colinearidade ≠ redundância**: as estáticas são colineares porque medem
a mesma exposição geográfica, mas carregam sinal útil. O FAIL do G1 é estrutural
(N_eff = 30 regiões) e **não deve ser corrigido removendo features** — o correto é
aceitá-lo como diagnóstico, ou regularizar (ridge), ou restringir o gate às features
dinâmicas. Código revertido; modelo inalterado.
