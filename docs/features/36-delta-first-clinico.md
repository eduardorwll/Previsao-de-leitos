# F36 — Delta-first exógeno no clínico (rejeitado) e o achado de complementaridade

**Status:** concluído · **Data:** 2026-11-28 · **Escopo:** V1 (RS)
**Fronteira:** pesquisa; *not for patient care or live clinical use*

## 1. Hipótese

O campeão (`gbdt_agaci`) já modela o **delta** internamente, mas usa `y_origin`,
`y_roll4`, `y_roll12` e `y_dev_roll12` como features. A hipótese: remover essas
âncoras força o modelo a extrair sinal de chuva/API e melhora a habilidade sobre a
mudança (`ΔR²`), que é o eixo fraco do clínico.

## 2. Desenho e critério pré-registrado

- **Candidato:** `delta_first` — mesma arquitetura (`ExogenousDeltaForecaster`),
  features exógenas apenas (âncoras removidas).
- **Régua:** 6 folds, 2019–2024, `clinico`.
- **Aceitação:** `ΔR²` mediano ≥ **0,25** (campeão: 0,225) **e** MAE não pior em
  **nenhuma** fold.

## 3. Resultado

| Modelo | MASE mediano | ΔR² mediano | Acerto de sinal | MAE pooled |
| :--- | ---: | ---: | ---: | ---: |
| Campeão `gbdt_agaci` | **0,924** | **0,225** | **0,648** | **84,6** |
| `delta_first` | 0,971 | 0,160 | 0,564 | 86,5 |

MAE por fold (campeão → delta-first):
`2019 61,7 → 70,4` · `2020 89,3 → 88,0` · `2021 103,4 → 96,5` · `2022 66,1 → 72,6` ·
`2023 59,7 → 68,2` · `2024 127,3 → 123,3`.

**Veredito: REJEITADO.** Falha nos dois critérios: ΔR² abaixo do piso e MAE pior
em 3 de 6 folds. O sinal exógeno sozinho não substitui a dinâmica autorregressiva.

## 4. Achado colateral: o sinal é complementar, não substituto

Um **blend fixo** `pred = (1−w)·campeão + w·delta_first` foi avaliado como diagnóstico:

| w (peso do delta) | MAE pooled | ΔR² | Sinal |
| ---: | ---: | ---: | ---: |
| 0,00 (campeão) | 84,59 | 0,119 | 0,646 |
| 0,25 | 82,46 | 0,150 | 0,645 |
| **0,40** | **81,94** | 0,160 | 0,642 |
| 0,50 | 81,97 | **0,162** | 0,636 |
| 1,00 (delta) | 86,51 | 0,130 | 0,567 |

O blend em `w=0,4` melhora o MAE pooled em **3,1%** e o ΔR² de 0,119 para 0,160,
mas **piora 3 folds** (2019, 2022, 2023) e melhora justamente as folds de regime
difícil (2020, 2021, 2024).

**Isso não é promovível** pelo critério vigente (MAE não pior em nenhuma fold).
É evidência de que o peso ótimo **depende do regime** — o que sugere um
empilhamento condicional, não um peso fixo.

## 5. O que aprendemos

1. O sinal exógeno do clínico existe e é real (um modelo só com chuva/API bate a
   âncora em ~4,7%), mas é menor que a dinâmica autorregressiva.
2. Substituir a âncora **piora**; combinar **melhora na média**, mas não de forma
   uniforme entre folds.
3. O próximo passo defensável é um **stacking condicional** (peso aprendido de
   features exógenas/regime), com critério pré-registrado de MAE não pior em
   nenhuma fold **e** ΔR² ≥ 0,25. Sem isso, não promove.

## 6. Artefatos

- `ExogenousDeltaForecaster` em `demand/models.py` (candidato opt-in `delta_first`).
- Testes: `tests/unit/test_demand_delta_first.py`.
- Régua: `reports/runs/f36_clinico` e `reports/runs/blend2`.
- Decisão registrada em `RESULTADOS-NEGATIVOS` (F36).
