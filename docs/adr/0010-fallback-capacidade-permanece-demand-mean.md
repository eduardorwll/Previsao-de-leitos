# ADR-0010: fallback de capacidade permanece `demand_mean` (F33-c rejeitado)

- **Status:** REJECTED (promoção) / ACCEPTED (manter default)
- **Data:** 2026-11-28
- **Contexto:** F33 — higienização, diagnóstico CNES e experimento de capacidade

## Contexto

`attach_capacity` preenche `capacidade_sem` com a **média do alvo (demanda)** quando
a capacidade CNES é nula ou zero. Isso iguala capacidade à demanda média e, por
construção, mascara déficits — um defeito semântico, não um parâmetro de ajuste.

Implementamos `--capacity-fallback {demand_mean,capacity_median}` (default histórico
`demand_mean`) para testar a correção: usar a mediana da **própria capacidade**
positiva no treino, multiplicada pela escala do alvo.

## Critério (o mesmo dos experimentos anteriores)

Aceitar somente se **MASE não piorar em nenhum alvo** e **cobertura não cair**.

## Evidência (régua 6 folds, 2019–2024, `gbdt_conformal`)

| Alvo | MASE `demand_mean` | MASE `capacity_median` | Δ MASE | Pior fold | Coverage |
| :--- | ---: | ---: | ---: | ---: | ---: |
| UTI adulto | 0,9434 | **0,9423** | **−0,11%** | **1,1079 → 1,0851** | 0,7683 → 0,7676 |
| Clínico | 0,9243 | 0,9243 | 0,00% | igual | igual |
| Respiratório | 0,8662 | 0,8662 | 0,00% | igual | igual |

Fold a fold (UTI adulto): MASE melhora em **5 de 6** folds e empata no sexto;
coverage melhora em 3 e piora em 3 (máx −0,0012 em um fold).

**Determinismo:** as seeds 42/7/123 produzem resultados idênticos porque o GBDT
fixa `random_state=42` no registry — `--seed` afeta apenas o bootstrap, não o
ajuste. Não existe ruído entre seeds para amortecer a diferença de coverage.

## Decisão

**Rejeitar a promoção.** O critério de cobertura falha por **0,0006** (0,06 pp).
Ainda que o MASE melhore e o pior fold melhore 2,1%, promover uma mudança de
comportamento que falha um critério pré-registrado abriria precedente para
racionalização *post hoc* — exatamente o que a catraca existe para impedir.

O default permanece `demand_mean`. A flag `--capacity-fallback capacity_median`
fica como **candidato opt-in transparente**.

## Consequências e próximo passo

- O defeito semântico permanece **documentado e visível**, com correção pronta
  atrás de flag.
- Para promover com rigor, é necessário um **novo pré-registro com tolerância
  explícita** (ex.: coverage ≥ −0,005) e uma métrica primária definida antes da
  execução. Sem isso, a decisão continuaria sendo *post hoc*.
- Nenhuma mudança de comportamento entrou no caminho default.
