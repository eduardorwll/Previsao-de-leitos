# F37 — Stacking condicional campeão × delta-first (rejeitado)

**Status:** concluído · **Data:** 2026-11-28 · **Escopo:** V1 (RS)
**Fronteira:** pesquisa; *not for patient care or live clinical use*

## 1. Hipótese

O F36 mostrou que o sinal exógeno do clínico é **complementar** ao campeão: um blend
fixo melhorou o MAE pooled em 3,1%, mas piorou folds isoladas. A hipótese do F37:
escolher o peso `w` **no ano de calibração** (nunca na avaliação) captura a
dependência de regime e melhora sem sacrificar folds.

## 2. Desenho

- **Candidato:** `stacked_delta` — treina o GBDT ancorado e o delta-first exógeno no
  mesmo split; escolhe `w ∈ {0; 0,1; …; 0,6}` minimizando o MAE do P50 no ano de
  calibração; prevê `(1−w)·campeão + w·delta`.
- **Régua:** 6 folds, 2019–2024, `clinico`.
- **Critério pré-registrado:** MAE **não pior em nenhuma fold** e ΔR² mediano ≥ 0,25.

## 3. Resultado

| Modelo | MASE mediano | ΔR² mediano | Sinal | Cobertura |
| :--- | ---: | ---: | ---: | ---: |
| Campeão `gbdt_agaci` | 0,9243 | 0,2254 | 0,648 | 0,828 |
| `stacked_delta` | **0,9219** | **0,2384** | 0,640 | 0,763 |

MAE por fold (campeão → stacked):
`2019 61,7 → 61,8` · `2020 89,3 → 87,4` · `2021 103,4 → 94,8` · `2022 66,1 → 67,5` ·
`2023 59,7 → 59,9` · `2024 127,3 → 127,3`.

**Veredito: REJEITADO.** O ΔR² (0,238) fica abaixo do piso (0,25) e o MAE piora em
três folds — duas delas por margens mínimas (0,1 e 0,2), mas o critério é estrito.

## 4. O que o resultado mostra

1. A direção está certa: o stacking melhora a **mediana** de MASE e ΔR² e reduz
   fortemente o erro nas folds pandêmicas (2020: −1,9; 2021: −8,6).
2. O peso escolhido na calibração é conservador e **não uniformemente benéfico**:
   em anos calmos, o delta-first acrescenta ruído.
3. A cobertura caiu (0,763 vs 0,828) porque o empilhamento usa conformal estático,
   não AgACI. Uma variante futura deve empilhar **apenas o P50** e manter a camada
   de intervalos do AgACI.

## 5. Próximo passo (se houver)

- Empilhar somente o P50 (intervalos do AgACI) para não perder cobertura.
- Peso condicionado a uma variável de regime explícita (volatilidade recente),
  com **um** parâmetro e validação no ano anterior.
- Critério mantido: nenhuma fold pior **e** ΔR² ≥ 0,25. Sem isso, encerrar a linha
  do clínico e priorizar SIVEP.

## 6. Artefatos

- `StackedDeltaForecaster` em `demand/models.py`; candidato `stacked_delta`.
- Testes em `tests/unit/test_demand_delta_first.py`.
- Régua: `reports/runs/f37_clinico`.
- Registro em `RESULTADOS-NEGATIVOS` (F37).
