# F39 — B3 (timing do pico), B5 (tendência curta) e B4 (multi-horizonte)

**Status:** concluído · **Data:** 2026-11-28 · **Escopo:** V1 (RS)
**Fronteira:** pesquisa; *not for patient care or live clinical use*

Objetivo: atacar diretamente o defeito do nowcast (ΔR² ≈ 0 e fase 4,5–6,2 sem).

## B3 — Timing do pico (marginal)

Tarefa causal: prever `semanas_até_o_pico` (argmax dos próximos 12 semanas do alvo
suavizado), com features ≤ t.

| Ano | MAE base (constante) | MAE modelo | Recall@3 | Precisão@3 |
| :--- | ---: | ---: | ---: | ---: |
| 2019 | 3,60 | **2,86** | 0,37 | 1,00 |
| 2020 | 4,58 | **3,77** | 0,36 | 0,70 |
| 2021 | 3,50 | **3,45** | 0,09 | 0,75 |
| 2022 | 3,66 | **3,47** | 0,13 | 0,94 |
| 2023 | 3,59 | **3,20** | 0,21 | 0,93 |

**Veredito: marginal.** O modelo reduz o erro de tempo em ~15–20% sobre a linha de base,
mas o erro absoluto continua em 3–4 semanas. Como *flag* de "pico em até 3 semanas",
tem **precisão alta (0,70–1,00)** e **recall baixo (0,09–0,37)** — é um alerta
conservador (poucos falsos positivos), que pode ter valor operacional, mas não reduz
diretamente a fase do modelo de nível sem integração adicional.

## B5 — Features de tendência curta (rejeitado)

Hipótese: adicionar `d1 = y_t − y_{t−1}` e `d3 = y_t − y_{t−3}` ao campeão.

**Armadilha de vazamento:** uma primeira versão calculou as médias móveis na
semana-alvo (incluindo o próprio alvo) e produziu ΔR² irreal de 0,5–0,86. Refazendo
com alinhamento causal (features ≤ t, alvo t+2), o ganho **desaparece**:

| Ano | ΔR² base | ΔR² base+tendência (UTI) |
| :--- | ---: | ---: |
| 2020 | 0,087 | 0,055 |
| 2022 | 0,109 | 0,137 |
| 2024 | −0,077 | −0,119 |

**Veredito: rejeitado.** As features de tendência curta não melhoram a mudança de forma
confiável — o campeão já tem nível (`y_roll4`, `y_roll12`) e momento (`y_dev_roll12`).
O resultado serve de alerta metodológico: **médias móveis na semana-alvo vazam o alvo**.

## B4 — Multi-horizonte direto (rejeitado)

ΔR² da mudança em cada horizonte (causal, pooled 2019–2024):

| h | ΔR² clínico | ΔR² UTI |
| ---: | ---: | ---: |
| 1 | 0,005 | 0,035 |
| 2 | 0,021 | 0,028 |
| 3 | 0,065 | 0,039 |
| 4 | 0,069 | 0,035 |
| 6 | 0,117 | 0,015 |

**Veredito: rejeitado.** Em UTI a mudança é **imprevisível em qualquer horizonte**
(ΔR² ≈ 0,03). Em clínico, a mudança fica levemente mais previsível em h = 3–6
(0,07–0,12), mas é **reversão à média sazonal**, não antecipação de surto. Treinar
modelos diretos por horizonte não cria habilidade que não existe no dado.

## Conclusão

B3+B5+B4 somam-se aos dez experimentos anteriores: **a mudança de ocupação em 1–6
semanas não é previsível com as features disponíveis** (chuva, API, exposição,
tendência). O único sinal exógeno com habilidade (clínico, chuva) já está no campeão.
O defeito do nowcast é **informativo**, não de modelagem — confirma o F35 e a
recalibração do SIVEP/wastewater como única alavanca causal ainda não testada.

## Artefatos

- Análises offline (não promovidas): B3 (timing), B5 (tendência), B4 (horizontes).
- Registro em `RESULTADOS-NEGATIVOS`.
