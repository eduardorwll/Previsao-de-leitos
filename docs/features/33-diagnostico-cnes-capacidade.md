# F33 — Diagnóstico da capacidade CNES (2020–2022)

**Status:** concluído (somente leitura) · **Data:** 2026-11-28 · **Escopo:** V1 (RS)

> Pesquisa e avaliação metodológica. **Not for patient care or live clinical use.**

## Pergunta

O gate G3 acusa ocupação de até **848%** da capacidade UTI-adulto. É *overcrowding*
real, lacuna de cobertura CNES ou escolha de denominador?

## Método

Sem alterar o painel: cruzei o censo SIH (estabelecimento × semana × especialidade)
com o CNES de leitos (estabelecimento × mês × categoria) e com o mapa
município→região do IBGE. Três definições de capacidade foram comparadas, todas
agregadas por região-mês (soma entre estabelecimentos) e medidas nas semanas do painel:

| Cenário | Capacidade | Racional |
| :--- | :--- | :--- |
| **S0** | `quantidade_sus` | definição atual do painel |
| **S1** | `quantidade_existente` | todos os leitos, SUS ou não |
| **S1b** | `sus` se > 0, senão `existente` | fallback conservador |

Sanidade: a capacidade do painel reproduz **S0 exatamente** (max |diferença| = 0,000
em 20.334 semanas).

## Achados

### 1. Cobertura: estabelecimentos com atividade UTI sem leito declarado

| Ano | Estabelecimentos com atividade | Sem cama `uti_adulto` no CNES | % | Leitos-dia/dia nesses |
| :--- | ---: | ---: | ---: | ---: |
| 2019 | 68 | 1 | 1,5% | 0,4 |
| **2020** | 88 | **16** | **18,2%** | 65,9 |
| **2021** | 98 | **25** | **25,5%** | **134,6** |
| 2022 | 91 | 6 | 6,6% | 17,8 |
| 2023 | 81 | 0 | 0,0% | 0,0 |
| 2024 | 81 | 0 | 0,0% | 0,0 |

Em 2021, **um quarto dos estabelecimentos** com atividade UTI adulto não declara
nenhuma cama `uti_adulto` — e eles concentram ~20% da demanda. O fenômeno é
**exclusivo de 2020–2022** e desaparece em 2023–2024.

### 2. Sensibilidade ao denominador (violações semanais > 130%)

| Cenário | 2020 | 2021 | 2022 | 2023 | 2024 | Total |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| S0 `sus` | 310 | 728 | 51 | 1 | 71 | **1.187** |
| S1b `sus`/`existente` | 176 | 455 | 13 | 1 | 44 | **710** (−40%) |
| S1 `existente` | 81 | 296 | 5 | 0 | 15 | **401** (−66%) |

Regiões com alguma violação em 2020–2022: **23/30 (S0)** → **17/30 (S1)**.
Mediana da razão em 2021: **1,56 (S0)** → **0,93 (S1)**.

### 3. Resíduo: atividade sem leito declarado

Mesmo em S1, 4 regiões seguem com violação em 2021. O pior caso é a
**Região 06 em 2021 (semanas 10–12)**: 8 leitos e ~475 diárias/semana (~68
pacientes/dia). A composição por estabelecimento explica:

| Estabelecimento | Diárias (3 sem.) | Leitos SUS | Leitos existentes |
| :--- | ---: | ---: | ---: |
| 2227762 | 605,9 | **ausente** | **ausente** |
| 2227932 | 553,4 | 8 | 8 |
| 2227665 | 233,8 | **ausente** | **ausente** |

Dois dos três estabelecimentos **faturam UTI adulto sem nenhuma cama declarada**
no CNES. Nenhum é hospital-escola. Isso não é corrigível por troca de denominador:
é inconsistência de declaração entre SIH e CNES.

## Conclusão

1. **Não é *overcrowding*.** É subcontagem/declaração inconsistente, concentrada
   em 2020–2022 e ausente em 2023–2024.
2. **A maior parte (~66%) é escolha de denominador**: `quantidade_sus` subestima
   a capacidade quando há leitos existentes não classificados como SUS.
3. **O resíduo (~34%) é declaração ausente**: estabelecimentos com produção UTI
   e nenhuma cama CNES. Não há conserto trivial — só documentação ou fonte
   alternativa.
4. **Critério de decisão proposto anteriormente** ("fechar >50% do déficit em
   ≥5 regiões"): **atendido por S1** (66% global; 23→17 regiões).

## Experimento A/B (executado em 2026-11-28)

Flag opt-in `--capacity-basis existing` (default `sus`), régua 6 folds, seed 42:

| Alvo | MASE `sus` | MASE `existing` | Δ MASE | Coverage `sus` | Coverage `existing` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| UTI adulto | **0,9434** | 0,9487 | **+0,56%** | 0,7683 | 0,7737 |
| UTI total | **0,9374** | 0,9481 | **+1,14%** | 0,7663 | 0,7651 |

**Veredito: REJEITADO.** O MASE piora nos dois alvos, falhando o critério
pré-registrado ("não piorar em nenhum alvo"). A cobertura de UTI adulto melhora
(+0,0054), mas a régua prioriza acurácia pontual. Decisão registrada em
[ADR-0009](../adr/0009-capacidade-permanece-sus.md); a flag permanece como
candidato opt-in transparente.

### F33-c — fallback de capacidade (rejeitado)

O fallback de `attach_capacity` usava a média do **alvo (demanda)** como capacidade
quando ela é nula/zero — defeito semântico. Testado com flag
`--capacity-fallback capacity_median`:

| Alvo | MASE `demand_mean` | MASE `capacity_median` | Δ | Pior fold | Coverage |
| :--- | ---: | ---: | ---: | ---: | ---: |
| UTI adulto | 0,9434 | **0,9423** | **−0,11%** | **1,1079 → 1,0851** | 0,7683 → 0,7676 |
| Clínico / Resp. | 0,9243 / 0,8662 | iguais | 0,00% | igual | igual |

MASE melhora em 5 de 6 folds (empata no sexto), mas a cobertura cai 0,0006 —
o critério pré-registrado falha e a promoção é **rejeitada**
([ADR-0010](../adr/0010-fallback-capacidade-permanece-demand-mean.md)). O defeito
fica documentado e a correção disponível atrás de flag.

## Recomendação original (histórico)

**Não alterar o painel agora.** Trocar a definição de capacidade muda uma feature
estática do campeão e a normalização dos calibradores (AgACI/SPCI), então é um
**experimento**, não uma correção:

1. Construir painel v3.1 apenas com `capacidade_sem = existente` (S1) — mudança
   isolada, seed e splits congelados.
2. Régua A/B 6 folds contra o campeão; aceitar somente se **MASE não piorar** em
   nenhum alvo (catraca) e a cobertura não cair.
3. Registrar em ADR; se rejeitado, manter S0 e documentar a limitação.

Enquanto isso, o G3 continua `FAIL` — corretamente: 1,01% de lacunas e 848% de
razão são sinais reais, agora com causa conhecida.
