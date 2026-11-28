# ADR-0009: A capacidade permanece `quantidade_sus` (rejeição da base `existente`)

- **Status:** REJECTED (experimento) / ACCEPTED (decisão de manter o status quo)
- **Data:** 2026-11-28
- **Contexto:** F33 — higienização e diagnóstico CNES

## Contexto

O gate G3 acusou ocupação de até **848%** da capacidade UTI-adulto. O diagnóstico
(`docs/features/33-diagnostico-cnes-capacidade.md`) mostrou que não é *overcrowding*:

- em 2021, **25 de 98 estabelecimentos** com atividade UTI adulto não declaram cama
  `uti_adulto` no CNES;
- trocar o denominador de `quantidade_sus` para `quantidade_existente` reduz as
  violações semanais de **1.187 → 401 (−66%)** e as regiões afetadas de **23 → 17**.

Isso motivou o experimento: usar todos os leitos existentes como capacidade do modelo
(`capacidade_sem`), via flag opt-in `--capacity-basis existing`.

## Critério de aceitação (pré-registrado)

Aceitar **somente** se:

1. MASE **não piorar** em nenhum alvo; **e**
2. a cobertura conformal **não cair**.

## Evidência (régua 6 folds, 2019–2024, `gbdt_conformal`, seed 42)

| Alvo | MASE `sus` | MASE `existing` | Δ | Pior fold `sus` | Pior fold `existing` | Coverage `sus` | Coverage `existing` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| UTI adulto | **0,9434** | 0,9487 | **+0,56%** | 1,1079 | **1,1011** | 0,7683 | **0,7737** |
| UTI total | **0,9374** | 0,9481 | **+1,14%** | **1,1046** | 1,1053 | **0,7663** | 0,7651 |

## Decisão

**Rejeitar a troca de base.** O MASE piora nos dois alvos; o critério 1 falha, e o
critério 2 falha em UTI total. A melhora de cobertura em UTI adulto (+0,0054) não
compensa a perda de acurácia pontual — a régua prioriza MASE.

O default permanece `capacity_basis="sus"`. A flag `--capacity-basis existing` é
mantida como **candidato opt-in transparente** (não promovido, fora do caminho
default), para reprodutibilidade e para o V2, onde a base de capacidade pode diferir.

## Consequências

- O G3 continua `FAIL` — corretamente, com causa conhecida e documentada.
- A dívida de dado (estabelecimentos que faturam UTI sem declarar cama) permanece
  aberta; não é corrigível por denominador.
- **Defeito adicional identificado (não corrigido aqui):** o fallback de
  `attach_capacity` usa a média do **alvo (demanda)** como capacidade quando a
  capacidade é nula/zero (`demand/modeling.py`), o que iguala capacidade à demanda
  média e mascara déficits. É constante entre os braços deste experimento, mas
  merece um experimento próprio.
- Bases `existing` só existem para alvos UTI (`cnes_uti_exist_leitos`); clínico e
  respiratório não têm coluna equivalente no painel.
