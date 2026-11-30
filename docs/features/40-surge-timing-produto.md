# F40 — Produtização do B3: flag de surto (timing do pico)

**Status:** concluído · **Data:** 2026-11-30 · **Escopo:** V1 (RS)
**Fronteira:** pesquisa; *not for patient care or live clinical use*

## O que é

`SurgeTimingModel` (`demand/surge_timing.py`) prevê **semanas até o pico** (argmax das
próximas 12 semanas do alvo suavizado) e emite uma **flag conservadora** de surto
(`weeks_to_peak ≤ 3`). Não é um modelo de ocupação: é um alerta de *timing*,
independente do campeão.

```bash
uv run --no-sync python scripts/run_surge_timing.py \
  --target uti_adulto --train-end 2023 --eval-year 2024
```

Saída: `reports/runs/surge_timing/surge_flags.csv` + `summary.json`.

## Desempenho (UTI adulto, treino ≤2023, avaliação 2024)

| Métrica | Valor |
| :--- | ---: |
| MAE de tempo (semanas) | **3,55** |
| Precisão da flag | **0,92** |
| Recall da flag | 0,16 |
| Semanas sinalizadas | 112 |
| Surtos reais | 652 |

**Leitura:** quando a flag dispara, **92% das vezes é um surto real** — é um alerta
conservador, com poucos falsos positivos, que cobre ~16% dos surtos. Não serve para
"prever todos os surtos"; serve para **não alarmar em falso**.

## Uso pretendido

- Camada de alerta complementar ao nowcast: "há um pico provável nas próximas 3 semanas?"
- **Nunca** substitui a previsão de ocupação nem decisão clínica.
- Pode ser recalculado semanalmente com o painel atualizado.

## Limitações

- Recall baixo por construção (o modelo é conservador).
- Em clínico o desempenho é pior (precisão ~0,21) — o timing do clínico não tem o mesmo
  padrão sazonal da UTI.
- O rótulo `weeks_to_peak` usa o futuro (é avaliação histórica); em produção, a flag é
  emitida sem rótulo, e a avaliação é retrospectiva.

## Artefatos

- `src/previsao_leitos/demand/surge_timing.py`
- `scripts/run_surge_timing.py`
- `tests/unit/test_demand_surge_timing.py`
- `reports/runs/surge_timing/`
