# ADR-0012: Promoção de `gbdt_agaci` como campeão (camada adaptativa de intervalos)

- **Status:** ACCEPTED
- **Data:** 2026-11-30
- **Contexto:** F13 / F34 / Onda 1 (`reports/runs/v20_clean_baseline`)

## Contexto

O modelo `gbdt_conformal` (baseado em `QuantileGBDTForecaster` com calibração conformal
estática no ano `y-1`) apresentava subcobertura sistemática sob mudanças de regime
(especialmente nos choques pandêmicos de `2020–2021`, caindo para ~`60%` frente ao piso
nominal de `80%`), conforme diagnosticado em [F34](../features/34-pandemia-uti-vies-e-bases.md).

Com a implementação da camada conformal adaptativa online (`AgACIConformalCalibrator`,
[F13](../features/13-calibracao-surtos-agaci-spci.md)) com atraso causal estrito de
`feedback_lag_weeks=2` e normalização pelo porte regional (`capacidade_sem`), tornou-se
possível recalibrar a largura dos intervalos `P10–P90` de forma adaptativa **sem alterar a
trajetória pontual `P50`**.

## Critério de aceitação

Promover `gbdt_agaci` a campeão (`is_champion=True` em `src/previsao_leitos/demand/registry.py`)
se, na régua limpa (`v20_clean_baseline`, `seed=42`, `eval_max_week=44` para 2025):

1. `MASE` pontual (`P50`) não regredir frente ao `gbdt_conformal` em nenhum alvo;
2. `coverage_p10_p90` mediana atingir o piso **$\ge 80\%$** nos consolidados 6-fold e 7-fold;
3. **Zero violações monotônicas** (`ADR-0001`) em todos os alvos e folds.

## Evidência (`v20_clean_baseline`, `seed=42`)

### Consolidado 7 folds (`2019–2025 <= 44`, `backtest_summary.csv`)

| Alvo | Modelo | `mase_median` | `mase_pooled` | `coverage_median` | `delta_r2_median` | `peak_abs_median` | `xcorr_lag` | `event_mae` | Viol. mono. |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `uti_adulto` | **`gbdt_agaci`** | **0,9636** | **0,9715** | **80,9%** | **0,075** | 5,90 | 2,0 | 38,73 | **0** |
| `uti_adulto` | `gbdt_conformal` | 0,9636 | 0,9715 | 80,2% | 0,075 | 5,90 | 2,0 | 38,73 | 0 |
| `uti_adulto` | `persistencia` | 1,0000 | 1,0000 | 69,2% | 0,000 | 1,93 | 2,0 | 37,70 | 0 |
| `uti_total` | **`gbdt_agaci`** | **0,9757** | **0,9815** | **80,8%** | **0,043** | 5,10 | 2,0 | 47,72 | **0** |
| `uti_total` | `gbdt_conformal` | 0,9757 | 0,9815 | 78,2% | 0,043 | 5,10 | 2,0 | 47,72 | 0 |
| `uti_total` | `persistencia` | 1,0000 | 1,0000 | 70,4% | 0,000 | 1,93 | 2,0 | 43,42 | 0 |
| `clinico` | **`gbdt_agaci`** | **0,9782** | **0,9538** | **80,3%** | **0,132** | 5,23 | 2,0 | 146,51 | **0** |
| `clinico` | `gbdt_conformal` | 0,9782 | 0,9538 | 78,8% | 0,132 | 5,23 | 2,0 | 146,51 | 0 |
| `clinico` | `persistencia` | 1,0000 | 1,0000 | 80,3% | 0,000 | 2,00 | 2,0 | 182,82 | 0 |
| `respiratorio` | **`gbdt_agaci`** | **0,8649** | **0,8714** | **80,5%** | **0,195** | 6,40 | 2,0 | 14,42 | **0** |
| `respiratorio` | `gbdt_conformal` | 0,8649 | 0,8714 | 79,8% | 0,195 | 6,40 | 2,0 | 14,42 | 0 |
| `respiratorio` | `persistencia` | 1,0000 | 1,0000 | 76,1% | 0,000 | 3,63 | 2,0 | 15,49 | 0 |

### Consolidado 6 folds históricos (`2019–2024`, `backtest_folds.csv`)

| Alvo | Modelo | `mase_macro_med` | `mase_pooled_med` | `coverage_med` | `delta_r2_med` | `peak_abs_med` | `xcorr_lag_med` | `event_mae_med` | Viol. mono. |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `uti_adulto` | **`gbdt_agaci`** | **0,9486** | **0,9531** | **81,8%** | **0,077** | 4,63 | 2,0 | 42,82 | **0** |
| `uti_adulto` | `gbdt_conformal` | 0,9486 | 0,9531 | 76,6% | 0,077 | 4,63 | 2,0 | 42,82 | 0 |
| `uti_adulto` | `persistencia` | 1,0000 | 1,0000 | 68,5% | 0,000 | 1,92 | 2,0 | 39,51 | 0 |
| `uti_total` | **`gbdt_agaci`** | **0,9415** | **0,9516** | **81,4%** | **0,077** | 4,62 | 2,0 | 54,84 | **0** |
| `uti_total` | `gbdt_conformal` | 0,9415 | 0,9516 | 76,1% | 0,077 | 4,62 | 2,0 | 54,84 | 0 |
| `uti_total` | `persistencia` | 1,0000 | 1,0000 | 70,0% | 0,000 | 1,90 | 2,0 | 51,58 | 0 |
| `clinico` | **`gbdt_agaci`** | **0,9273** | **0,9062** | **82,7%** | **0,225** | 4,85 | 2,0 | 136,53 | **0** |
| `clinico` | `gbdt_conformal` | 0,9273 | 0,9062 | 81,3% | 0,225 | 4,85 | 2,0 | 136,53 | 0 |
| `clinico` | `persistencia` | 1,0000 | 1,0000 | 82,6% | 0,000 | 2,00 | 2,0 | 171,48 | 0 |
| `respiratorio` | **`gbdt_agaci`** | **0,8662** | **0,8718** | **80,8%** | **0,190** | 6,40 | 2,0 | 14,15 | **0** |
| `respiratorio` | `gbdt_conformal` | 0,8662 | 0,8718 | 80,1% | 0,190 | 6,40 | 2,0 | 14,15 | 0 |
| `respiratorio` | `persistencia` | 1,0000 | 1,0000 | 77,2% | 0,000 | 3,63 | 2,0 | 15,07 | 0 |

## Decisão

**Promover `gbdt_agaci` a campeão oficial do repositório.**

- O `P50` e o `MASE` permanecem rigorosamente idênticos ao `gbdt_conformal` (ambos usam
  `QuantileGBDTForecaster` com `HistGradientBoostingRegressor(loss='squared_error', monotonic_cst=...)`).
- A cobertura empírica `P10–P90` do `gbdt_agaci` supera o `gbdt_conformal` em **todos os 4 alvos**
  e atinge **$\ge 80\%$** tanto no histórico 6-fold (`80,8%–82,7%`) quanto no oficial 7-fold
  (`80,3%–80,9%`), mantendo `0` violações monotônicas.
- `gbdt_conformal` permanece no registro como *challenger* de referência para ablações.

## Consequências

- Todos os relatórios, figuras do `README.md` e comparações da Onda 2/Onda 3 (incluindo `H4` e `H5`
  sobre `stacked_delta_agaci`) passam a usar **`gbdt_agaci`** em `v20_clean_baseline` como
  referência oficial da catraca.
- Para alvos de UTI (`ΔR² < 0,20`), o campeão continua explicitamente classificado como
  **nowcast calibrado** (jamais modelo preditivo de mudança ou recomendação clínica).
