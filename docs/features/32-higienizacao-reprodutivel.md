# F33 — Higienização reprodutível do painel RS

**Status:** etapas 1–3 concluídas · **Início:** 2026-11-28 · **Escopo:** V1 (RS)

**Pendente (dívida de dado, não desta feature):** diagnóstico da subcontagem CNES 2020–2022.

## Por que esta feature existe

O scorecard de higiene (gates G1–G8) existia como código, mas era executado por
*wrappers* ad-hoc com listas de features escolhidas à mão. Isso produziu um
**falso positivo**: incluir `chuva_montante_pond` **e** `chuva_montante_multihop`
— que são a mesma coluna física (`geo/v3_panel.py`) — levava o VIF ao teto
sentinela `1e6`, embora o campeão `gbdt_conformal` consuma apenas
`chuva_montante_multihop`.

Número de higiene sem produtor versionado não serve para dossiê. Esta feature
fixa a fonte da verdade.

## Etapa 1 — Runner reprodutível (concluída)

`previsao_leitos.audit.hygiene_runner.run_panel_hygiene()` deriva as features
do **próprio modelo** (`DYNAMIC_FEATURE_COLS` + `STATIC_FEATURE_COLS`), não de
uma lista manual, e protege o holdout por contrato (`max_year < 2025`).

```bash
uv run --no-sync python scripts/run_hygiene_rs.py --max-year 2024
```

Saída: `reports/hygiene/rs_v3_2024.json` (diretório ignorado pelo Git).

### Resultado em 2026-11-28 (painel v3, 23.460 linhas, 30 regiões, 2010–2024)

| Gate | Status | Observado | Leitura |
| :--- | :--- | :--- | :--- |
| G1 VIF | FAIL | **12,99** | `indice_aterro_varzea` (12,99) e `frac_urbano` (9,59): colinearidade **estrutural** de estáticas MapBiomas com N efetivo = 30 regiões. Chuva fica em 2,07. |
| G3 capacidade | FAIL | **848%** | Subcontagem CNES 2020–2022 (ver Etapa 3). Não é *overcrowding*. |
| G4 censura | WARN | **11,5%** | Queda da semana 52 = sazonalidade (2022: 4,1%; 2023: 4,3%), não atraso de registro. |

Gates não computáveis standalone (declarados no JSON): G2 (join bruto), G5
(par MAUP), G6 (`grid_key` municipal), G7 (tabela de doadores).

### Interpretação

- **G1 não bloqueia o campeão.** VIF é diagnóstico de regressão linear;
  para GBDT, colinearidade entre estáticas não infla variância — apenas
  embaralha importância. Perseguir isso (repensar MapBiomas) tem custo alto e
  ganho incerto.
- **G3 é o único achado com impacto de modelo** e será tratado na Etapa 3
  (semântica do gate) e na etapa CNES (dívida de dado, fora deste escopo).
- **G4 é ruído sazonal.** Não reimplementar.

## Etapa 2 — deriva de configuração do conformal (concluída)

`ConformalFloodCalibrator` declarava `api_montante_pond_lag0` em `stress_cols`,
mas essa coluna **não existe** nos frames do campeão (`DYNAMIC_FEATURE_COLS` não
contém `api_montante_*`). O `fit` só guarda colunas presentes, então a escala de
estresse rodava com **2 de 3** estressores declarados, sem erro nem aviso.

**Correção:** o default passou a usar `chuva_montante_multihop_lag0`, que existe
e representa o mesmo estressor de montante. Um teste de contrato
(`tests/unit/test_demand_conformal_stress_contract.py`) trava a deriva: toda
`stress_col` default precisa ser um lag de `DYNAMIC_FEATURE_COLS`.

### Régua A/B (obrigatória, pois muda comportamento)

| Alvo | MASE antes | MASE depois | Coverage antes | Coverage depois |
| :--- | ---: | ---: | ---: | ---: |
| UTI adulto | 0,9434 | 0,9434 | 0,7679 | **0,7683** |
| Clínico | 0,9243 | 0,9243 | 0,8087 | **0,8093** |
| Respiratório | 0,8662 | 0,8662 | 0,7965 | **0,7971** |

MASE é invariante por construção: `_compute_scale` multiplica apenas a
**largura** (P10/P90/P95); o P50 é o bruto do modelo base. A correção move a
cobertura marginalmente para cima, na direção do nominal 0,80 — sem regressão.

### Alias `*_pond`/`*_multihop`: mantido, com dívida documentada

O raio de impacto medido é **~50 referências** em 9 scripts e ~15 testes
(dialeto v2/CLI usa `*_pond`; dialeto v3/demand usa `*_multihop`). Remover o
alias seria uma migração ampla, sem ganho de modelo, e o campeão já consome
apenas `chuva_montante_multihop`. Decisão: **manter o alias** como
compatibilidade e eliminar a causa do falso positivo no runner (Etapa 1).

## Etapa 3 — semântica do G3 (concluída)

Antes, **qualquer** linha com `capacidade <= 0` e demanda positiva forçava
`FAIL` para sempre — um único gap de 2010 impedia o gate de distinguir lacuna
pontual de subcontagem sistêmica.

O gate agora reporta **dois sinais independentes**:

| Sinal | Métrica | Limite default | Efeito |
| :--- | :--- | ---: | :--- |
| Excesso de ocupação | `max_ratio` | 130% | `FAIL` acima |
| Lacuna de capacidade | `zero_capacity_rate_pct` | 0,5% | `FAIL` acima; `WARN` se > 0 |

Isso **não mascara**: a taxa mantém a severidade proporcional ao tamanho do
painel. No painel v3 (2010–2024): 238 linhas (1,01%) → `FAIL` pelo sinal de
taxa, além do `FAIL` por ocupação (848%).

> **Dívida de dado (fora deste escopo):** 1.115 das 1.187 linhas com razão
> > 130% estão nos anos de treino (≤ 2022), concentradas em 2020–2022. É
> > subcontagem CNES (habilitações COVID registradas sob outra categoria +
> > snapshots esparsos), não *overcrowding*. Como `capacidade_sem` é feature
> > estática do campeão, isso merece um diagnóstico próprio antes de qualquer
> > regeneração de painel.
