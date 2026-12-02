# Feature F56 — Onda 4: Hipóteses Pré-Registradas (`H9`–`H13`)

- **Status:** ✅ Concluída (bateria experimental, provas `C-09`, relatório PDF de 9 páginas e governança auditada)
- **Especificação:** [SPEC-f56-wave4-drift-queue-catchment-blend.md](../../spec/SPEC-f56-wave4-drift-queue-catchment-blend.md)
- **Relatório Editorial PDF:** [Relatorio_F56_Onda4_Hipoteses_H9_H13_RS.pdf](../RELEASES/f56-onda4-hipoteses/Relatorio_F56_Onda4_Hipoteses_H9_H13_RS.pdf) (`9` páginas, `9` figuras 300 DPI Okabe-Ito)
- **Artefatos Reprodutíveis:** `reports/runs/f56_wave4/` (`run_manifest.json`, `wave4_decisions.json`, CSVs fold a fold, `seed = 42`, `zero_2026_verified = true`)

> **Fronteira Clínica e Governança:** Todos os modelos, métricas e simulações são exclusivamente de **pesquisa e avaliação metodológica** (*"Not for patient care or live clinical use"*). Holdout `2026` lacrado (`zero_2026_verified = true`); `2025` provisório truncado em `semana_epi <= 44` (`ADR-0011` Opção A); zero PII e supressão **LGPD (`n < 5`)** (`ADR-0005` Opção B).

---

## 1. Resumo Executivo e Vereditos da Catraca

Todas as cinco hipóteses da Onda 4 foram executadas sob causalidade estrita (`t_0 = t - 2`), semente fixa (`42`), e verificação exata de monotonicidade hidrológica (`0` violações `ADR-0001` em 100% dos experimentos). Sob os critérios duros pré-registrados em `SPEC-f56`, **nenhuma hipótese venceu o gate completo** para destronar `gbdt_agaci` (`wave4_combined: SKIPPED_NO_INDIVIDUAL_WINNER`), preservando `gbdt_agaci` como único campeão oficial (`ADR-0012`).

| Hipótese | Implementação | 6 Folds (`2019–2024`) | Prospectivo `2025 <= 44` | Viol. Hidro | Veredito |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **`H9`** — Deriva Causal `P50` | `OnlineDriftAgACIForecaster` (`gbdt_drift_agaci`) | UTI: `0,000%` (`2/6`); Clín.: **`-0,769%`** (`5/6`, `+0,0042 ΔR²`) | UTI: **`-0,916%`**; UTI Tot.: **`-1,151%`**; Clín.: **`-1,101%`** | `0` | ❌ Rejeitada (sub-limiar `-2%`) |
| **`H10`** — Fila Little + `CNES_EXIST` | `attach_queue_and_headroom_features` | UTI `+Little`: **`-1,368%`** (**`+0,0287 ΔR²`**, Ov `-1,452%`, Sub-90 `-2,048%`); UTI `+Headroom`: `+0,491%` | UTI `+Ambos`: `-0,526%`; Resp. `+Ambos`: `-0,736%` | `0` | ❌ Rejeitada (`+Headroom` piora; `+Little` sub-limiar) |
| **`H11`** — Mondrian Utilização | `UtilMondrianAgACICalibrator` (`gbdt_util_mondrian`) | UTI: cov `77,02%` (Low `69,21%`, Nom `80,61%`, Ov `79,85%`, Winkler `118,37→114,41`); **Clínico PASSOU** (`80,96%`, `-4,33%` larg.) | UTI: cov `70,38%` (`-11,52%` larg.); Clín.: `77,42%` | `0` | ❌ Rejeitada em UTI (aprovada em Clínico) |
| **`H12`** — Consolidação `W_ref` | `CatchmentGraphConsolidator` (`30 → 23` reg.) | UTI: **`-1,004%`** (**`5/6` folds**, `max_abs_diff = 9,31e-10`) | UTI: `+0,130%` (falhou por `0,13 p.p.`) | `0` | ❌ Rejeitada (falhou `2025 <= 44`) |
| **`H13`** — Blend Convexo | `ConvexMonotonicBlendForecaster` (`convex_gbdt_ridge_agaci`) | **Resp.: `-0,961%` (`6/6` folds, `+0,0288 ΔR²`)**; UTI: `0,000%` (`+0,0104 ΔR²`) | **UTI: `-2,232%`**; **Resp.: `-1,320%`** | `0` | ❌ Rejeitada (Resp. a `0,039 p.p.` do gate) |

---

## 2. Principais Achados Científicos

1. **Sinal vs. Ruído em `H10` (corroborando `ADR-0009`):** separar `+Little` de `+Headroom` (`cnes_uti_exist_leitos`) provou que o ganho vem exclusivamente da **física de giro de Little** (`+0,0287 ΔR²` e `-1,368%` MASE em `uti_adulto`, melhorando tanto *Overflow* quanto `< 90% SUS`), enquanto `CNES_EXIST` adiciona ruído cadastral de leitos privados não contratualizados (`+0,491%` em UTI Adulto e `+0,745%` em UTI Total).
2. **Consolidação Funcional `W_ref` (`H12`):** o algoritmo *ex-ante* (`<= 2017`) identificou automaticamente as 7 micro-regiões frágeis com dominância externa `>= 55%` (`R09→R10 90,7%`, `R18→R17 89,2%`, `R26→R23 83,1%`, `R19→R17 80,8%`, `R06→R10 66,6%`, `R20→R17 61,8%`, `R02→R01 57,4%`), conservando 100% da massa estadual (`max_abs_diff = 9,31e-10`) e vencendo `5/6` folds em `uti_adulto` (`-1,004%`).
3. **Diversidade Cross-Família (`H13`):** o blend convexo `GBDT + Ridge Monotônico` venceu **`6/6` folds** (`100%` dos anos `2019–2024`) em `respiratorio` (`-0,961%`, `+0,0288 ΔR²`, `-1,320%` em `2025 <= 44`, ficando a `0,039 p.p.` do corte `-1,00%`) e obteve o maior ganho prospectivo `2025 <= 44` em `uti_adulto` (`-2,232%`).

---

## 3. Módulos, Testes e Reprodutibilidade

- **Código de produção:**
  - `src/previsao_leitos/demand/wave4_models.py` (`OnlineDriftAgACIForecaster`, `attach_queue_and_headroom_features`, `UtilMondrianAgACICalibrator`, `ConvexMonotonicBlendForecaster`).
  - `src/previsao_leitos/audit/catchment_consolidation.py` (`CatchmentConsolidationCriteria`, `CatchmentGraphConsolidator`).
  - Registro opt-in em `src/previsao_leitos/demand/registry.py` (`gbdt_drift_agaci`, `gbdt_util_mondrian`, `convex_gbdt_ridge_agaci`; `gbdt_agaci` permanece campeão default).
- **Testes *Prove-It* (`C-09`):** `tests/unit/test_wave4_h9_h13.py` (invariância causal futura, `0` violações `ADR-0001`, não-cruzamento de quantis, conservação exata de massa e bloqueio rígido do holdout `2026`).
- **Execução:** `uv run --no-sync python scripts/run_f56_wave4.py` e `uv run --with pypdf --with reportlab python scripts/build_relatorio_f56.py`.
