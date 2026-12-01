# F49 — OOF Hidrológico Causal (M1), Painéis Imutáveis, Higiene Multi-Alvo e LGPD (D1–D5)

> **Status:** ✅ Concluída (Onda 1 · Fatia 1B) · **Data:** 2026-11-30 · **Escopo:** `hydrology/`, `scripts/`, `data/processed/`  
> **Fronteira:** pesquisa aberta; *Not for patient care or live clinical use.*

## 1. Contexto

Após o saneamento da régua (`F48`), a Fatia 1B endereçou os achados de dados e hidrologia causal
(`M1`, `D1–D5`) conforme as deliberações da `ADR-0011` (Opção A) e `ADR-0005` (Opção B).

## 2. Entregas implementadas

1. **M1 — OOF Hidrológico Causal (`src/previsao_leitos/hydrology/oof.py`, `scripts/run_rs_f03_hydrology.py`):**
   - `ctx_rain_mean`/`std`, z-scores de API/remanso e `sev_p90_train` passaram a ser calculados estritamente dentro de cada *fold* expansivo (`ano_epi <= train_end_year`).
   - `TemperatureScaler` ajustado por *fold* (nunca uma única vez retroativamente sobre 2024), filtro explícito `target_ano_epi < yr` e correção da pontuação de 2024.
   - Artefatos regenerados na GPU ROCm (`0,0` violações `autograd`):
     - `data/processed/rs_f03_hydro_oof_v3.parquet` (`14` folds `<= 2024`, `corr = 0,565`, `T = 1,731`);
     - `data/processed/rs_f03_hydro_oof_v3_2025.parquet` (`15` folds `<= 2025`, `corr = 0,572`, `T = 1,832`).
2. **D2 — Separação Imutável dos Painéis (`scripts/build_rs_modeling_panel.py`):**
   - `data/processed/rs_modeling_panel_v3.parquet` preservado exclusivamente para `ano_epi <= 2024` (`23.460` linhas).
   - `data/processed/rs_modeling_panel_v3_2025.parquet` mantido separado para transição `2010–2025` (`25.020` linhas), com `2026` estritamente bloqueado.
3. **D4 — Calendário ISO em SRAG (`scripts/build_srag_region_week.py`):**
   - Corrigida a mistura `dt.year()` + `dt.week()` para `dt.iso_year()` + `dt.week()` em todo o pipeline de agregação SIVEP-Gripe.
4. **D5 — Higiene Multi-Alvo e Preservação de Relatórios (`src/previsao_leitos/audit/hygiene_runner.py`, `scripts/run_hygiene_rs.py`):**
   - Gates `G1`, `G3` e `G4` executados para todos os 4 alvos (`uti_adulto`, `uti_total`, `clinico`, `respiratorio`), persistindo `by_target` em `reports/hygiene/rs_v3_2024.json` e `reports/hygiene/rs_v3_2025.json` sem sobrescrita cruzada.
5. **D1, D3 — Conformidade LGPD (`ADR-0005` Opção B) e Extração `H2/H3`:**
   - Re-gerado `data/processed/srag_uti_region_week.parquet` (`10.710` linhas) com supressão primária e complementar $n < 5$ (`7.074` células suprimidas).
   - Extraído `data/processed/srag_non_uti_region_week_vintage.parquet` (`10.710` linhas, `2019–2025 <= sem. 44`, corte `DT_DIGITA <= t₀`, calendário ISO, supressão $n < 5$, zero linhas `2026`).
   - Removidos integralmente do disco os microdados brutos `data/raw/srag/INFLUD*.parquet` após validação dos manifestos (`srag_non_uti_region_week_vintage.manifest.json`).

## 3. Verificação

- Commit atômico `4596c02` com suíte expandida em `tests/unit/test_leakage.py` e `tests/unit/test_audit_hygiene_runner.py`, aprovado por Verifier independente (`Gate 1 PASS`).
