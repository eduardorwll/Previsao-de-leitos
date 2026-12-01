# F50 — Baseline Limpo `v20_clean_baseline`, Relatório PDF Dinâmico (`Doc1`) e `ADR-0012`

> **Status:** ✅ Concluída (Onda 1 · Fatia 1C · `v2.0.0`) · **Data:** 2026-11-30 · **Escopo:** CLI, PDF, ADRs e Docs  
> **Fronteira:** pesquisa aberta; *Not for patient care or live clinical use.*

## 1. Contexto

Concluídas as correções de código (`F48` / `M2–M12, H1, C-09`) e de dados/hidrologia (`F49` /
`M1, D1–D5`), a Fatia 1C consolida o novo *baseline* científico limpo (`v20_clean_baseline`),
refatora completamente o gerador do Relatório Técnico em PDF (`Doc1`) para eliminar valores
*hardcoded* e Markdown cru, formaliza a promoção de `gbdt_agaci` ([ADR-0012](../adr/0012-promocao-gbdt-agaci.md))
e sincroniza toda a documentação do repositório (`Doc2–Doc4`).

## 2. Resultados do `v20_clean_baseline` (`2019–2025 <= 44`, `seed=42`)

- **Persistência de predições:** `_cmd_backtest` em `src/previsao_leitos/cli/main.py` passou a
  gravar `predictions.parquet` (`771.120` linhas) em `reports/runs/v20_clean_baseline/`, além de
  `backtest_summary.csv`, `backtest_folds.csv`, `backtest_per_year.csv` e `run_manifest.json`
  (`g4_alert=true`, `observed_pct=37,9481%`, `eval_max_week=44`, zero linhas `>= 2026`).
- **Métricas 7-fold do campeão (`gbdt_agaci`) vs. `gbdt_conformal`:**
  - `uti_adulto`: `MASE 0,9636` (pooled `0,9715`), cobertura **`80,9%`** (vs. `80,2%`), `ΔR² 0,075`, fase `5,9` sem. (`xcorr_lag 2,0`), `0` viol. monotônicas.
  - `uti_total`: `MASE 0,9757` (pooled `0,9815`), cobertura **`80,8%`** (vs. `78,2%`), `ΔR² 0,043`, fase `5,1` sem. (`xcorr_lag 2,0`), `0` viol. monotônicas.
  - `clinico`: `MASE 0,9782` (pooled `0,9538`), cobertura **`80,3%`** (vs. `78,8%`), `ΔR² 0,132` (6f `0,225`), fase `5,2` sem. (`xcorr_lag 2,0`), `0` viol. monotônicas.
  - `respiratorio`: `MASE 0,8649` (pooled `0,8714`), cobertura **`80,5%`** (vs. `79,8%`), `ΔR² 0,195`, fase `6,4` sem. (`xcorr_lag 2,0`), `0` viol. monotônicas.

## 3. Refatoração `Doc1` (`scripts/build_relatorio_tecnico.py`) e `Doc2–Doc4`

- Versão lida dinamicamente de `pyproject.toml` (`2.0.0`), datas e contagens de verificação
  extraídas de `reports/audit/{ruff,mypy,constraints,pytest,pip_audit}.log`, `compute_capacity_contradictions`
  dinâmico (`2020–2024` + `2025 <= 44`), higiene multi-alvo (`2024` + `2025`), gráficos 300 DPI
  Okabe-Ito (incluindo *heatmap* F47 por ano, `mase_pooled` e `xcorr_lag`), tabelas W15–24 em
  leitos/dia para as 2 regiões-âncora, Onda 2/SRAG com supressão $n < 5$ e contrafactuais
  determinísticos `BSTS` + `SimPy`.
- Validação programática `validate_generated_html` garantindo zero backticks/`**`/`| --- |`/LaTeX,
  descrição exata de `QuantileGBDTForecaster` (`squared_error`), banner LGPD `ADR-0005` Opção B e
  holdout `2026` (`ADR-0011` Opção A).
- Suíte de testes unitários adicionada em `tests/unit/test_build_relatorio_tecnico.py` (`15` testes),
  elevando a suíte total para **`288 passed, 1 deselected`** e **`86,04%` de cobertura**.
