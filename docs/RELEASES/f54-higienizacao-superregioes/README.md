# Release Diagnóstico — Feature F54 (Higienização Estrutural por Super-Região RS)

> **Aviso clínico:** *Not for patient care or live clinical use.* Holdout `2026` lacrado; avaliação `2025` truncada em `semana_epi <= 44` (`ADR-0011` Opção A); LGPD zero PII e supressão `n < 5` (`ADR-0005` Opção B).

## Conteúdo

- [Relatorio_F54_Higienizacao_Superregioes_RS.pdf](Relatorio_F54_Higienizacao_Superregioes_RS.pdf) — Relatório técnico-científico completo em 6 capítulos (`10` páginas A4, `8` figuras 300 DPI Okabe-Ito) cobrindo Antes vs. Depois nas 7 Macrorregiões SES-RS, gráficos Tornado *Leave-Region-Out* (UTI adulto e Clínico), Avaliação-only vs. Re-treino Higienizado, validação prospectiva `2024`/`2025 ≤ 44` e simulações reais em leitos ocupados/dia.
- [figures/fig_f54_01_macro_antes_depois_uti.png](figures/fig_f54_01_macro_antes_depois_uti.png) — Antes vs. Depois por Macrorregião (UTI adulto, `clean_abc`).
- [figures/fig_f54_02_tornado_lro_uti.png](figures/fig_f54_02_tornado_lro_uti.png) — Gráfico Tornado *Leave-Region-Out* em UTI adulto.
- [figures/fig_f54_03_tornado_lro_clinico.png](figures/fig_f54_03_tornado_lro_clinico.png) — Gráfico Tornado *Leave-Region-Out* em Clínico.
- [figures/fig_f54_04_filtros_por_macro.png](figures/fig_f54_04_filtros_por_macro.png) — Incidência dos Filtros *ex-ante* A, B e C por Macrorregião.
- [figures/fig_f54_05_eval_only_vs_retrain.png](figures/fig_f54_05_eval_only_vs_retrain.png) — Avaliação-only vs. Re-treino Higienizado (`2019–2024`).
- [figures/fig_f54_06_prospectivo_2024_2025.png](figures/fig_f54_06_prospectivo_2024_2025.png) — Generalização prospectiva `2024` e `2025 ≤ 44`.
- [figures/fig_f54_07_fold_a_fold_filtro_a_vs_b.png](figures/fig_f54_07_fold_a_fold_filtro_a_vs_b.png) — Contraste fold a fold: Sem Filtro A vs. Sem Filtro B.
- [figures/fig_f54_08_simulacoes_mantidas_vs_higienizadas.png](figures/fig_f54_08_simulacoes_mantidas_vs_higienizadas.png) — Simulações reais em leitos/dia (`2024`): regiões mantidas vs. higienizadas.

## Reprodutibilidade

```bash
uv run --no-sync python scripts/run_f54_macroregion_hygiene.py
uv run --no-sync --with pypdf --with reportlab python scripts/build_relatorio_f54.py
```

Documentação completa em [docs/features/54-higienizacao-superregioes.md](../../features/54-higienizacao-superregioes.md) e especificação em [spec/SPEC-f54-macroregion-hygiene-sensitivity.md](../../../spec/SPEC-f54-macroregion-hygiene-sensitivity.md).
