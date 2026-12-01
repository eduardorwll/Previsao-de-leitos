# Release Diagnóstico — Feature F55 (Foco nas 3 Super-Regiões Críticas: Sul, Norte e Metropolitana)

> **Aviso clínico:** *Not for patient care or live clinical use.* Holdout `2026` lacrado; avaliação `2025` truncada em `semana_epi <= 44` (`ADR-0011` Opção A); LGPD zero PII e supressão `n < 5` (`ADR-0005` Opção B).

## Conteúdo

- [Relatorio_F55_Sul_Norte_Metropolitana_RS.pdf](Relatorio_F55_Sul_Norte_Metropolitana_RS.pdf) — Relatório editorial completo em 6 capítulos (`9` páginas A4, `8` figuras 300 DPI Okabe-Ito) cobrindo os 4 experimentos controlados em Sul, Norte e Metropolitana (`15` regiões RS).
- [figures/fig_f55_01_sub_estratos_uti.png](figures/fig_f55_01_sub_estratos_uti.png) — Sub-estratos internos de UTI adulto (`Metro: Entorno Limpo ΔR² = 0,2282`).
- [figures/fig_f55_02_exp1_regimes_fold_a_fold.png](figures/fig_f55_02_exp1_regimes_fold_a_fold.png) — Regimes `M0`, `M1` e `M2` fold a fold (`2019–2024`).
- [figures/fig_f55_03_exp1_prospectivo_2024_2025.png](figures/fig_f55_03_exp1_prospectivo_2024_2025.png) — Generalização prospectiva `2024` e `2025 <= 44`.
- [figures/fig_f55_04_consolidacao_norte_6f.png](figures/fig_f55_04_consolidacao_norte_6f.png) — Consolidação espacial conservativa na Norte (`6/6` anos de melhora).
- [figures/fig_f55_05_conformal_cobertura_3macros.png](figures/fig_f55_05_conformal_cobertura_3macros.png) — Calibração conformal causal por Macrorregião (Metropolitana `76,5% → 80,9%`, Sul `78,4% → 82,7%`).
- [figures/fig_f55_06_efeito_espelho_uti_vs_clinico.png](figures/fig_f55_06_efeito_espelho_uti_vs_clinico.png) — Efeito Espelho `ΔR²` UTI vs. Clínico nas 15 regiões.
- [figures/fig_f55_07_mapa_15_regioes_uti_clinico.png](figures/fig_f55_07_mapa_15_regioes_uti_clinico.png) — Comparativo MASE UTI vs. Clínico nas 15 regiões.
- [figures/fig_f55_08_simulacoes_3_superregioes_2024.png](figures/fig_f55_08_simulacoes_3_superregioes_2024.png) — Simulações reais em leitos ocupados/dia (`2024`) nas 3 super-regiões.

## Reprodutibilidade

```bash
uv run --no-sync python scripts/run_f55_sul_norte_metro.py
uv run --no-sync --with pypdf --with reportlab python scripts/build_relatorio_f55.py
```

Documentação completa em [docs/features/55-foco-sul-norte-metropolitana.md](../../features/55-foco-sul-norte-metropolitana.md) e especificação em [spec/SPEC-f55-sul-norte-metro-focus.md](../../../spec/SPEC-f55-sul-norte-metro-focus.md).
