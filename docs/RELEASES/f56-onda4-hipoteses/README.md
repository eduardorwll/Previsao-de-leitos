# Release — Feature `F56` (Onda 4: Hipóteses Pré-Registradas `H9`–`H13`)

> **Fronteira Clínica:** *Not for patient care or live clinical use.* Holdout `2026` lacrado (`zero_2026_verified = true`); `2025` provisório truncado em `semana_epi <= 44` (`ADR-0011` Opção A).

## Artefatos Publicados

- **Relatório Técnico-Científico PDF (9 páginas, 6 capítulos, 9 figuras 300 DPI Okabe-Ito):**
  - [Relatorio_F56_Onda4_Hipoteses_H9_H13_RS.pdf](Relatorio_F56_Onda4_Hipoteses_H9_H13_RS.pdf)
- **Figuras 300 DPI (`figures/`):**
  - `fig1_wave4_overview_delta_mase.png` — Painel consolidado `ΔMASE%` (`2019–2024` vs. `2025 <= 44`)
  - `fig2_h9_drift_folds_theta.png` — `H9` fold a fold e regularização causal de `θ`
  - `fig3_h10_ablation_arms.png` — `H10` ablação em 4 braços (`+Little` vs. `+Headroom` vs. `+Ambos`)
  - `fig4_h10_uti_dr2_overflow.png` — `H10` em UTI Adulto (`ΔR²` e *Overflow* vs. Sub-90%)
  - `fig5_h11_mondrian_coverage.png` — `H11` cobertura P10–P90 por regime de utilização
  - `fig6_h11_width_winkler.png` — `H11` trade-off largura P10–P90 vs. Winkler Score
  - `fig7_h12_wref_merges_and_folds.png` — `H12` 7 fusões automáticas `W_ref` (`30 → 23`) e folds UTI
  - `fig8_h13_convex_blend_folds.png` — `H13` blend convexo (`6/6` em Respiratório e `-2,23%` em UTI 2025*)
  - `fig9_simulations_beds_day.png` — Simulações concretas em leitos ocupados/dia (`2024–2025`)
- **Documentação da Feature:** [docs/features/56-onda4-hipoteses-h9-h13.md](../../features/56-onda4-hipoteses-h9-h13.md)
- **Especificação Formal:** [spec/SPEC-f56-wave4-drift-queue-catchment-blend.md](../../../spec/SPEC-f56-wave4-drift-queue-catchment-blend.md)
- **Trilha de Resultados Negativos:** [docs/features/RESULTADOS-NEGATIVOS.md](../../features/RESULTADOS-NEGATIVOS.md)
