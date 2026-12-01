# Relatório Técnico v2.0.0

Consolidação editorial completa sobre a linha de base limpa `v20_clean_baseline` (Onda 1 — Fatias 1A–1C), após o saneamento causal `M1–M12`, `D1–D5`, `H1` (`xcorr_lag`), testes *Prove-It* (`C-09`) e formalização da [ADR-0012](../../adr/0012-promocao-gbdt-agaci.md):

- Régua de origem móvel limpa (`2019–2024` 6-fold + `2025 <= 44` provisório 7-fold; holdout `2026` lacrado conforme `ADR-0011` Opção A).
- Métricas completas lado a lado: `MASE macro` e `MASE pooled`, cobertura `P10–P90`, `ΔR²`, acerto de sinal, fase (`peak_abs` e `xcorr_lag`), `event_mae` e violações monotônicas reais.
- Gates de higiene multi-alvo (`rs_v3_2024.json` e `rs_v3_2025.json`) e conformidade LGPD (`ADR-0005` Opção B).
- Gerador `scripts/build_relatorio_tecnico.py` 100% dinâmico a partir de artefatos versionados, validado por `validate_generated_html` e `tests/unit/test_build_relatorio_tecnico.py` (zero *hardcoding* e zero Markdown/LaTeX cru).

- **PDF:** `Relatorio_Tecnico_Previsao_de_Leitos_v2_0_0.pdf` (21 páginas)
- **Figuras:** 9 gráficos 300 DPI, paleta Okabe-Ito (`figures/`)
- **Gerador:** `scripts/build_relatorio_tecnico.py`

> **Not for patient care or live clinical use.** Pesquisa aberta e avaliação metodológica.
