# Relatório Técnico v2.1.0

Consolidação técnico-científica completa **desde o zero** da versão **V1 (RS)** do projeto, integrando o baseline saneado `v20_clean_baseline` (Onda 1 — `F48–F50`), os quatro experimentos pré-registrados da **Onda 2 (`F51` — `H4`, `H5`, `H2`, `H3`)** e a avaliação condicional de dados e governança física da **Onda 3 (`F52` — `H7`, `H8`, `H6`)**:

- **Introdução completa desde o zero (Cap. 1):** contextualização do problema (Onda 1 vs. Onda 2), cartões detalhados de todos os modelos (incluindo `gbdt_agaci` via [ADR-0012](../../adr/0012-promocao-gbdt-agaci.md), `ridge_monotone_agaci` aceito como desafiante em `respiratorio`, `bocpd_stacked_agaci` e `OnsetSurgeDetector`) e enciclopédia conceitual completa.
- **Régua, métricas e demonstrações visuais (Cap. 2):** 7 folds (`2019–2024` históricos + `2025 <= 44` provisório; holdout `2026` lacrado conforme [ADR-0011](../../adr/0011-transicao-avaliacao-2025.md) Opção A), `MASE` macro/pooled, cobertura `P10–P90`, `ΔR²`, `sign_hit`, fase (`peak_abs` e `xcorr_lag`), `event_mae`, *heatmap* F47, gates `G1–G8` e verificação mecânica (`296` testes, `85,73%` cobertura).
- **Rastreabilidade de bases e LGPD (Cap. 3):** inventário dinâmico em disco (incluindo os novos extratos `<= 2025` de `CNES HB` e triângulo de diárias `SIH`, zero `2026`), catálogo de fontes e conformidade [ADR-0005](../../adr/0005-data-layer-and-lgpd.md) Opção B (`n < 5`, raw SRAG expurgado).
- **Resultados *ex-ante*, contrafactuais e Ondas 2–3 (Cap. 4):** trajetórias 2024 + `BSTS` + `SimPy`, ranking estadual, SRAG vintage, avaliação `2025 <= 44`, **Seção 4.7 (Onda 2 `F51` + `Fig. 10`)** e **Seção 4.8 (Onda 3 `F52` + `Fig. 11`)**.
- **Arquitetura, 12 ADRs, stack e agenda pós-V1 (Caps. 5–6):** trilha completa de 22 experimentos rejeitados ([RESULTADOS-NEGATIVOS.md](../../features/RESULTADOS-NEGATIVOS.md)) e preparação para `M2` (`2026`) e `V2 Brasil`.

- **PDF:** `Relatorio_Tecnico_Previsao_de_Leitos_v2_1_0.pdf` (19 páginas, reescrito do zero, rodapé contínuo)
- **Figuras:** 12 gráficos 300 DPI redesenhados do zero, paleta Okabe-Ito (`figures/fig01`–`fig12`)
- **Gerador:** `scripts/build_relatorio_tecnico.py` (100% dinâmico, validado por `validate_generated_html`)

> **Not for patient care or live clinical use.** Pesquisa aberta e avaliação metodológica.
