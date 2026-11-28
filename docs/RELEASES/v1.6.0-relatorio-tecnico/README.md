# Relatório Técnico v1.6.0

Reescrita completa do relatório de **resultados e métodos atuais**, coerente com o
campeão `gbdt_agaci` (GBDT quantílico para P50 + AgACI adaptativo para intervalos)
e com os estudos F33 (higiene/CNES) e F34 (pandemia e bases do período).

Produzido sob o padrão oficial
[`docs/guides/padrao-relatorio-tecnico-pdf.md`](../../guides/padrao-relatorio-tecnico-pdf.md).

- **PDF:** `Relatorio_Tecnico_Previsao_de_Leitos_v1_6_0.pdf` (13 páginas)
- **Figuras:** `figures/` — 7 gráficos em 300 DPI, paleta Okabe-Ito (WCAG 2.2)
- **Gerador:** `scripts/build_relatorio_tecnico.py` (dados reais, sem valores manuais)

Reproduzir:

```bash
uv run --no-sync --with pypdf --with reportlab \
  python scripts/build_relatorio_tecnico.py
```

Fontes: `reports/runs/v15_champion` (régua), `reports/hygiene/rs_v3_2024.json`
(higiene) e `reports/runs/rs_v1_3_benchmark_2024/predictions.parquet` (ex-ante 2024).

> **Not for patient care or live clinical use.** Pesquisa e avaliação metodológica.
