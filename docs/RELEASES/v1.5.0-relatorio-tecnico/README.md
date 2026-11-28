# Relatório Técnico v1.5.0

Relatório técnico-científico de **resultados e métodos atuais**, produzido sob o
padrão oficial [`docs/guides/padrao-relatorio-tecnico-pdf.md`](../../guides/padrao-relatorio-tecnico-pdf.md).

- **PDF:** `Relatorio_Tecnico_Previsao_de_Leitos_v1_5.pdf` (26 páginas)
- **Figuras:** `figures/` — 7 gráficos em 300 DPI, paleta Okabe-Ito (WCAG 2.2)
- **Gerador:** `scripts/build_relatorio_tecnico_v1_5.py` (dados reais, sem valores manuais)

Reproduzir:

```bash
uv run --no-sync --with pypdf --with reportlab \
  python scripts/build_relatorio_tecnico_v1_5.py
```

Fontes de verdade: `reports/runs/f33_stress` (régua), `reports/hygiene/rs_v3_2024.json`
(higiene) e `reports/runs/rs_v1_3_benchmark_2024/predictions.parquet` (ex-ante 2024).

> **Not for patient care or live clinical use.** Pesquisa e avaliação metodológica.
