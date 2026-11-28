# Relatório Técnico v1.5.1

Revisão do relatório de **resultados e métodos atuais** após a promoção do campeão
`gbdt_agaci` (P50 idêntico ao `gbdt_conformal`, intervalos adaptativos) e a inclusão
do teste oráculo de teto de ganho das bases pandêmicas.

Produzido sob o padrão oficial
[`docs/guides/padrao-relatorio-tecnico-pdf.md`](../../guides/padrao-relatorio-tecnico-pdf.md).

- **PDF:** `Relatorio_Tecnico_Previsao_de_Leitos_v1_5_1.pdf` (26 páginas)
- **Figuras:** `figures/` — 7 gráficos em 300 DPI, paleta Okabe-Ito (WCAG 2.2)
- **Gerador:** `scripts/build_relatorio_tecnico_v1_5.py`

Reproduzir:

```bash
uv run --no-sync --with pypdf --with reportlab \
  python scripts/build_relatorio_tecnico_v1_5.py
```

Fontes: `reports/runs/v15_champion` (régua), `reports/hygiene/rs_v3_2024.json`
(higiene) e `reports/runs/rs_v1_3_benchmark_2024/predictions.parquet` (ex-ante 2024).

> **Not for patient care or live clinical use.** Pesquisa e avaliação metodológica.
