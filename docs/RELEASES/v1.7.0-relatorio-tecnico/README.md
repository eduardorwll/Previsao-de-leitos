# Relatório Técnico v1.7.0

Relatório completo de **resultados e métodos atuais**, com a suíte de testes inteira
(242 testes, 85% de cobertura) e a nova instrumentação de habilidade preditiva.

Novidades em relação ao v1.6.0:

- **Gate secundário** `delta_r2` (piso 0,20) na catraca: challenger que só espelha a
  âncora não é promovido.
- **Fig. 8** — nível (MASE) vs. mudança (ΔR²): mostra que UTI é nowcast e que
  clínico/respiratório têm habilidade real.
- Números em padrão pt-BR (vírgula decimal).

Produzido sob o padrão oficial
[`docs/guides/padrao-relatorio-tecnico-pdf.md`](../../guides/padrao-relatorio-tecnico-pdf.md).

- **PDF:** `Relatorio_Tecnico_Previsao_de_Leitos_v1_7_0.pdf` (14 páginas)
- **Figuras:** `figures/` — 8 gráficos em 300 DPI, paleta Okabe-Ito (WCAG 2.2)
- **Gerador:** `scripts/build_relatorio_tecnico.py`

Reproduzir:

```bash
uv run --no-sync --with pypdf --with reportlab \
  python scripts/build_relatorio_tecnico.py
```

Fontes: `reports/runs/v17_champion` (régua instrumentada),
`reports/hygiene/rs_v3_2024.json` e
`reports/runs/rs_v1_3_benchmark_2024/predictions.parquet`.

> **Not for patient care or live clinical use.** Pesquisa e avaliação metodológica.
