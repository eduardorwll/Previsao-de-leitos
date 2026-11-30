# Relatório Técnico v1.8.0

Consolidação final do ciclo V1, incluindo:

- **Avaliação 2025 provisória** (truncada em `semana ≤ 44` por censura do SIH; G4 = 37,9%).
- **Transição de holdout** (ADR-0011): 2025 avaliação, **2026 holdout**.
- **Trilha de rejeições ampliada:** SRAG, e-SUS (A17), SINAN (A16) e nowcast da cauda.
- Métricas históricas 2019–2024 (campeão `gbdt_agaci`) + ΔR²/sinal.

Produzido sob o padrão oficial
[`docs/guides/padrao-relatorio-tecnico-pdf.md`](../../guides/paadrao-relatorio-tecnico-pdf.md).

- **PDF:** `Relatorio_Tecnico_Previsao_de_Leitos_v1_8_0.pdf` (14 páginas)
- **Figuras:** `figures/` — 8 gráficos em 300 DPI, Okabe-Ito
- **Gerador:** `scripts/build_relatorio_tecnico.py`

Reproduzir:

```bash
uv run --no-sync --with pypdf --with reportlab \
  python scripts/build_relatorio_tecnico.py
```

> **Not for patient care or live clinical use.** Pesquisa e avaliação metodológica.
