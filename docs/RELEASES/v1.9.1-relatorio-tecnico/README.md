# Relatório Técnico v1.9.1

Revisão documental do relatório da v1.9.0. Adiciona o capítulo de **metodologia,
gates e critérios de verificação**:

- Régua de origem móvel (treino/calibração/avaliação, holdout 2026, determinismo).
- Definição formal das métricas (MASE, pinball, cobertura, ΔR², sinal, fase, monotonicidade).
- Gates de higiene **G1–G8** com fórmula, limiar FAIL/WARN e status atual.
- Critérios de aceitação (catraca, gate ΔR², holdout, LGPD).
- Verificação mecânica (ruff, mypy, 250 testes, cobertura 85%, constraints, pip-audit).

- **PDF:** `Relatorio_Tecnico_Previsao_de_Leitos_v1_9_1.pdf` (16 páginas)
- **Figuras:** 8 gráficos 300 DPI, Okabe-Ito
- **Gerador:** `scripts/build_relatorio_tecnico.py`

> **Not for patient care or live clinical use.** Pesquisa e avaliação metodológica.
