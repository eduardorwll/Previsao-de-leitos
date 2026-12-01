# Release Diagnóstico — Feature F53 (Auditoria Estratificada *Ex-Ante* por Tiers 0–3)

> **Aviso clínico:** *Not for patient care or live clinical use.* Holdout `2026` lacrado; avaliação `2025` truncada em `semana_epi <= 44` (`ADR-0011` Opção A); LGPD zero PII e supressão `n < 5` (`ADR-0005` Opção B).

## Conteúdo

- [Relatorio_F53_Auditoria_Estratificada_Tiers.pdf](Relatorio_F53_Auditoria_Estratificada_Tiers.pdf) — Relatório editorial dedicado da auditoria estratificada *ex-ante* (Camadas 1, 2 e 3), decomposição de determinantes de erro, ablação A/B *pooling* vs. treino restrito, tabela de atrito RECORD e sondagem GERINT-POA.
- [figures/fig_f53_01_tiers_performance.png](figures/fig_f53_01_tiers_performance.png) — MASE *pooled* e ΔR² mediano por Tier *ex-ante* nos 3 alvos (`gbdt_agaci`, `2019–2024`).
- [figures/fig_f53_02_error_drivers.png](figures/fig_f53_02_error_drivers.png) — Correlação de Spearman dos 6 determinantes *ex-ante* com MASE e ΔR² em UTI adulto.
- [figures/fig_f53_03_pooling_ablation.png](figures/fig_f53_03_pooling_ablation.png) — Ablação A/B: Treino Global (30 regiões) vs. Treino Restrito (`Tier 1+2` e `Tier 1`).
- [figures/fig_f53_04_region_scatter_uti.png](figures/fig_f53_04_region_scatter_uti.png) — Paradoxo dos polos terciários: porte (leitos UTI/dia) vs. MASE por Tier.

## Reprodutibilidade

```bash
uv run --no-sync --with pypdf --with reportlab python scripts/run_f53_tier_audit.py
```

Documentação completa da feature em [docs/features/53-auditoria-estratificada-tiers.md](../../features/53-auditoria-estratificada-tiers.md) e especificação formal em [spec/SPEC-f53-stratified-tier-audit.md](../../../spec/SPEC-f53-stratified-tier-audit.md).
