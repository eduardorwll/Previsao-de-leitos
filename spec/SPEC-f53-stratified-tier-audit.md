# Especificação V1 — Feature `F53`: Auditoria Estratificada *Ex-Ante* por Prontidão de Dados (Tiers 1–3) e Diagnóstico de Heterogeneidade Regional (`spec/SPEC-f53-stratified-tier-audit.md`)

- **Status:** `implemented` *(Camadas 1, 2 e 3 executadas, verificadas e documentadas em `docs/features/53-auditoria-estratificada-tiers.md`)*
- **Etapa / Feature:** Etapa 3 (Extensão Diagnóstica V1 RS pós-Onda 3) — Feature `F53 — Tiered Reporting & Sentinel Analysis`
- **ADRs de Referência:** [ADR-0001](../docs/adr/0001-structural-monotonicity.md), [ADR-0003](../docs/adr/0003-causal-ex-ante-splits-and-calibration.md), [ADR-0005](../docs/adr/0005-data-layer-and-lgpd.md) (Opção B), [ADR-0011](../docs/adr/0011-transicao-avaliacao-2025.md) (Opção A), [ADR-0012](../docs/adr/0012-promocao-gbdt-agaci.md)
- **Diretrizes Científicas:** `TRIPOD+AI` (elegibilidade *ex-ante* e reporte estratificado), `PROBAST+AI` (Domínio 1 — mitigação de viés de seleção), `RECORD` (rastreabilidade de exclusões)

> **Fronteira Obrigatória:** Todos os relatórios, figuras e tabelas gerados sob esta especificação são exclusivamente de **pesquisa e avaliação metodológica** (*"Not for patient care or live clinical use"*). O **holdout `2026` permanece 100% lacrado**; `2025` é avaliado exclusivamente em modo provisório (`semana_epi <= 44`); todas as saídas publicadas respeitam supressão **LGPD (`n < 5`)**.

---

## 1. Problema Científico e Motivação

O benchmark consolidado (`v20_clean_baseline`, `F48–F52`) agrega 30 regiões de saúde do RS em métricas estaduais únicas. Uma sondagem diagnóstica prévia sobre `2019–2024` revelou **dois regimes de falha opostos** que ficam mascarados na média estadual:

1. **Falha por fragilidade cadastral / baixo volume:** regiões com lacunas de capacidade CNES (`zero_cap_rate > 0%`, correlação de Spearman com erro em UTI adulto `r_MASE = +0,390, p = 0,036`; `r_ΔR² = -0,428, p = 0,021`) ou volume nulo/diminuto (`Região 18 - Araucárias` com `0` leitos UTI; `Região 19 - Botucaraí` com `28,8%` sem CNES e `MASE = 1,298`).
2. **Paradoxo da saturação em polos completos:** regiões terciárias com melhor cadastro e hospitais-escola (`Capital/POA` `MASE = 1,014 / ΔR² = -0,010`; `Sul` `MASE = 1,024 / ΔR² = -0,051`) **não** superam a persistência em UTI devido à **censura pela oferta** (ocupação crônica ~95–100% convertendo excesso em fila reprimida não observada no SIH) e ao **transbordamento inter-regional (`W_ref`)**.

A Feature `F53` formaliza um protocolo auditável para **estratificar *ex-ante* as regiões por prontidão de dados**, **diagnosticar quantitativamente por que cada estrato acerta ou falha** e **testar (sem viés de seleção) o impacto de treinar no estado inteiro vs. apenas em regiões elegíveis**.

---

## 2. Regras Não Negociáveis Anti-Viés (PROBAST+AI / TRIPOD+AI)

1. **Proibição absoluta de seleção *ex-post*:** nenhuma região pode ser incluída, excluída ou reclassificada com base em `MASE`, `ΔR²`, `cobertura` ou qualquer métrica de erro de validação/teste.
2. **Causalidade estrita da classificação (`<= y - 2`):** em cada *fold* `y`, o Tier de cada região é computado **exclusivamente** sobre a janela de treino `ano_epi <= y - 2` (jamais usando `y - 1` ou `y`).
3. **Preservação do Benchmark Oficial (Camada 1):** o placar oficial do repositório permanece calculado sobre todas as regiões ativas do RS; relatórios por Tier são **estritamente complementares e diagnósticos** e nunca substituem a régua estadual na catraca *Champion–Challenger*.
4. **Transparência de atrito amostral (`RECORD`):** toda região excluída de um estrato (ex.: `Região 18 - Araucárias` por `uti_beds == 0` e `cnes_uti == 0`) é listada explicitamente em tabela de atrito com motivo determinístico.
5. **Holdout `2026` lacrado:** guarda programática bloqueando qualquer ano `>= 2026` e restringindo `2025` a `semana_epi <= 44`.

---

## 3. Arquitetura em 3 Camadas

### Camada 1 — Benchmark Estadual Completo (Referência Imutável)
- Mantém todas as `29` regiões com UTI ativa (e todas as `30` em clínico/respiratório), com *pooling* estadual completo (`v20_clean_baseline`).
- Serve como denominador obrigatório de comparação para qualquer recorte das Camadas 2 e 3.

### Camada 2 — Estratificação *Ex-Ante* em 3 Tiers + Diagnóstico de Heterogeneidade
Classificação determinística computada exclusivamente em `train_df` (`ano_epi <= y - 2`):

| Tier | Nome | Critério *Ex-Ante* (somente `<= y - 2`) | Hipótese de comportamento |
| :---: | :--- | :--- | :--- |
| **Tier 0** | **Sem oferta no alvo** | `mean(ocupacao) == 0` e `mean(cnes_sus) == 0` | Excluída do denominador do alvo específico (registrada em tabela de atrito `RECORD`) |
| **Tier 1** | **Polos Terciários / Dados Completos** | `zero_cap_rate == 0%`, `g3_viol_rate < 5%`, `leitos_dia >= 30` e `hu_diarias > 0` | Alta completude cadastral, porém sujeita a censura pela oferta (~95–100%) e *spillover* `W_ref` |
| **Tier 2** | **Interior Estável** | Não-Tier 1 com `zero_cap_rate == 0%` e `leitos_dia >= 10` | Sazonalidade mais limpa e menor censura de teto |
| **Tier 3** | **Cadastro Frágil / Baixo Volume** | `zero_cap_rate > 0%` ou `0 < leitos_dia < 10` | Alta variância amostral e distorção por capacidade CNES ausente |

**Experimentos obrigatórios na Camada 2 (`2019–2024` primário + `2025 <= 44` provisório):**
1. **Avaliação estratificada por Tier** sobre `v20_clean_baseline` (`gbdt_agaci`, `ridge_monotone_agaci`, `persistencia`) nos 3 alvos (`uti_adulto`, `clinico`, `respiratorio`), reportando `MASE_macro`, `MASE_pooled`, `ΔR²`, `sign_hit`, `coverage_p10_p90`, `peak_abs_weeks`, `xcorr_lag` e `event_mae` com IC 95% via *bootstrap* por bacia.
2. **Ablação *Pooling vs. Subconjunto* (A/B pré-registrado):** comparar:
   - **(A) Treino Global → Avaliação no Tier** (*pooling* nas 30 regiões, medido separadamente em Tier 1, Tier 2 e Tier 3);
   - **(B) Treino Restrito ao Tier → Avaliação no Tier** (treinar o modelo apenas nas regiões de Tier 1+2 sem Tier 3, e apenas em Tier 1).
   - *Critério pré-registrado:* só justifica restringir o treino se **(B)** reduzir `MASE_pooled` em `>= 2,0%` **e** elevar `ΔR²` em `>= +0,02` sem reduzir cobertura abaixo de `80%` nem violar monotonicidade (`0` viol.). Caso contrário, comprova-se que **remover regiões do treino destrói poder estatístico** e o *pooling* global deve ser mantido.
3. **Decomposição Explicativa de Erro entre Regiões (Análise de Resíduos):**
   - Regressão/correlação não-paramétrica (Spearman + regressão robusta sobre `MASE` e `ΔR²` regionais) contra 6 determinantes *ex-ante*:
     1. `zero_cap_rate` (lacuna cadastral CNES);
     2. `saturation_rate` (fração de semanas com `ocupacao / cnes_sus >= 0,90`, proxy de censura pela oferta);
     3. `g3_viol_rate` (contradições `> 130%`);
     4. `volume_beds` (porte médio em leitos/dia);
     5. `demand_cv` (volatilidade / choque de regime);
     6. `external_inflow_share` (proporção de fluxo de referência externo via `W_ref`, medindo *spillover*).

### Camada 3 — Estudo-Piloto *Sentinel Site* (Condicional — POA / Região 10)
- **Pré-condição (Critério de Parada):** verificar se existe série histórica contínua e aberta de fila regulada (`GERINT-POA`) cobrindo ao menos `2021–2024` (além da janela pontual já auditada em `F11`).
- **Se disponível:** testar em experimento isolado para `Região 10 - Capital e Vale do Gravataí` o alvo de **demanda não-censurada** (`ocupação_SIH + fila_GERINT`) contra `ocupação_SIH` pura, verificando se desobstruir o teto físico eleva `ΔR²` de `-0,010` para `>= 0,20`.
- **Se indisponível em série histórica contínua:** encerrar Camada 3 por critério de parada pré-registrado e documentar a lacuna de dados como principal alavanca futura para polos terciários.

---

## 4. Estrutura de Código, Testes e Artefatos

```text
src/previsao_leitos/audit/
└── tier_analysis.py                      # Classificador ex-ante Tier 0-3, ablação A/B, decomposição de erro e guarda 2026

tests/unit/
└── test_tier_analysis.py                 # Testes unitários + Prove-It (C-09): invariância a perturbações futuras (> y-2),
                                          # bloqueio 2026, tabela de atrito RECORD e supressão LGPD n < 5

scripts/
└── run_f53_tier_audit.py                 # Executor reprodutível + gerador de relatório PDF editorial específico da F53

reports/runs/f53_tier_audit/
├── tier_assignments_by_fold.csv          # Classificação ex-ante por fold (2019-2025<=44)
├── tier_metrics_summary.csv              # Métricas completas por Tier × alvo × modelo
├── pooling_ablation_folds.csv            # A/B Treino Global vs. Treino Restrito (Tier 1+2 / Tier 1)
├── error_drivers_correlation.csv         # Decomposição explicativa (Spearman + p-valor + regressão robusta)
├── attrition_table.csv                   # Tabela de atrito RECORD (ex.: Região 18)
└── run_manifest.json                     # Manifesto SHA-256, seed=42, zero_2026_verified=true

docs/features/
└── 53-auditoria-estratificada-tiers.md   # Documentação científica completa da F53 + relatório PDF específico em docs/RELEASES/
```

---

## 5. Critérios de Aceitação e Parada

- **Qualidade mecânica:** `ruff check src tests scripts` (`0`), `mypy src` (`0`), `scripts/check_constraints.py src tests scripts` (`OK`), `pytest -m "not bigquery" --cov=src/previsao_leitos --cov-fail-under=80` (`>= 80%`), zero arquivos de IA no Git e revisão por **Verificador Independente (somente leitura)**.
- **Critério científico de sucesso da F53:** entregar explicação quantitativa auditada (com `p`-valores, IC 95% e figuras 300 DPI) de *por que* regiões de Tier 1, Tier 2 e Tier 3 divergem em desempenho, **e** veredito objetivo sobre a ablação *Treino Global vs. Treino Restrito* — aceitando ou rejeitando o treino restrito estritamente pelo critério pré-registrado (`MASE_pooled <= -2,0%` e `ΔR² >= +0,02`, cobertura `>= 80%`, `0` viol.).
- **Critério de parada (Camada 3):** se `GERINT-POA` não tiver série semanal contínua `2021–2024` acessível sem autenticação privada, encerrar Camada 3 sem inventar proxies sintéticos.
