# Especificação V1 — Feature `F54`: Higienização Estrutural por Macrorregião de Saúde (7 Super-Regiões RS) e Análise de Influência *Leave-Region-Out*

- **Status:** `implemented` *(Braços A e B executados, verificados e documentados em `docs/features/54-higienizacao-superregioes.md`)*
- **Etapa / Feature:** Etapa 3 (Extensão Diagnóstica V1 RS pós-F53) — Feature `F54 — Macroregion Hygiene & Leave-Region-Out Sensitivity`
- **ADRs de Referência:** [ADR-0001](../docs/adr/0001-structural-monotonicity.md), [ADR-0003](../docs/adr/0003-causal-ex-ante-splits-and-calibration.md), [ADR-0005](../docs/adr/0005-data-layer-and-lgpd.md) (Opção B), [ADR-0011](../docs/adr/0011-transicao-avaliacao-2025.md) (Opção A), [ADR-0012](../docs/adr/0012-promocao-gbdt-agaci.md)
- **Diretrizes Científicas:** `TRIPOD+AI`, `PROBAST+AI` (Domínio 1 — mitigação de viés de seleção), `RECORD` (rastreabilidade de exclusões)

> **Fronteira Obrigatória:** *Not for patient care or live clinical use.* Holdout **`2026` 100% lacrado** (`zero_2026_verified = true`); avaliação `2025` truncada em `semana_epi <= 44` (`ADR-0011` Opção A); conformidade **LGPD** com zero PII e supressão `n < 5` em saídas publicadas (`ADR-0005` Opção B).

---

## 1. Pergunta Científica e Separação Anti-Viés

A Feature `F53` demonstrou que excluir o `Tier 3` do treino melhora `uti_adulto` (`−2,34%` MASE, `+0,073 ΔR²`), mas a análise por **Macrorregiões de Saúde oficiais do RS (7 super-regiões SES-RS)** mostrou que o desempenho ruim de super-regiões inteiras (Sul `0,988`, Norte `0,983`, Centro-Oeste `0,982`, Metropolitana `0,979`) pode resultar da mistura de 1–2 regiões com falhas estruturais (cadastro CNES intermitente, censura física de polo terciário sem fila `GERINT`, ou quebra cadastral `G3`) com regiões estáveis.

Para testar a higienização de regiões específicas **sem incorrer em *cherry-picking* pós-hoc**, a `F54` impõe dois braços separados e complementares:

1. **Braço A — Higienização *Ex-Ante* (Avaliação-only vs. Re-treino Higienizado):**
   - Exclusões calculadas **estritamente sobre a janela passada de treino (`ano_epi <= y − 2`)** segundo 3 filtros físicos/cadastrais pré-registrados:
     - **Filtro A (Cadastro CNES frágil / baixo volume / intermitência):** `zero_cap_rate > 0%` OU `volume_beds < 5,0` leitos/dia OU `demand_cv > 1,5`.
     - **Filtro B (Polo terciário saturado sem fila regulada aberta):** `has_hu == True` E `volume_beds >= 40,0` leitos/dia (em `uti_adulto`, onde há censura pela oferta sem série histórica `GERINT`).
     - **Filtro C (Quebra estrutural / anomalia cadastral intra-série):** `g3_viol_rate >= 5,0%` OU salto administrativo de capacidade CNES `> 2,0×` YoY na janela de treino.
   - Quatro cenários avaliados (`Completo`, `Sem Filtro A`, `Sem Filtro B`, `Higienizado A+B+C`) em **dois modos**:
     1. **Avaliação-only:** mantém o modelo treinado globalmente nas 30 regiões (`gbdt_agaci`) e compara as métricas *Antes vs. Depois* em cada Macrorregião e no estado.
     2. **Re-treino Higienizado:** re-treina `gbdt_agaci` (`seed = 42`) apenas sobre as regiões que passam no filtro *ex-ante* (congelado na janela `<= 2017` para comparabilidade entre os 6 folds `2019–2024`, com verificação prospectiva explícita em `2024` e `2025 <= 44`), aplicando a trava pré-registrada: `ΔMASE_pooled <= −2,0%`, `Δ(ΔR²) >= +0,02`, cobertura `>= 80%` e `0` violações monotônicas.
2. **Braço B — Diagnóstico de Influência *Leave-Region-Out* (Sensibilidade):**
   - Para cada região `r` dentro de sua Macrorregião `M`, calcula o impacto exato (`ΔMASE_pool` e `Δ(ΔR²)`) ao removê-la isoladamente da super-região `M` e do estado, distinguindo **falha concentrada em outlier** de **falha sistêmica da super-região**.

---

## 2. Mapa Oficial das 7 Super-Regiões (Macrorregiões de Saúde SES-RS)

- **Centro-Oeste:** Regiões `01`, `02`, `03`
- **Metropolitana:** Regiões `04`, `05`, `06`, `07`, `08`, `09`, `10`
- **Missioneira:** Regiões `11`, `12`, `13`, `14`
- **Norte:** Regiões `15`, `16`, `17`, `18`, `19`, `20`
- **Sul:** Regiões `21`, `22`
- **Serra:** Regiões `23`, `24`, `25`, `26`
- **Vales:** Regiões `27`, `28`, `29`, `30`

---

## 3. Artefatos Reproduzíveis Obrigatórios

- Módulo: `src/previsao_leitos/audit/macroregion_hygiene.py`
- Testes unitários e *Prove-It* (`C-09`): `tests/unit/test_macroregion_hygiene.py`
- Executor + gerador do PDF 6 capítulos: `scripts/run_f54_macroregion_hygiene.py`
- Artefatos numéricos e manifesto SHA-256: `reports/runs/f54_macroregion_hygiene/`
- Relatório PDF editorial (6 capítulos, 8 figuras 300 DPI Okabe-Ito): `docs/RELEASES/f54-higienizacao-superregioes/Relatorio_F54_Higienizacao_Superregioes_RS.pdf`
