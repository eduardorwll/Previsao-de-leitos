# Especificação V1 — Feature `F55`: Higienização Cirúrgica, Efeito Espelho e Calibração Focada nas 3 Super-Regiões Críticas (Sul, Norte e Metropolitana)

- **Status:** `implemented` *(4 experimentos executados, verificados e documentados em `docs/features/55-foco-sul-norte-metropolitana.md`)*
- **Etapa / Feature:** Etapa 3 (Extensão Focada V1 RS pós-F54) — Feature `F55 — Focus Macroregions (Sul, Norte, Metropolitana)`
- **ADRs de Referência:** [ADR-0001](../docs/adr/0001-structural-monotonicity.md), [ADR-0003](../docs/adr/0003-causal-ex-ante-splits-and-calibration.md), [ADR-0005](../docs/adr/0005-data-layer-and-lgpd.md) (Opção B), [ADR-0011](../docs/adr/0011-transicao-avaliacao-2025.md) (Opção A), [ADR-0012](../docs/adr/0012-promocao-gbdt-agaci.md)
- **Diretrizes Científicas:** `TRIPOD+AI`, `PROBAST+AI` (Domínio 1), `RECORD`

> **Fronteira Obrigatória:** *Not for patient care or live clinical use.* Holdout **`2026` 100% lacrado** (`zero_2026_verified = true`); avaliação `2025` truncada em `semana_epi <= 44` (`ADR-0011` Opção A); conformidade **LGPD** zero PII e supressão `n < 5` (`ADR-0005` Opção B).

---

## 1. Escopo Territorial (15 Regiões = 50% do RS)

- **Sul (`2`):** `R21 Sul`, `R22 Pampa`
- **Norte (`6`):** `R15 Caminho das Águas`, `R16 Alto Uruguai Gaúcho`, `R17 Planalto`, `R18 Araucárias`, `R19 Botucaraí`, `R20 Rota da Produção`
- **Metropolitana (`7`):** `R04 Belas Praias`, `R05 Bons Ventos`, `R06 Vale do Paranhana e Costa Serra`, `R07 Vale dos Sinos`, `R08 Vale do Caí e Metropolitana`, `R09 Carbonífera/Costa Doce`, `R10 Capital e Vale do Gravataí`

---

## 2. Quatro Experimentos Controlados

1. **Exp. 1 — Higienização Cirúrgica *Ex-Ante* (`zero_cap_rate > 5%` OU `volume_beds < 5,0`):**
   - Corrige o excesso do Filtro C da `F54` (preserva `R07 Vale dos Sinos`) e mantém polos HU (`R10`, `R17`, `R21`) no conjunto de treino.
   - Compara `M0` (Global 30 reg.), `M1` (Global cirúrgico) e `M2` (Corredor `Sul+Norte+Metropolitana` cirúrgico) em `2019–2024` e prospectivamente em `2024` e `2025 <= 44` (`gbdt_agaci`, `seed = 42`).
2. **Exp. 2 — Estratificação Dual Interna + Consolidação Espacial na Norte (`R17+R18+R19+R20`):**
   - Compara sub-estratos internos (Entorno Limpo vs. Núcleo Saturado vs. Cadastro Degenerado) e testa a agregação conservativa de massa das 3 micro-regiões intermitentes da Norte (`R18`, `R19`, `R20`) ao polo receptor `R17 Planalto`.
3. **Exp. 3 — Calibração Conformal Focada por Super-Região (Correção de Cobertura `< 80%`):**
   - Ajusta fator conformal multiplicativo causal sobre o ano de calibração (`y − 1`) por Macrorregião (Sul, Norte, Metropolitana) buscando atingir cobertura empírica `>= 80%` em cada uma das 3 super-regiões mantendo `0` violações monotônicas.
4. **Exp. 4 — Diagnóstico do Efeito Espelho (`UTI adulto` vs. `Clínico` vs. `Respiratório`):**
   - Contrasta os 3 alvos nas mesmas 15 regiões, documentando quantitativamente que os polos `R10`, `R17` e `R21` lideram em `clinico` (`ΔR² 0,19–0,41`) e sofrem censura pela oferta em `uti_adulto`.

---

## 3. Critérios Pré-Registrados e Artefatos

- **Trava de promoção de treino:** `ΔMASE_pooled <= −2,0%`, `Δ(ΔR²) >= +0,02`, cobertura `>= 80%`, `0` violações monotônicas.
- **Módulo:** `src/previsao_leitos/audit/focus_macroregions.py`
- **Testes *Prove-It* (`C-09`):** `tests/unit/test_focus_macroregions.py`
- **Executor e Gerador PDF:** `scripts/run_f55_sul_norte_metro.py`, `scripts/build_relatorio_f55.py`
- **Relatório PDF Editorial F55 (`6` capítulos, `8` figuras 300 DPI):** `docs/RELEASES/f55-sul-norte-metropolitana/Relatorio_F55_Sul_Norte_Metropolitana_RS.pdf`
