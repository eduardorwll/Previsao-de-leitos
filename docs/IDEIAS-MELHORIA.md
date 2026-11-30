# Ideias de Mudança e Melhoria — Previsão de Leitos

> Inventário exaustivo de todas as possibilidades: [`POSSIBILIDADES-MELHORIA.md`](POSSIBILIDADES-MELHORIA.md).
> Este documento é o resumo priorizado.

**Data:** 2026-11-28 · **Escopo:** V1 (RS) com trilha para V2 · **Fronteira:** pesquisa aberta
*Not for patient care or live clinical use.*

---

## 1. Sumário executivo

1. **O gargalo é informação, não arquitetura.** Oito experimentos foram rejeitados na régua
   (ENSO, temperatura, delta, neural, duas correções de capacidade, delta-first e stacking).
   Nenhum superou o campeão de forma uniforme.
2. **UTI é nowcast, não previsão.** O modelo não acrescenta variância explicada sobre a ocupação
   de duas semanas antes (ΔR² = 0,00) e explica apenas 7,8% da mudança. Chuva/API não contêm sinal
   para a mudança de UTI (ΔR² exógeno ≈ 0,005).
3. **Clínico tem sinal exógeno complementar; respiratório tem sinal autorregressivo/sazonal.**
   É onde há espaço para ganho sem dado novo — mas os ganhos são modestos (3–5%).
4. **A única alavancagem causal ainda não testada está aberta nos microdados:** SIVEP-Gripe/SRAG
   (CSV anonimizado). Magnitude incerta: o oráculo limita o MASE a ~−0,4% na mediana e a causa
   viral é ≈1,5% da UTI; o ganho plausível é em fase/eventos durante ondas, não em acurácia.
   Wastewater exige intervenção humana e fica adiado.

---

## 2. Base de evidência (o que já sabemos)

| Achado | Evidência | Implicação |
| :--- | :--- | :--- |
| MASE ≈ 0,94 (UTI) mas ΔR² = 0,078 | R² idêntico ao `y_origin` (0,9910) | Não chamar de previsão; é nowcast |
| Sinal exógeno UTI ≈ 0 | ΔR² 0,005 só com chuva/API | Nenhuma feature nova resolve |
| Sinal exógeno clínico real | ΔR² 0,163 só com exógenas; +4,7% MAE | Complementar, não substituto |
| Erro de fase 4,5–6,2 semanas | Fig. 7 / F35 | Atacar com modelo de *timing* |
| Pandemia é regime, não viés | 1,83× em 2021; Spearman erro×CNES ≈ 0 | Dados do período valem robustez, não MASE |
| Cobertura resolvida | AgACI: 0,79–0,83 | Manter a camada de intervalos |

---

## 3. Ideias por camada

### A. Dados (única alavancagem causal não testada)

| # | Ideia | Ganho esperado | Custo | Critério de parada |
| :--- | :--- | :--- | :--- | :--- |
| A1 | **SIVEP-Gripe/SRAG** como indicador líder (internações UTI por SRAG/COVID/VSR) | **Incerto**: MASE limitado pelo oráculo (−0,4%); fase/eventos plausível | Médio (ETL + lag) | **Aberto**; piloto RS 2020–21: ganho < 5% ou lag > 2 sem → parar |
| A2 | **Wastewater** (SARS-CoV-2/influenza) como alternativa ao SIVEP | **Incerto**: mesmo teto; granularidade dilui | Médio | **Humano** (sem CSV aberto) → adiar/descartar |
| A3 | **Ocupação UTI COVID** (2020–2022) | Robustez, não MASE (oráculo −0,4%) | Baixo-médio | Só se for para V2/regime |
| A4 | **SINAN leptospirose** (onda 2) | Médio em eventos | Médio | Sem acesso → aguardar |
| A5 | **Mobilidade/stringência** (2020–22) | Baixo fora de pandemia | Baixo | Não priorizar |
| A6 | **CNES habilitações COVID** | Corrige capacidade 2020–21 | Baixo | Já diagnosticado; usar onde validado |

### B. Modelagem

| # | Ideia | Ganho esperado | Custo | Critério |
| :--- | :--- | :--- | :--- | :--- |
| B1 | **Empilhar só o P50** (intervalos AgACI) | Recupera cobertura do F37 (0,763→0,82) | Baixo | Manter ΔR² ≥ 0,238 e MAE não pior |
| B2 | **Peso condicionado à volatilidade recente** (1 parâmetro, calibrado no ano anterior) | +2–4% MAE nas folds de regime | Baixo | Nenhuma fold pior e ΔR² ≥ 0,25 |
| B3 | **Modelo de timing do pico** (classificador “pico em k semanas”) | Fase de 5 → ≤3 semanas | Médio | Recall ≥ 0,6 e fase ≤ 3 |
| B4 | **Multi-horizonte direto** (h=1–4) para trajetória | Melhora forma/fase | Médio | ΔR² e fase melhores que h=2 |
| B5 | **Change-point/nowcast semanal** para detectar aceleração | Antecipação de surtos | Médio | Lead time ≥ 1 semana |
| B6 | **Pooling hierárquico** para regiões pequenas (bayes já existe) | Reduz erro em regiões pequenas | Médio | ΔR² maior sem piorar MASE |
| B7 | **Modelo delta dedicado para clínico** (com âncora parcial) | +3–5% MAE | Baixo | ΔR² ≥ 0,25 |

### C. Avaliação (barato e alto valor)

| # | Ideia | Por quê |
| :--- | :--- | :--- |
| C1 | **ΔR² e `sign_hit` como métricas primárias de “previsão”** (já instrumentados) | MASE é dominado pela âncora |
| C2 | **Recall e lead time de eventos** (surtos, picos) | É o que importa operacionalmente |
| C3 | **Erro de fase como gate** (≤ 2 semanas para “previsão”) | Hoje todos reprovam |
| C4 | **Relatar pooled e mediana entre folds** | Evita escolher o número conveniente |
| C5 | **Pré-registro por experimento** (mantido) | Evita racionalização *post hoc* |
| C6 | **Testes placebo** (choque aleatório, região trocada) | Detecta vazamento/artefato |

### D. Produto

| # | Ideia | Ganho |
| :--- | :--- | :--- |
| D1 | Comunicar **nowcast + incerteza** (não “previsão de demanda”) | Honestidade e utilidade |
| D2 | **Simulação de contingência** (SimPy) com bandas calibradas | Apoio a cenários, não decisão |
| D3 | Limiares de alerta baseados em **probabilidade de ultrapassar capacidade** | Métrica acionável |
| D4 | Relatório por região com **fase e incerteza** explícitas | Transparência |

### E. Engenharia e escala (V2)

| # | Ideia | Ganho |
| :--- | :--- | :--- |
| E1 | Extração nacional **incremental por UF** com `dry_run` e teto de custo | V2 sem estourar orçamento |
| E2 | Data lake 2 níveis (Polars) já implementado | Escala sem Dask |
| E3 | Reprodutibilidade (manifest, seeds, hash) | Auditoria |
| E4 | Monitoramento de deriva (PSI/KS por região) | Detecta regime novo cedo |

---

## 4. Priorização (impacto × esforço)

| Prioridade | Item | Impacto | Esforço |
| :--- | :--- | :--- | :--- |
| **1** | A1 SIVEP (piloto RS) | Médio (fase/eventos) | Médio |
| **2** | B1+B2 (P50 stacking + peso por regime) | Médio | Baixo |
| **3** | B3 timing do pico | Médio-alto (fase) | Médio |
| **4** | C2/C3 (eventos e fase como gates) | Médio (avaliação) | Baixo |
| **5** | B4 multi-horizonte | Médio | Médio |
| **6** | E1 V2 incremental | Alto (longo prazo) | Alto |
| **7** | A3/A5 pandemia | Baixo (robustez) | Baixo |

---

## 5. Roadmap sugerido

**30 dias**
- B1 (P50 stacking com intervalos AgACI) + B2 (peso por volatilidade), com critério estrito.
- C2/C3: adicionar recall/lead time e fase ao sumário da régua.
- Preparar ingestão SIVEP (schema, lag, LGPD) para plugar quando o acesso sair.

**60 dias**
- Piloto SIVEP RS 2020–2021 (critério de parada de 5%).
- B3 (timing do pico) em paralelo.
- Reavaliar o relatório com as novas métricas.

**90 dias**
- Se SIVEP funcionar: integrar e re-rodar a régua completa; decidir V2.
- Se não: registrar resultado negativo e congelar a linha de modelagem; manter o nowcast calibrado como produto.

---

## 6. O que **não** fazer

- Mais variantes de árvore/GBDT (esgotado).
- ENSO, temperatura, capacidade — rejeitados com evidência.
- Perseguir MASE: ele é dominado pela âncora.
- V2 nacional antes do sinal — escala amplia o erro.
- Escolher peso/base por regime **depois** de ver o resultado.

---

## 7. Como medir sucesso

| Métrica | Hoje | Meta |
| :--- | ---: | ---: |
| ΔR² UTI | 0,078 | ≥ 0,20 (com SIVEP) |
| ΔR² clínico | 0,225 | ≥ 0,25 |
| Erro de fase UTI | 5,5 sem | ≤ 3 sem |
| Cobertura P10–P90 | 0,81 | 0,78–0,82 |
| MASE UTI | 0,943 | ≤ 0,93 sem piorar folds |

O sucesso deve ser medido em **ΔR², fase e eventos** — não em MASE, que já está no seu limite
estrutural sem informação nova.
