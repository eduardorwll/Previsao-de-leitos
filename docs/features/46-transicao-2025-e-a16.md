# F46 — Transição para 2025 e bloqueio do A16 (SINAN)

**Status:** em andamento · **Data:** 2026-11-30 · **Escopo:** V1 (RS)
**Fronteira:** pesquisa; *not for patient care or live clinical use*

## 1. A16 — SINAN leptospirose (bloqueado no ambiente)

- **FTP do DATASUS** (`ftp.datasus.gov.br`) sem resposta neste ambiente (HTTP e FTP bloqueados).
- **TABNET** (`tabnet.datasus.gov.br`): formulário abre (200), mas consultas programáticas
  (POST/GET com parâmetros) travam ou retornam "Tabela de conversão não encontrada".
- **OpenDataSUS** não tem SINAN leptospirose; **Brasil.IO** só tem COVID agregado.
- **Conclusão:** A16 exige intervenção humana (acesso institucional/rede) → adiado.

## 2. Transição para 2025 (ADR-0011)

- Builder passou a aceitar `--max-year 2025 --holdout-year 2026`; gerado
  `data/processed/rs_modeling_panel_v3_2025.parquet` (25.020 linhas, 2010–2025).
- **Pré-requisito pendente:** o OOF hidrológico (F03) para em 2024. A avaliação de 2025
  feita agora é **ponte** (features F03 nulas em 2025; o GBDT trata nulos).

## 3. Avaliação-ponte 2025 (não promovível)

| Alvo | MASE | Cobertura | ΔR² | Fase (sem.) |
| :--- | ---: | ---: | ---: | ---: |
| UTI adulto | 0,983 | 0,794 | 0,011 | 11,4 |
| Clínico | 0,954 | 0,777 | 0,130 | 6,6 |
| Respiratório | 0,854 | 0,813 | 0,243 | 7,8 |

**Leitura:** a acurácia se mantém (MASE < 1), mas o ΔR² da UTI continua ~0 (nowcast) e a
fase piora (11,4 sem.) — provavelmente por (i) F03 ausente em 2025 e (ii) eventual
censura do SIH no fim de 2025. **Não usar para promoção.**

## 4. Plano para a avaliação fiel

1. Regenerar o OOF F03 com split treino ≤2023 / calibração 2024 (mudança no
   `run_rs_f03_hydrology.py`), cobre 2025.
2. Reconstruir o painel 2025 com o OOF completo.
3. Rodar a régua 2025 (e folds 2019–2025) e comparar com o campeão.
4. Verificar G4 (censura 2025).
5. Promover o default (2025 avaliação, 2026 holdout) e atualizar os testes.

## 5. Estado

- Painel 2025 gerado (não promovido a default).
- ADR-0011 registra a decisão.
- A16 adiado por bloqueio de acesso.

## 6. OOF F03 regenerado (concluído)

- `run_rs_f03_hydrology.py` parametrizado (`--max-year`, `--train-end-year`, `--cal-year`).
- OOF 2025 gerado em **2m36** (ROCm, 14 folds, 0% violação de monotonicidade):
  `data/processed/rs_f03_hydro_oof_v3_2025.parquet` (24.960 linhas, 1.500 em 2025).
- Painel 2025 reconstruído com o OOF completo (0 nulos nas features F03).

## 7. Avaliação fiel 2025 (OOF completo)

| Alvo | MASE | Cobertura | ΔR² | Fase |
| :--- | ---: | ---: | ---: | ---: |
| UTI adulto | 0,982 | 0,795 | 0,019 | 12,1 sem. |
| Clínico | 0,955 | 0,777 | 0,123 | 6,7 sem. |
| Respiratório | 0,854 | 0,814 | 0,244 | 7,3 sem. |

## 8. Censura de 2025 (G4 FAIL)

- G4 = **37,9%** de queda nas últimas 4 semanas (limite 25%) → **ano não fechado**.
- Sensibilidade excluindo a cauda (semanas ≤44):

| Alvo | MASE | ΔR² | Fase |
| :--- | ---: | ---: | ---: |
| UTI adulto | **0,965** | **0,078** | 11,9 sem. |
| Clínico | 0,983 | −0,012 | 6,7 sem. |
| Respiratório | 0,850 | 0,233 | 6,8 sem. |

**Leitura:** a cauda censurada degradava a UTI; sem ela, o ΔR² volta ao padrão (~0,078,
nowcast). A fase alta é ruído de fold única e não deve ser interpretada como regressão.

## 9. Estado da transição

- **Técnico:** completo (OOF + painel + avaliação).
- **Provisório:** 2025 deve ser avaliado sem as ~8 últimas semanas até o SIH fechar.
- **Default:** mantido em 2025 (holdout) por segurança; promoção a 2026 ocorre após a
  atualização dos testes e a confirmação da maturidade dos dados.

## 10. Modo truncado oficial (implementado)

- `backtest --eval-max-week N` trunca a avaliação na semana N (ex.: 44), preservando o treino.
- O `run_manifest.json` passa a registrar `eval_max_week`, `g4_right_censoring` e `g4_alert`.
- Execução de referência (`f46_trunc`): UTI 2025 truncado, **G4 = 37,95% → g4_alert=true**.

## 11. Nowcast da cauda (testado, não aprovado)

Chain-Ladder ajustado no triângulo de atraso (2020–2024):

| Delay (sem.) | Completude F(d) |
| ---: | ---: |
| 0 | 0,145 |
| 2 | 0,450 |
| 4 | 0,704 |
| 6 | 0,908 |
| 8 | 1,000 |

Fatores aplicados em 2025: semana 50 = 1,05; 51 = 1,10; 52 = 1,21.
Semanas 45–49 já estão em delay 8–12 (completas), fator 1,0.

| UTI 2025 | MASE | ΔR² | Fase |
| :--- | ---: | ---: | ---: |
| Bruto | 0,982 | 0,019 | 12,1 |
| Corrigido (nowcast) | 0,989 | 0,004 | 11,9 |

**Veredito:** o nowcast **não corrige** a censura de patient-days. O triângulo mede
**internações**; a queda do G4 está nas **diárias**, que têm estrutura de atraso própria
(não observada). Aplicar o fator de internações às diárias é uma aproximação inválida.
**Decisão:** usar o modo truncado como avaliação provisória; não promover o nowcast.

## 12. Critério de "2025 provisório" (ADR-0011)

- **Resultado:** publicar 2025 truncado (≤44) como **provisório**, com G4 no manifesto.
- **Promoção:** só com o SIH fechado (G4 ≤ 10%) e avaliação sem truncamento.
- **Re-run:** basta repetir `backtest --folds 2025 --allow-holdout` quando os dados
  atualizarem; o manifesto sinaliza se o G4 ainda está FAIL.

## 13. Consolidação Pós-Auditoria (Onda 1 — `ADR-0011` Opção A e `v20_clean_baseline`)

- Em **2026-11-30**, a Emenda **Opção A** da [ADR-0011](../adr/0011-transicao-avaliacao-2025.md)
  consolidou `SplitPolicy.holdout_year = 2026` no repositório (`panel_builder.py`, `cli/main.py`,
  `build_rs_modeling_panel.py` e `hierarchical_bayes.py`), separou de forma imutável
  `rs_modeling_panel_v3.parquet` (`ano_epi <= 2024`) de `rs_modeling_panel_v3_2025.parquet`
  (`ano_epi <= 2025`), restringiu `--eval-max-week 44` exclusivamente ao ano `2025` e regenerou
  o OOF causal F03 (`rs_f03_hydro_oof_v3_2025.parquet`, `15` folds, `0` violações `autograd`).
- A linha de base limpa `reports/runs/v20_clean_baseline/` (`2019–2024` + `2025 <= 44`, `G4 = 37,95%`)
  substitui as execuções ponte e `f46_final` como referência oficial de comparação para a Onda 2.
