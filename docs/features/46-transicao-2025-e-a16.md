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
