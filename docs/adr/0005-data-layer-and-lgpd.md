# ADR-0005: Camada de Dados Parametrizada (BigQuery + Polars + DataLad) e Fronteira LGPD

- **Status:** ACCEPTED
- **Data:** 2026-11-24 · **Emenda:** 2026-11-30 (Opção B)

## Contexto e Decisão

O script legado executa SQL BigQuery via f-string, escaneia tabelas amplas sem `dry_run`, usa cache Parquet sem chave de parâmetros nem escrita atômica, depende de um `flood_dataset_2010_2025.parquet` órfão fora do repositório e cobre apenas ~10% dos municípios brasileiros (estações INMET). Além disso, a entrada em dados de internação (`SIH-SUS`) exige salvaguardas estritas da LGPD.

**Decisão:**
1. **Arquitetura Medallion (Bronze/Silver/Gold)** sobre Parquet particionado lido via **`polars`** (*lazy/streaming*, preservando zeros à esquerda em códigos IBGE/CNES) e versionado em layout **YODA (`datalad`)** para reprodutibilidade (`datalad rerun`).
2. **Acesso BigQuery seguro:** 100% parametrizado (`ScalarQueryParameter`), checagem prévia de custo (`dry_run=True`), teto configurável (`PREVISAO_MAX_BQ_MB`), colunas explícitas e cache atômico indexado por SHA-256 de `(query + parâmetros + versão de schema)`.
3. **Cobertura territorial de 100%:** substituir dependência exclusiva de estações pontuais INMET por grade contínua (`MERGE-CPTEC` / `ERA5-Land`) integrada a cotas físicas (`ANA/SGB`), relevo/inundação (`Sentinel-1 SAR` + `DEM/HAND` em `SIRGAS 2000`) e malha viária (`OSMnx`).
4. **Fronteira LGPD inegociável:** microdados hospitalares (`SIH-SUS`, `SINAN`, `GERINT`) são **sempre agregados na consulta de origem** (zero colunas identificadoras/PHI no disco local), passando por verificação automática de **supressão primária e complementar de pequenas células** ($n < 5$).

## Alternativas Rejeitadas

- **Pandas eager em memória com arquivo Parquet monolítico:** propenso a OOM em máquina local (6,9 GiB RAM) e lento nos rolling windows.
- **Baixar AIHs individuais com dados demográficos finos localmente:** eleva superfície de risco LGPD sem benefício para modelagem de capacidade hospitalar agregada.

## Consequências

Exige definição explícita de contratos `pandera` e testes com adaptador local (`ParquetFixtureAdapter`) para que todo o CI rode rápido e sem credenciais GCP.

## Emenda 2026-11-30 — Opção B: Fronteira LGPD `n < 5` e Microdados SRAG (Deliberação R1)

- **Contexto da emenda:** A auditoria de `5b6fa66` identificou três desvios operacionais em relação à redação genérica do item 4 acima: (a) `scripts/build_rs_panel_v3.py:104` desabilita a supressão nas séries regionais (`suppress_demand_microstrata=False`) porque o mascaramento de contagens semanais `0 < n < 5` nos alvos de modelagem (`respiratorio_internacoes`, `trauma_internacoes`, `leptospirose_internacoes`) distorceria o treinamento e o cálculo de métricas; (b) `data/processed/srag_uti_region_week.parquet` foi gerado sem `suppress_small_cells` (`3.709` linhas `0 < srag_uti_adm < 5` e `2.505` linhas `0 < srag_covid_uti < 5`); e (c) seis arquivos de microdados brutos `data/raw/srag/INFLUD19.parquet`..`INFLUD24.parquet` (~290,6 MiB, 194 colunas) permaneceram em disco após o piloto F43.
- **Decisão formal (Opção B — aprovada pelo usuário em 2026-11-30):**
  1. **Escopo exato da supressão `n < 5` (`suppress_small_cells`):** a supressão primária e complementar de pequenas células ($0 < n < 5$) é **obrigatória** em todas as **tabelas e saídas publicadas** (relatórios de auditoria, relatório técnico-científico em PDF, CSVs comparativos por região como `comparison.csv`) e nos **agregados derivados de microdados SIVEP-Gripe** (`data/processed/srag_uti_region_week.parquet` e agregação regional semanal não-UTI + corte *vintage* `DT_DIGITA <= t_0` para `H2`/`H3`). As **séries regionais semanais agregadas de demanda hospitalar** nos painéis internos de modelagem (`rs_modeling_panel_v3.parquet` e `rs_modeling_panel_v3_2025.parquet`) são preservadas sem supressão de pequenas células para integridade estatística do treinamento e da avaliação.
  2. **Zero PII inegociável:** permanece estritamente proibida a ingestão ou persistência de qualquer coluna identificadora/PHI (`CPF`, `CNS`, `nome`, `nascimento`, `prontuário` ou identificadores individuais) em consultas, *cache* ou painéis (`validate_no_pii_columns`).
  3. **Extração coordenada `H2`/`H3` e remoção obrigatória de microdados brutos SRAG:** como `data/raw/srag/` contém atualmente `INFLUD19.parquet`..`INFLUD24.parquet` (`2019–2024`), antes de apagar os microdados brutos SRAG na Fatia 1B (`D1`/`D3`), o pipeline deve obter `INFLUD25` (`<= semana 44`, **sem jamais ler arquivos de 2026**) ou documentar explicitamente cobertura `2019–2024` com *left-join*/tratamento nulo para `2025`, extraindo e persistindo a agregação regional semanal SRAG **não-UTI** com corte *vintage* `DT_DIGITA <= t_0` necessária para as hipóteses `H2` e `H3`, usando calendário ISO consistente (`dt.iso_year()` + `dt.week()`) e aplicando `suppress_small_cells` ($n < 5$); concluída a gravação verificada dos agregados regionais SRAG (incluindo `srag_uti_region_week.parquet` com supressão $n < 5$), todos os arquivos brutos `data/raw/srag/INFLUD*.parquet` (`INFLUD19..24` e eventual `INFLUD25`) devem ser removidos do disco local.
  4. **Alinhamento documental sem contradições:** atualizar o banner de conformidade LGPD no gerador do relatório técnico (`scripts/build_relatorio_tecnico.py`) e nos guias correlatos para declarar explicitamente: *"LGPD: zero PII; supressão n < 5 nas saídas publicadas e agregados SRAG; sem microdados individuais em disco"*, mantendo coerência total entre código, ADRs e PDF.
