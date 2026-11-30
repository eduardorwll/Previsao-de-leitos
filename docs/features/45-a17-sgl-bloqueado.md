# F45 — A17 (e-SUS SG): bloqueado no acesso e estruturalmente limitado

**Status:** encerrado · **Data:** 2026-11-30 · **Escopo:** V1 (RS)
**Fronteira:** pesquisa; *not for patient care or live clinical use*

## 1. O que foi tentado

Catálogo aberto do OpenDataSUS: `dadosabertos.saude.gov.br/dataset/notificacoes-de-sindrome-gripal-leve-<ano>`,
com recursos por UF ("Dados RS", lotes 1..12) e dicionário. Acesso pretendido: microdados
de SG (casos leves/moderados) por município/data, para um nowcast sindrômico.

## 2. Evidência de acesso

| Tentativa | Resultado |
| :--- | :--- |
| `HEAD` no Parquet do SRAG (controle) | **200** |
| `GET` no CSV SGL 2024/uf=RS/lote=1 | **403 AccessDenied** |
| `GET` no CSV SGL 2022/uf=RS/lote=1 | **403 AccessDenied** |
| Listagem do bucket (`?list-type=2&prefix=SGL/...`) | **403 AccessDenied** |
| Bucket sem região (`s3.amazonaws.com/...`) | 301 (redireciona para o mesmo 403) |
| API CKAN `resource_show` | 404 (portal não expõe API CKAN) |
| API oficial (ElasticSearch `desc-esus-notifica`) | **requer autenticação** |

**Conclusão de acesso:** o catálogo lista os arquivos, mas os **objetos SGL não são
baixáveis anonimamente**. Na prática, A17 exige **intervenção humana** (autenticação na
API ou acesso institucional) — contrariando a classificação inicial de "aberto".

## 3. O limite estrutural (o mais importante)

Mesmo com acesso, o e-SUS SG **não pode ajudar as folds 2020/2021**:

- A fold 2020 treina até 2018; a de 2021, até 2019.
- O e-SUS Notifica **começa em março de 2020**.
- Logo, não há histórico pré-pandemia para o modelo aprender a relação SG → UTI.

É exatamente a mesma limitação estrutural do SRAG (F43): qualquer sinal nascido na
pandemia **não tem suporte de treino** nas folds que motivaram o exercício. Onde há
histórico (2022+), o desempenho já é adequado.

## 4. Alternativa testada (espelho aberto)

Brasil.IO (`data.brasil.io/dataset/covid19/caso_full.csv.gz`) está **acessível (200)**,
mas é **caso confirmado agregado**, não SG, e cobre apenas 2020–2023. Serve como proxy
de incidência, porém incorre no mesmo limite estrutural (sem histórico pré-2020).

## 5. Veredito

**A17 encerrado:** bloqueado no acesso real e estruturalmente incapaz de melhorar as
folds pandêmicas. Não promover.

## 6. O que isso ensina para a lista

O critério decisivo para uma feature é **ter histórico anterior às folds de avaliação**,
não apenas "ser um bom sinal". Isso reordena a lista:

| Ideia | Histórico pré-2020? | Veredito |
| :--- | :--- | :--- |
| SRAG (F43) | Não (escala em 2020) | Fechado |
| e-SUS SG (A17) | Não (mar/2020) | Fechado |
| Vacinação COVID (B20) | Não (2021) | Baixo valor |
| **SINAN leptospirose (A16)** | **Sim (endêmica há décadas)** | **Viável** |
| CNES habilitações (A18) | Parcial (2020–22) | Corrige G3 |
| GEFS → F03 (A19) | Sim (reanálise) | Viável |

**Próxima candidata natural: A16 (SINAN leptospirose)** — única base viral/
infecciosa com histórico longo, e que ataca a onda 2 pós-enchente.
