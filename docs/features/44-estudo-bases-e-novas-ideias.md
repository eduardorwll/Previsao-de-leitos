# F44 — Estudo das bases da lista e novas ideias derivadas

**Status:** concluído (estudo) · **Data:** 2026-11-30 · **Escopo:** V1 (RS) → V2
**Fronteira:** pesquisa; *not for patient care or live clinical use*

Método: para cada base, (i) o que contém, (ii) como **este** projeto poderia usá-la,
(iii) acesso/lag, (iv) valor esperado, (v) veredito. Depois, o repasse pela lista de
melhorias para identificar o que é **novo**.

## 1. Estudo por base

| Base | Conteúdo real | Uso possível no projeto | Acesso / lag | Valor | Veredito |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **SIVEP/SRAG** | Microdados SRAG (UTI, datas, classificação) | Feature viral (testado F43); **rótulo de onda** para o B3; decomposição respiratória | Aberto / 10 d | Baixo como feature; **médio como rótulo** | Feature rejeitada; rótulo é ideia nova |
| **SINAN leptospirose** | Notificações confirmadas por município/semana | **Indicador líder da onda 2** (notificação antecede internação) | Aberto (DATASUS) / 2–4 sem | Médio (onda 2) | **Testável agora** (A16) |
| **e-SUS Notifica (SG)** | Casos leves/moderados de SG/COVID | **Nowcast sindrômico**: SG antecede SRAG/UTI | Aberto + API / 1–2 sem | Médio | **Testável agora** (A17) |
| **Vacinação (SI-PNI)** | Doses por município/data | Modificador de regime; interação com SRAG | Aberto / 1 sem | Baixo–médio (2021+) | Testável; prioridade baixa |
| **CNES (LT/HB + habilitações)** | Leitos e habilitações por estabelecimento/mês | Reconstruir capacidade 2020–22; excluir hospitais danificados | Aberto / 1 mês | Médio (corrige G3) | **Testável agora** (A18) |
| **Mobilidade / OxCGRT** | Mobilidade e stringência | Confundidor apenas nas folds 2020–22 | Aberto / diário | Baixo | Baixa prioridade |
| **GISAID / Fiocruz** | Linhagem dominante | Rótulo de regime (gama/ômicron) | Humano / semanal | Baixo | Adiar |
| **S2iD / FIDE** | Decretos, danos, desabrigados | Excluir hospitais danificados; deslocamento | Humano / manual | Médio (V2) | Adiar |
| **Wastewater** | Carga viral em esgoto | Sinal viral precoce; validação do SRAG | Humano / sem CSV | Incerto | Adiar/descartar |
| **GEFS / ECMWF** | Previsão de chuva | **Modelo de enchente (F03)**, não demanda | GEFS aberto / 1–15 d | Médio (F03) | **Ideia nova** (A19) |
| Perfil estadual SRAG | Campos restritos | Não necessário para agregados | Humano | Nulo | Desnecessário |

## 2. Novas ideias encontradas no repasse

| ID | Ideia | Por que é nova | Base | Valor | Testável |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **A16** | SINAN **notificações** de leptospirose como líder da onda 2 | A lista só citava SINAN como fonte; o painel usa **internações** (SIH), que são tardias | SINAN | Médio | **Sim** |
| **A17** | **e-SUS SG** como nowcast sindrômico | Não estava na lista de melhorias; é o sinal mais precoce disponível | e-SUS | Médio | **Sim** |
| **A18** | CNES **habilitações** para reconstruir capacidade 2020–22 | Vai além de "usar `existente`": identifica leitos habilitados por portaria | CNES | Médio | **Sim** |
| **A19** | **GEFS** para o modelo de **enchente (F03)**, não para demanda | O A13 testou chuva para demanda e falhou; para F03 o uso é diferente e não testado | GEFS | Médio | **Sim** |
| **B19** | **Ondas de SRAG como rótulo de evento** do B3 | O SRAG falhou como feature, mas serve para definir "surto" com critério epidemiológico | SIVEP | Médio | **Sim** (dados já baixados) |
| **B20** | Interação **vacinação × SRAG** / regime switch | Vacinação não é feature isolada útil; como modificador de regime é outra pergunta | SI-PNI | Baixo–médio | Sim |
| **A20** | Mobilidade como **confundidor** só nas folds pandêmicas | Aplicação restrita, não global | Google/OxCGRT | Baixo | Sim |
| **A21** | S2iD/FIDE para **excluir hospitais danificados** da capacidade | Uso operacional, não preditivo | S2iD | Médio (V2) | Humano |
| **A22** | Dominância de **variante** como rótulo de regime | Não é feature; é segmentação de ondas | GISAID | Baixo | Humano |
| **A23** | Wastewater curto como **validação do timing do SRAG** | Uso de validação, não de modelagem | CEVS/UFRGS | Baixo | Humano |
| **D10** | **Índice sindrômico composto** (SRAG + e-SUS + wastewater) | Combina fontes num único leading indicator | Várias | Médio | Depende de A17 |
| **D11** | **Avaliação por evento** usando ondas de SRAG como verdade | Muda a régua: recall/lead de onda, não MASE | SIVEP | Médio | **Sim** |

## 3. O que priorizar (novo)

1. **A17 (e-SUS SG)** — maior potencial de lead (casos leves notificados antes da internação), aberto e com API.
2. **A16 (SINAN leptospirose)** — ataca a onda 2, que hoje só tem SINAL tardio (SIH).
3. **B19 + D11** — usar SRAG para definir ondas e avaliar o B3 por evento (não por MASE).
4. **A19 (GEFS → F03)** — pode melhorar a previsão de enchente, que é o driver do sistema todo.
5. **A18 (CNES habilitações)** — corrige a capacidade 2020–22 na fonte.
6. **B20/A20/A21/A22/A23** — baixa prioridade ou acesso humano.

## 4. O que isso muda na leitura

O SRAG como **feature** falhou (F43), mas a base **não está esgotada**: ela serve para
**definir ondas epidêmicas** e **avaliar o timing** (B19/D11). Essa é a mudança de
enquadramento mais útil do estudo.

O sinal mais precoce aberto que **ainda não foi testado** é o **e-SUS SG** (A17) —
mais precoce que o SRAG e com acesso via API. É a próxima candidata natural.
