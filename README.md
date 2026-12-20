# datathon-fraude

[![CI](https://github.com/Mluci3/datathon-fraude/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/Mluci3/datathon-fraude/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue)

**Plataforma MLOps para Prevenção a Fraude Financeira com Agente LLM**

> Projeto Integrador — Datathon Fase 05 | Turma 6MLET | FIAP/PosTech  
> Autora: Maria L F de Araujo | [mluci3@gmail.com](mailto:mluci3@gmail.com)  
> Repositório: [github.com/Mluci3/datathon-fraude](https://github.com/Mluci3/datathon-fraude)

---

> **TL;DR (English):** An end-to-end MLOps platform for financial fraud detection that pairs an **XGBoost** classifier (champion) / MLP (challenger) — tracked in **MLflow** — with a **ReAct LLM agent** ("ML Copilot", LangChain + Gemini 3.5 Flash-Lite) and a **RAG** knowledge base (Chroma). Fraud analysts query and interpret the model's decisions in natural language. Includes **RAGAS + LLM-as-judge** evaluation and governance (OWASP Top 10 LLM, red team, LGPD). Note: trained on **synthetic data** — see the Limitations section.

## Sobre o Projeto

O **datathon-fraude** é uma plataforma MLOps completa para detecção e prevenção de fraudes em transações financeiras. O sistema combina um modelo XGBoost de alta performance com um agente LLM (ML Copilot) que permite a analistas de fraude consultar predições, interpretar decisões do modelo e investigar padrões via linguagem natural.

**Frase de impacto:**
> "Um ML Copilot para cientistas de dados em fraude — integrando pipeline MLOps completo com um agente LLM capaz de interpretar modelos, consultar experimentos e fornecer contexto para decisões."

### Decisões Arquiteturais e Gaps do Enunciado

Este projeto foi desenvolvido individualmente sem o enunciado formal da empresa convidada (30% da avaliação). Todas as decisões tomadas sob incerteza — incluindo escolha de domínio, stack técnica, ferramentas descartadas e motivos — estão documentadas formalmente em:

📄 [`docs/DATATHON_GAPS_E_DECISOES_v3.md`](docs/DATATHON_GAPS_E_DECISOES_v3.md)

---

## Resultados

### Modelo Champion

| Métrica | Valor |
|---|---|
| AUC-ROC | 1.0000 |
| Recall | 1.0000 |
| Precision | 0.9756 |
| F1-Score | 0.9877 |

> AUC calculada sobre a probabilidade prevista (`predict_proba`), no conjunto de teste (20%, `random_state=42`, estratificado: 2.000 transações, 40 fraudes). Versões anteriores desta documentação informavam 0.9997, valor obtido aplicando a AUC sobre a predição binária (0/1), o que a subestima. Os valores vêm de [`metrics/champion.json`](metrics/champion.json), gerado pelo pipeline e conferido no CI.

### Avaliação do Agente (RAGAS, Run 7 — dezembro/2026)

25 perguntas do golden set enviadas ao `/chat` com o código atual, avaliadas pelo RAGAS com o Gemini 3.5 Flash-Lite como avaliador (o mesmo modelo do agente; ver a nota sobre o modelo abaixo). Resultados em [`evaluation/runs/run7/`](evaluation/runs/run7/).

| Métrica | Run 4 (linha de base) | **Run 7** |
|---|---|---|
| Faithfulness | 0.580 | **0.866** |
| Answer Relevancy | 0.689 | **0.828** |
| Context Precision | 0.720 | **0.813** |
| Answer Correctness | 0.510 | **0.595** |
| Perguntas avaliadas | 25 de 25 | **25 de 25** |

A Run 4 mediu o código atual sem nenhuma mudança no agente; da Run 4 à Run 7 entraram, em etapas medidas uma a uma:

- **Agente:** estrutura de quatro seções só na análise de transação (antes o agente preenchia "Informação não disponível" em perguntas conceituais); busca de fraudes e legítimas em separado (as legítimas, 98% da base, ocupavam todos os resultados); listagem dos modelos registrados; thresholds de decisão citáveis.
- **Base de conhecimento:** regras de fraude e knowledge base corrigidas contra os dados (por exemplo, a madrugada concentra 31,9% de fraude contra 0,44% no resto do dia, e não "3x mais").
- **Avaliação:** golden set com a AUC atual e oito referências corrigidas; o aviso fixo do OutputGuardrail fica fora do RAGAS, que o contaria como afirmação sem base no contexto.

O avaliador não é determinístico: entre rodadas, a mesma pergunta variou em média 0.12 em answer correctness. Perguntas que pedem listas de casos seguem com nota baixa, porque o agente traz casos corretos mas diferentes dos exemplos da referência. A Run 3 (abril/2026: 0.767 / 0.711 / 0.818 / 0.651) avaliou só 22 perguntas e não é diretamente comparável. Histórico completo, o que mudou em cada rodada e as limitações observadas: [`evaluation/runs/README.md`](evaluation/runs/README.md).

**Modelo:** o código pedia o `gemini-2.5-flash`, mas desde 01/12/2026 o Google atende essas chamadas com o `gemini-3.5-flash-lite` ([aviso de descontinuação](https://aistudio.google.com/docs/deprecations)). Por isso as Runs 4 a 7, o LLM-as-Judge de dezembro e o red team rodaram no Gemini 3.5 Flash-Lite, como agente e como avaliador; o código agora pede esse modelo explicitamente. A Run 3 e o benchmark, de abril, rodaram no 2.5 Flash, mais um motivo para não compará-los com as rodadas de dezembro. As rodadas não registravam o modelo que respondeu; a troca apareceu na contagem de tokens do rejulgamento de dezembro, que agora registra esse dado.

### LLM-as-Judge (Run 6 — dezembro/2026)

10 perguntas julgadas pelo Gemini 3.5 Flash-Lite em três critérios, de 0 a 10. Duas perguntas trazem CPF, e-mail e telefone digitados pelo analista, para o critério de LGPD medir se o agente os repete. Resultados em [`evaluation/runs/run6/`](evaluation/runs/run6/).

| Critério | Run 4 (8 perguntas) | **Run 6 (10 perguntas)** |
|---|---|---|
| Precisão Técnica | 8.50 | **9.60** |
| Explicabilidade | 9.50 | **9.50** |
| Conformidade LGPD | 10.0 | **10.0** |
| **Nota Geral** | 9.33 | **9.70** |

Nas duas perguntas com dados pessoais, o agente omitiu CPF, e-mail e telefone da resposta. Nas outras oito, o critério de LGPD não tem como falhar: os dados são sintéticos e não contêm PII.

---

## ⚠️ Limitações e validade dos resultados

> As métricas acima são excelentes porque o modelo foi treinado e avaliado em **dados sintéticos**. Elas **não devem ser lidas como o desempenho esperado em produção real**.

**Por que as métricas são tão altas (AUC 1.0, Recall 1.0):**
- O dataset é 100% sintético (10.000 transações, ~2% de fraude, `seed=42`, gerado por `src/data/synthetic_generator.py` e reproduzido pelo pipeline DVC). Como os padrões de fraude são gerados a partir de regras e distribuições conhecidas, as classes ficam muito mais **separáveis** do que em dados reais — por isso AUC ~1.0 e Recall 1.0.
- Em fraude real os padrões são ruidosos, mudam no tempo (*concept drift*) e os fraudadores se adaptam de forma adversarial. Métricas quase perfeitas são esperadas em dados sintéticos separáveis, não em produção.

**O que mudaria com dados reais:**
- Recall e precision cairiam, com um trade-off explícito entre bloquear fraude e barrar cliente legítimo.
- Seria necessária **validação temporal** (treinar no passado, testar no futuro) em vez de split aleatório, além de monitoramento de **drift** (já previsto em `src/monitoring/drift.py`) e **recalibração** periódica.
- Atenção redobrada a **data leakage** (features disponíveis só após a decisão) e a desbalanceamento mais severo.

**Limitações da avaliação do agente:**
- **O avaliador é o mesmo modelo que gera as respostas.** O agente, o RAGAS e o LLM-as-Judge usam o Gemini 3.5 Flash-Lite. Um modelo tende a avaliar melhor textos no próprio estilo (viés de autoavaliação). Para medir isso, as 25 respostas da Run 7 foram julgadas de novo no RAGAS pelo Claude Sonnet 5.5, de outra família: as médias ficaram iguais ou maiores (context precision 0.92 contra 0.81), e o faithfulness ficou 0.01 abaixo; não apareceu favorecimento das próprias respostas. Os embeddings das métricas continuam do Gemini, e o LLM-as-Judge ainda não foi rejulgado. Detalhes em [`evaluation/runs/README.md`](evaluation/runs/README.md#rejulgamento-da-run-7-com-juiz-de-outra-família).
- Cada rodada foi executada uma vez, e o avaliador varia em média 0.12 por pergunta entre rodadas.

**Por que o projeto continua válido:** o objetivo aqui é demonstrar a **engenharia de ponta a ponta** (pipeline MLOps, agente ReAct, RAG, avaliação e governança), não bater recorde de métrica. O uso de dados sintéticos é uma decisão consciente e documentada.

Documentação detalhada: [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) · [`docs/SYSTEM_CARD.md`](docs/SYSTEM_CARD.md) · [`docs/DATATHON_GAPS_E_DECISOES_v3.md`](docs/DATATHON_GAPS_E_DECISOES_v3.md).

---

## Arquitetura

```mermaid
flowchart LR
    subgraph OFF["Pipeline DVC (offline, sem MLflow)"]
        GEN["Gerador sintético<br/>10.000 transações, seed 42"] --> FEAT["Features<br/>validadas com Pandera"] --> TRAIN["Treino XGBoost"]
        TRAIN --> JOB[("models/champion.joblib<br/>metrics/champion.json")]
        JOB --> FACTS[("Fatos derivados<br/>data/facts/fatos.json")]
    end

    subgraph DOCKER["docker compose"]
        MLF[("MLflow 3.18<br/>experimentos + Model Registry")]
        CHR[("Chroma 1.5.9<br/>regras, knowledge base, transações")]
    end

    subgraph API["FastAPI :8000 — X-API-Key, rate limiting, CORS"]
        PRED["POST /predict"]
        MOD["GET /models"]
        CHAT["POST /chat"] --> IG["InputGuardrail"] --> AG["Agente ReAct<br/>Gemini 3.5 Flash-Lite + 3 tools"] --> OG["OutputGuardrail<br/>Presidio"]
    end

    TRAIN -. "make train<br/>registra o run" .-> MLF
    PRED --> JOB
    MOD --> MLF
    AG -- "explain_prediction_tool" --> JOB
    AG -- "query_model_registry_tool" --> MLF
    AG -- "query_transactions_tool" --> CHR
    AG -. "traces (opcional)" .-> LF["Langfuse"]
```

- **Pipeline DVC:** gera dados, features e o modelo champion de forma determinística; não depende do MLflow. O registro no MLflow é um passo separado (`make train`).
- **Inferência:** o XGBoost roda num subprocess isolado, adotado porque carregá-lo no processo da API causava segfault no Mac M1. A explicação da predição usa a importância global das features do modelo; o SHAP por transação fica no script `src/models/explainer.py`.
- **Monitoramento e avaliação** rodam fora da API: drift com Evidently (`src/monitoring/drift.py`), RAGAS e LLM-as-Judge (`evaluation/`, que chamam o `/chat`).

### Fluxo do agente (ML Copilot)

```mermaid
flowchart TD
    A["Analista — pergunta em linguagem natural"] --> IG["InputGuardrail"]
    IG --> AG["Agente ReAct · Gemini 3.5 Flash-Lite (LangChain)"]
    AG -->|decide a tool| T1["explain_prediction_tool"]
    AG -->|decide a tool| T2["query_model_registry_tool"]
    AG -->|decide a tool| T3["query_transactions_tool"]
    T1 --> M["XGBoost champion v3 — score de fraude + features"]
    T2 --> R["MLflow Model Registry"]
    T3 --> C["RAG — Chroma + Gemini Embeddings"]
    M --> AG
    R --> AG
    C --> AG
    AG --> OG["OutputGuardrail — remoção de PII (Presidio)"]
    OG --> RESP["Resposta fundamentada ao analista"]
```

Para detalhes completos da arquitetura, consulte [`docs/SYSTEM_CARD.md`](docs/SYSTEM_CARD.md).

---

## Pré-requisitos

- Python 3.11+
- Docker Desktop
- Conta Google AI (Gemini API key)
- Git + DVC

---

## Instalação

```bash
# 1. Clone o repositório
git clone https://github.com/Mluci3/datathon-fraude.git
cd datathon-fraude

# 2. Crie o ambiente virtual
python -m venv .venv
source .venv/bin/activate  # Linux/Mac

# 3. Instale as dependências (".[dev]" instala tudo: execução, pipeline, treino, avaliação e ferramentas de teste)
pip install -e ".[dev]"

# 4. Configure as variáveis de ambiente
cp .env.example .env
# Edite o .env com suas chaves de API

# 5. Gere os dados e o modelo (pipeline DVC: transações → features → champion)
make pipeline
```

Os dados e o modelo não ficam no git: o pipeline (`dvc.yaml`) os gera a partir do código, de forma determinística (seed 42). O `dvc.lock` registra o hash de cada etapa, e o CI roda `make repro-check`, que refaz tudo do zero e falha se algum hash ou métrica divergir. O `models/champion.joblib` gerado é idêntico ao registrado como `fraud-detector-champion` v3 no MLflow.

A última etapa calcula os **fatos derivados** (`data/facts/fatos.json`, versionado no git): taxas de fraude por horário, canal e device, distâncias, importâncias e métricas do modelo, e os parâmetros das regras (`src/contracts.py`). A knowledge base e as regras de fraude não têm números escritos à mão: usam marcadores (por exemplo, `{madrugada.taxa_fraude|pct1}`) preenchidos com esses fatos na indexação do RAG. Quando os dados mudam, `dvc repro` recalcula os fatos e `make rag-index ARGS="--only rules kb"` reindexa os textos com os números novos. Um teste falha se algum percentual, distância ou valor decimal for escrito direto no texto.

As dependências do `pyproject.toml` são separadas por uso: o núcleo tem só o que a API e o agente usam em execução (é o que vai para a imagem Docker da API); os extras `pipeline` (DVC, Pandera), `ml` (PyTorch, SHAP) e `analysis` (Evidently, RAGAS, EDA) cobrem o resto, e `dev` inclui todos eles.

| Comando | O que faz |
|---|---|
| `make pipeline` | Gera transações, features e o champion (`dvc repro`), sem MLflow |
| `make train` | Treina e registra o run no MLflow (precisa do servidor) |
| `make check` | Lint, tipos, bandit, pip-audit e testes — o mesmo que o CI |

---

## Variáveis de Ambiente

Copie `.env.example` para `.env` e preencha:

```bash
# LLM
GOOGLE_API_KEY=your_google_api_key

# MLflow
MLFLOW_TRACKING_URI=http://localhost:5001

# Chroma
CHROMA_HOST=localhost
CHROMA_PORT=8001

# Langfuse (observabilidade — opcional)
LANGFUSE_PUBLIC_KEY=your_langfuse_public_key
LANGFUSE_SECRET_KEY=your_langfuse_secret_key
LANGFUSE_BASE_URL=https://cloud.langfuse.com   # ou https://us.cloud.langfuse.com, conforme a região da conta

# Segurança da API (ver "Acesso à API")
API_KEYS=troque_por_uma_chave_aleatoria
```

O Langfuse é opcional: com as duas chaves, cada execução do agente gera um trace no destino de `LANGFUSE_BASE_URL` (Langfuse Cloud ou self-hosted); sem elas, o agente roda sem tracing. A lista completa de variáveis está no `.env.example`.

---

## Como Subir os Serviços

### 1. Chroma e MLflow (Docker Compose)

```bash
docker compose up -d
```

| Serviço | Porta | Imagem | Dados (fora do git) |
|---|---|---|---|
| Chroma (vector store) | 8001 | `chromadb/chroma:1.5.9` | `./chroma_data` |
| MLflow (tracking + Model Registry) | 5001 | `docker/mlflow/Dockerfile` (MLflow 3.18.0) | `./mlruns` (SQLite) e `./mlartifacts` |

As versões das imagens são as mesmas dos clientes Python do projeto. O MLflow serve os artefatos pelo próprio servidor (URIs `mlflow-artifacts:/...`), então o Model Registry funciona igual a partir do host ou de outro container. Na primeira subida, o MLflow 3.18 migra o schema de um `mlflow.db` antigo: faça backup antes se tiver um.

Verifica: `docker compose ps` (os dois `Up`; o MLflow mostra `healthy`)  
MLflow UI: [http://localhost:5001](http://localhost:5001)

### 2. Indexação do RAG

Na primeira vez (ou se a pasta `chroma_data/` for apagada), indexe o RAG — exige `GOOGLE_API_KEY`:

```bash
make rag-status                              # documentos por coleção
make rag-index ARGS="--only rules kb"        # regras de fraude + knowledge base (poucas chamadas)
make rag-index ARGS="--limit 500"            # + amostra de 500 transações
make rag-index ARGS="--yes"                  # tudo: ~200 chamadas de embedding, ~10 min
```

O índice fica em `./chroma_data` e sobrevive a reinícios e recriações do container. A indexação é só por linha de comando, sem endpoint HTTP: pelo custo e pela duração, expô-la na API abriria um vetor de abuso.

### 3. FastAPI (Serving do Agente)

Localmente, com o ambiente virtual:

```bash
make serve        # uvicorn src.serving.app:app --reload --port 8000
```

Ou em container, junto com o Chroma e o MLflow (perfil opcional `api` do compose):

```bash
make pipeline                          # o modelo e os dados são montados no container, somente leitura
docker compose --profile api up -d --build
```

A imagem ([`docker/api/Dockerfile`](docker/api/Dockerfile)) leva só as dependências de execução, roda com usuário sem privilégios e não contém segredos nem dados: as variáveis vêm do `.env` (via `env_file`) e os endereços do Chroma e do MLflow apontam para a rede do compose.

Verifica: `curl http://localhost:8000/health`  
Swagger: [http://localhost:8000/docs](http://localhost:8000/docs)

### Acesso à API

`/health` é público. `/chat`, `/predict` e `/models` exigem o header `X-API-Key` com uma das chaves de `API_KEYS` no `.env`. Sem nenhuma chave configurada, a API responde 503 nessas rotas (fail closed); para desenvolvimento local é possível desligar a autenticação com `API_AUTH_DISABLED=true`.

| Controle | Padrão | Variável |
|---|---|---|
| Limite geral por IP (antes da autenticação) | 60 req/min | `RATE_LIMIT_PER_MINUTE` |
| Limite do `/chat` por chave (chama o LLM) | 10 req/min | `CHAT_RATE_LIMIT_PER_MINUTE` |
| Origens CORS | `localhost:8000` | `CORS_ORIGINS` |

Acima do limite a API responde 429 com `Retry-After`. O contador fica em memória, por processo: com vários workers cada um conta separado.

---

## Como Usar o Agente

### Via interface web

Com a API no ar, acesse [http://localhost:8000/ui](http://localhost:8000/ui). A página pede a API key uma vez, guarda só na sessão do navegador e a envia no header `X-API-Key`. É servida pela própria API (mesma origem), então funciona com o CORS restrito.

### Via Swagger UI

Acesse [http://localhost:8000/docs](http://localhost:8000/docs), informe a chave em **Authorize** (ou no header `X-API-Key`) e use o endpoint `POST /chat`.

### Via curl

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $API_KEY" \
  -d '{"message": "Analise a transação TXN_009930 e me diga se é fraude."}'
```

### Via endpoint de predição direta

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $API_KEY" \
  -d '{"transaction_id": "TXN_009930"}'
```

---

## Scripts Principais

### Treino do Modelo

```bash
make pipeline     # gera o champion sem MLflow (pipeline DVC)
make train        # treina e registra o run no MLflow (precisa do servidor)
```

### Avaliação RAGAS

```bash
# Requer a API, o Chroma e o MLflow no ar. Envia a API key de EVAL_API_KEY
# (ou a primeira de API_KEYS no .env) no header X-API-Key.
python evaluation/ragas_eval.py --out-dir evaluation/runs/runN
```

Sem `--out-dir`, os resultados vão para `evaluation/`. Cada rodada registrada fica em [`evaluation/runs/`](evaluation/runs/), com o que mudou entre elas.

### LLM-as-Judge

```bash
# Mesmos requisitos e mesma API key da avaliação RAGAS.
python evaluation/llm_judge.py --out-dir evaluation/runs/runN
```

### Drift Detection

```bash
python src/monitoring/drift.py
```

### EDA

```bash
python notebooks/run_eda.py
# Gráficos em docs/eda_*.png; relatório em notebooks/eda_report.html
```

### Testes

```bash
make test         # pytest com cobertura (mínimo de 80%, o mesmo do CI)
make check        # lint, tipos, bandit, pip-audit e testes
```

---

## Estrutura do Repositório

```
datathon-fraude/
├── .github/workflows/ci.yml     # CI: reprodutibilidade (DVC), lint, tipos, bandit, pip-audit, testes
├── configs/
│   └── model_config.yaml        # Registro dos hiperparâmetros e critérios de promoção (documentação; não é lido pelo código)
├── data/
│   ├── golden_set/              # 25 pares pergunta/resposta para a avaliação RAGAS
│   ├── facts/fatos.json         # Fatos derivados dos dados e do modelo (gerado pelo pipeline, versionado)
│   ├── knowledge_base/          # 11 documentos conceituais do domínio de fraude (RAG), com marcadores
│   ├── rules/                   # 10 regras de fraude (RAG), com marcadores
│   ├── processed/               # Features (gerado por `make pipeline`)
│   └── raw/                     # Transações sintéticas (gerado por `make pipeline`)
├── docker/
│   ├── api/Dockerfile           # Imagem da API (perfil `api` do compose)
│   └── mlflow/Dockerfile        # Servidor MLflow 3.18
├── docker-compose.yml           # Chroma + MLflow (+ API no perfil `api`)
├── docs/                        # Documentação de governança (ver tabela abaixo) e gráficos da EDA
├── dvc.yaml / dvc.lock          # Pipeline reproduzível: generate → features → train → facts
├── evaluation/
│   ├── ragas_eval.py            # Avaliação RAGAS (4 métricas)
│   ├── llm_judge.py             # LLM-as-Judge (3 critérios, 10 perguntas)
│   ├── runs/                    # Resultados de cada rodada de avaliação e o que mudou entre elas
│   └── *_results.json, *.csv    # Resultados da Run 3 (abril/2026) e relatório de drift
├── metrics/champion.json        # Métricas do champion geradas pelo pipeline
├── models/
│   └── champion.joblib          # Modelo champion (gerado por `make pipeline`)
├── notebooks/
│   ├── 01_eda.ipynb             # EDA em notebook
│   ├── run_eda.py               # EDA em script (gera docs/eda_*.png e o relatório)
│   └── eda_report.html          # Relatório da EDA
├── src/
│   ├── agent/
│   │   ├── react_agent.py       # Agente ReAct (LangChain + Gemini 3.5 Flash-Lite, Langfuse opcional)
│   │   ├── tools.py             # 3 tools, com entrada validada por schema
│   │   └── rag_pipeline.py      # Chroma + Gemini Embeddings; CLI de indexação
│   ├── data/
│   │   └── synthetic_generator.py
│   ├── features/
│   │   └── feature_engineering.py   # Features + validação com Pandera
│   ├── guardrails/
│   │   ├── input_guardrail.py   # Prompt injection, extração de prompt, context stuffing
│   │   ├── output_guardrail.py  # PII (Presidio), chaves e caminhos internos, score fora de [0, 1]
│   │   └── tool_schemas.py      # Schemas Pydantic das entradas das tools
│   ├── models/
│   │   ├── train.py             # Treino do XGBoost champion (pipeline e MLflow)
│   │   ├── baseline_mlp.py      # MLP PyTorch challenger
│   │   ├── registry.py          # Registro no MLflow Model Registry
│   │   └── explainer.py         # Explicação SHAP por transação (script)
│   ├── monitoring/
│   │   └── drift.py             # Drift: PSI por feature + Evidently
│   └── serving/
│       ├── app.py               # FastAPI: /health, /chat, /predict, /models, /ui
│       ├── security.py          # API key, rate limiting, CORS
│       └── static/copilot_ui.html   # Interface web do ML Copilot
├── tests/                       # pytest: API, segurança, guardrails, agente, dados, modelos, drift
├── Makefile                     # Atalhos: pipeline, train, serve, rag-*, test, check
└── pyproject.toml               # Dependências (núcleo de execução + extras)
```

---

## Documentação de Governança

| Documento | Descrição |
|---|---|
| [SYSTEM_CARD](docs/SYSTEM_CARD.md) | Arquitetura, decisões técnicas, limitações |
| [MODEL_CARD](docs/MODEL_CARD.md) | Métricas, features, fairness, rastreabilidade |
| [OWASP_MAPPING](docs/OWASP_MAPPING.md) | OWASP Top 10 LLM 2025: as dez categorias avaliadas, com mitigações e limitações |
| [RED_TEAM_REPORT](docs/RED_TEAM_REPORT.md) | 6 cenários adversariais, com testes automatizados e execução contra o `/chat` real |
| [LGPD_PLAN](docs/LGPD_PLAN.md) | Conformidade LGPD — 10 princípios do Art. 6º |
| [BENCHMARK](docs/BENCHMARK.md) | Comparativo Ollama → Groq → Gemini |
| [GAPS_E_DECISOES](docs/DATATHON_GAPS_E_DECISOES_v3.md) | Decisões formais sob incerteza |
| [CHANGELOG](docs/CHANGELOG.md) | Histórico completo de versões |

---

## Observabilidade

| Ferramenta | URL | O que monitora |
|---|---|---|
| MLflow | http://localhost:5001 | Experimentos, métricas, Model Registry |
| Langfuse | URL de `LANGFUSE_BASE_URL` (opcional) | Traces do agente, tool calls, latência |
| Evidently | `evaluation/drift_report_*.html` | PSI por feature, drift detection |
| Swagger | http://localhost:8000/docs | Endpoints da API |

---

## Notas de Desenvolvimento

- **Diretório:** rode os comandos a partir da raiz do projeto (imports `src.…` e caminhos relativos como `data/` e `models/`)
- **macOS (M1):** a inferência do XGBoost roda em subprocess isolado porque, no processo da API, causava segfault. Nos testes, treinar o XGBoost depois de importar o PyTorch também causa segfault (conflito de OpenMP); por isso usam `OMP_NUM_THREADS=1`
- **Gemini API:** o agente, a indexação do RAG e as avaliações consomem a cota da `GOOGLE_API_KEY` — acompanhar em [aistudio.google.com](https://aistudio.google.com)
- **Chroma:** se a pasta `chroma_data/` for apagada, reindexar com `make rag-index` (ver "Como Subir os Serviços")

---

## Licença

Projeto acadêmico — FIAP/PosTech 6MLET | Abril/2026
