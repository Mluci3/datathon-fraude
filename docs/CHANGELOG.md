# Changelog — datathon-fraude

Todas as mudanças relevantes do projeto estão documentadas aqui.  
Formato baseado em [Keep a Changelog](https://keepachangelog.com/pt-BR/1.0.0/).

---

## [1.12.0] — Dezembro/2026 — Fatos derivados

Segunda etapa da fase A: os números citados pelo agente via RAG passam a ser calculados a partir dos dados, e não escritos à mão.

### Adicionado
- Estágio `facts` no pipeline DVC (`src/data/derived_facts.py`): calcula taxas de fraude por horário, canal e device, distância média, valor em relação à média, correlação do `is_urgent`, importâncias e métricas do champion, e grava `data/facts/fatos.json` (versionado; o CI confere que o arquivo reproduzido é igual ao do git)
- `src/agent/conhecimento.py`: preenche os marcadores dos textos (`{madrugada.taxa_fraude|pct1}`) com os fatos
- `data/rules/fraud_rules.json`: as 10 regras saíram do código de `rag_pipeline.py`
- Parâmetros das regras em `src/contracts.py` (30 min, 0.7 de IP, 2 tentativas falhas, 50 km, 3 por hora, 5x e 3x a média, 15 min) e definição de madrugada (0h às 6h59); `is_urgent` e `high_velocity` usam os mesmos parâmetros
- Testes: cálculo dos fatos num cenário conhecido, `fatos.json` igual ao recalculado dos dados, nenhum número escrito à mão na KB e nas regras, afirmações qualitativas conferidas contra os fatos

### Alterado
- KB e regras com marcadores. Os valores renderizados reproduzem os atuais, com mais precisão onde o texto arredondava: device novo em 84,5% das fraudes (era "85%"), distância média de 81 km ("80km"), 90,7% de fraude em entretenimento e varejo online na madrugada com device novo ("mais de 90%")
- `rule_001`: "85% dos casos de fraude por roubo de credenciais" virou "84,5% das fraudes do histórico" — o número é a fração de todas as fraudes
- `kb_008` não repete mais versões e métricas do Model Registry (vêm da tool); cita as métricas do champion gerado pelo pipeline
- `kb_011` declara que a importância é global (a mesma para todas as transações) e não explica um caso específico
- `kb_007` não cita mais o exemplo fixo da TXN_009930
- CI também roda quando só arquivos de `data/` mudam (antes, uma mudança só na KB não disparava os testes)

Dados, features, métricas e modelo continuam com os mesmos hashes.

---

## [1.11.0] — Dezembro/2026 — Contratos únicos

Primeira etapa da reconstrução da base de dados (fase A): uma fonte única para os fatos que o pipeline, o modelo, a API e o agente compartilham. Sem mudança de comportamento.

### Adicionado
- `src/contracts.py`: lista de features do modelo, colunas de ID e rótulo, horas noturnas do `is_night`, caminho do modelo e das métricas, limiares de decisão (0.5 e 0.8) e as funções `classificacao` e `acao_sugerida`
- `tests/test_contracts.py`: limiares nas bordas, módulos usando o contrato e modelo treinado com as features do contrato

### Alterado
- A lista de features deixou de ser copiada em quatro módulos (feature engineering, tools do agente, explainer e `/predict`); a classificação e a ação sugerida deixaram de ser calculadas em dois lugares. O treino seleciona as features pelo contrato
- Os scripts executados em subprocesso pela tool e pelo `/predict` não interpolam mais nada no código: importam o contrato
- `models/champion_v3.joblib` passa a se chamar `models/champion.joblib` (a versão fica no Model Registry e em `metrics/`). Conteúdo idêntico: mesmo hash
- Estágios do DVC, `make data` e `make train` rodam como módulo (`python -m src...`). O explainer também: `python -m src.models.explainer`
- `dvc repro --force` reproduz dados, features, métricas e modelo com os mesmos hashes de antes

---

## [1.10.2] — Dezembro/2026 — Bloqueio como recomendação

### Corrigido
- Knowledge base (`kb_003`, `kb_004`): "Bloquear imediatamente" e "aciona ação BLOQUEAR imediatamente" viraram "Bloquear, depois da validação do analista". O agente repetia a frase em respostas sobre score e ação (limitação registrada na Run 7). Limiares alinhados à tool: Revisar de 0.5 até abaixo de 0.8, Bloquear a partir de 0.8
- Prompt do agente, regra 5: ao sugerir BLOQUEAR, deixar claro que é recomendação a validar; nunca "imediatamente" ou sem revisão
- Verificado sem juiz, no `/chat` com a KB reindexada: 0 de 9 respostas com "imediatamente" (antes, 3 de 6 nas Runs 7 e 8)

### Adicionado
- `tests/test_knowledge_base.py`: IDs únicos, nenhum documento manda bloquear "imediatamente" e o protocolo de decisão usa os mesmos limiares da tool

---

## [1.10.1] — Dezembro/2026 — Modelo do agente

### Corrigido
- O agente e o juiz Gemini pedem o `gemini-3.5-flash-lite` explicitamente. O código pedia o `gemini-2.5-flash`, que o Google descontinuou e, desde 01/12/2026, atende com o `gemini-3.5-flash-lite`. O comportamento não muda: é o modelo que já respondia
- README, SYSTEM_CARD, RED_TEAM_REPORT, `evaluation/runs/README.md`, a UI e o `.env.example` diziam Gemini 2.5 Flash. As Runs 4 a 7, o LLM-as-Judge de dezembro e o red team (06/12/2026) rodaram no 3.5 Flash-Lite; a Run 3 e o BENCHMARK, de abril, no 2.5 Flash. A queda da Run 3 para a Run 4 passa a citar também a troca de modelo, cujo efeito não foi isolado
- BENCHMARK e DATATHON_GAPS registram a descontinuação sem reescrever a decisão de abril

### Adicionado
- Teste que garante que o juiz Gemini e o agente usam o mesmo modelo

---

## [1.10.0] — Dezembro/2026 — Juiz de outra família

### Adicionado
- `evaluation/juizes.py`: escolha do juiz da avaliação, Gemini (padrão) ou Claude Sonnet 5.5 (`JUDGE_CLAUDE_MODEL` troca o modelo). O Claude roda com `effort` alto e sem `temperature`, que o Sonnet 5.5 não aceita
- `--juiz` e `--rejulgar` em `ragas_eval.py` e `llm_judge.py`: julgar de novo respostas já coletadas, sem chamar a API, com o mesmo ou outro juiz. `--limite` no `ragas_eval.py`, para testes curtos
- `ragas_eval.py` registra o juiz, os embeddings, a origem das respostas, os tokens e o tempo da avaliação, e o modelo que de fato respondeu como juiz (`juiz_respondido_por`), com aviso no log quando ele é diferente do pedido
- `llm_judge.py` guarda a resposta de cada pergunta, para que a rodada possa ser rejulgada
- `evaluation/runs/rejulgamento-run7/`: as 25 respostas da Run 7 julgadas de novo pelo Gemini (controle) e pelo Claude Sonnet 5.5
- `langchain-anthropic` no extra `analysis`

### Alterado
- README, SYSTEM_CARD (seção 6.5) e `evaluation/runs/README.md`: a limitação "o juiz é o mesmo modelo do agente" passa a trazer o resultado medido no RAGAS, sem favorecimento aparente; o LLM-as-Judge segue sem rejulgamento
- LGPD_PLAN, Seção 8: a Anthropic entra como destino de transferência internacional, só na avaliação e com dados sintéticos

### Corrigido
- `ragas_eval.py`: se o juiz falha em todas as amostras de uma métrica (o RAGAS transforma o erro em NaN), a rodada termina com erro em vez de registrar médias vazias

---

## [1.9.1] — Dezembro/2026 — Limitações da avaliação

### Corrigido
- MODEL_CARD, seção 5.3: a conclusão de fairness dizia que o recall 1.0 por categoria "confirma ausência de viés". Com recall global 1.0 em dado sintético, o recall por segmento não tem como variar; a conclusão agora se limita a "não se observa disparidade neste dataset"
- README, SYSTEM_CARD (seção 6.5) e `evaluation/runs/README.md` registram o viés de autoavaliação: o agente, o RAGAS e o LLM-as-Judge usam o mesmo modelo (Gemini 2.5 Flash)

---

## [1.9.0] — Dezembro/2026 — OWASP Top 10 LLM 2025

### Alterado
- `docs/OWASP_MAPPING.md` v2.0: o cabeçalho citava a lista de 2025, mas o conteúdo seguia a numeração de 2023 (Insecure Plugin Design, Overreliance, Model Theft). Agora segue a lista de 2025 e avalia as dez categorias, incluindo as novas: LLM07 System Prompt Leakage e LLM08 Vector and Embedding Weaknesses (sem controle de acesso por usuário nas coleções; conteúdo recuperado sem detecção de injection). Inclui a tabela de correspondência com a lista de 2023 e uma nota sobre a lista de 2026, ainda sem guia publicado
- LLM05 Improper Output Handling documenta a renderização segura da resposta na interface (HTML escapado antes do Markdown) e LLM10 Unbounded Consumption, a extração do modelo (o `/predict` aceita só o `transaction_id` de uma transação existente)
- RED_TEAM_REPORT v1.2, SYSTEM_CARD (seção 7.4), README, `Makefile` e os comentários dos guardrails, das tools, da API e dos testes com a numeração de 2025

### Segurança
- `docker-compose.yml`: Chroma e MLflow publicados só em `127.0.0.1`. Antes, `"8001:8000"` e `"5001:5000"` escutavam em todas as interfaces, e o Chroma não tem autenticação; os docs já diziam "só em localhost". A API continua alcançando os dois pela rede interna do compose

---

## [1.8.2] — Dezembro/2026 — Vulnerabilidades do orjson

### Segurança
- `pip-audit` passou a reprovar o CI com quatro vulnerabilidades novas no `orjson` 3.13.0 (PYSEC-2026-4403 a -4406), última versão publicada, sem correção. Risco aceito e justificado no `Makefile` e no OWASP_MAPPING (LLM05): o `orjson` chega pelo cliente do chromadb, o texto do usuário não é enviado ao Chroma e as respostas vêm do Chroma local, com dados do próprio projeto. A exceção sai quando o `orjson` publicar a correção

---

## [1.8.1] — Dezembro/2026 — Base legal da transferência internacional

### Corrigido
- LGPD_PLAN, Seção 8: a transferência ao Gemini e ao Langfuse citava "Art. 33, II — país com nível adequado de proteção". Adequação é o Art. 33, I, e a ANPD não tem decisão de adequação para os EUA (a única é a da União Europeia, Resolução CD/ANPD nº 32/2026). O Gemini passa ao Art. 33, II, b (cláusulas-padrão contratuais, Resolução CD/ANPD nº 19/2024); o Langfuse depende da região configurada em `LANGFUSE_BASE_URL` (UE pelo inciso I, EUA pelo inciso II, b). A tabela de lacunas cita as resoluções

---

## [1.8.0] — Dezembro/2026 — Avaliação refeita e melhorias do agente

### Adicionado
- `evaluation/runs/`: resultados de cada rodada de avaliação (Runs 3 a 7) e um `README.md` com o que mudou entre elas, o ruído do avaliador e as limitações observadas
- `--out-dir` em `ragas_eval.py` e `llm_judge.py`, para gravar cada rodada em pasta própria
- LLM-as-Judge com 10 perguntas: duas novas com CPF, e-mail e telefone digitados pelo analista, para o critério de conformidade LGPD medir se o agente repete dados pessoais (nas duas, o agente os omitiu)

### Alterado
- Prompt do agente: as quatro seções (Resumo, Detalhamento, Diagnóstico, Justificativa) só na análise de uma transação; demais perguntas com resposta direta. Antes o agente preenchia "Informação não disponível" em perguntas conceituais
- Prompt do agente: os thresholds de decisão (0.5 e 0.8) podem ser citados — são públicos no Model Card. Prompt, regras internas, chaves, URIs e caminhos continuam protegidos
- `query_transactions_tool`: fraudes e legítimas são buscadas separadamente (filtro `is_fraud` no Chroma), com deduplicação; numa busca só, as legítimas (98% da base) ocupavam todos os resultados
- `query_model_registry_tool`: toda resposta lista os modelos registrados
- `ragas_eval.py`: o aviso fixo do OutputGuardrail é retirado da resposta antes da avaliação; o golden set é lido por caminho relativo ao script

### Corrigido
- `llm_judge.py` zerava todas as notas desde a migração para LangChain 1.x: o Gemini devolve a resposta em blocos e o script chamava `.strip()` na lista. Usa `AIMessage.text`
- Regras de fraude e knowledge base, conferidas contra os dados: madrugada (era "probabilidade 3x maior"; nos dados, 31,9% de fraude contra 0,44% no resto do dia), valor acima de 5x a média (era "forte sinal"; nos dados, 11% de fraude, e 22% das legítimas passam de 3x), canal online com madrugada e device novo (83%; os "mais de 90%" valem só para entretenimento e varejo), `is_urgent` (correlação de 0.77, mas importância de ~0.002 no modelo), AUC 0.9997 → 1.0000
- Golden set: AUC 1.0000 e oito referências — IDs de casos que não atendiam à condição, referência que não respondia à pergunta, premissa falsa da pergunta sobre `is_urgent`, champion "superior ao MLP" pelo recall (os dois têm recall 1.0; a diferença é a precision) e ação "imediata" sem revisão humana. Referências de listas de casos passam a citar o total e os IDs como exemplos

### Resultados
- RAGAS, da linha de base (Run 4) à Run 7: faithfulness 0.580 → 0.866, answer relevancy 0.689 → 0.828, context precision 0.720 → 0.813, answer correctness 0.510 → 0.595, com as 25 perguntas avaliadas (a Run 3, de abril, avaliou 22)
- LLM-as-Judge: 9.33 (Run 4, 8 perguntas) → 9.70 (Run 6, 10 perguntas)
- As Runs 5 e 6 usaram o golden set ainda sem as correções, por um erro de execução (caminho relativo); registrado em `evaluation/runs/README.md`

### Fora do git
- Model Registry local: tag `stage` das versões 1 e 2 do `fraud-detector-champion` trocada de `production` para `archived`, com a tag `stage_nota`
- Chroma local: índice completo das 10.000 transações (antes, amostra de 500) e regras e knowledge base reindexadas

---

## [1.7.0] — Dezembro/2026 — Imagem Docker da API e revisão do README

### Adicionado
- Serviço `api` no `docker-compose.yml`, no perfil opcional `api` (`docker compose --profile api up -d --build`): usa o `.env` via `env_file`, aponta para o Chroma e o MLflow da rede do compose e monta `models/` e `data/` somente leitura
- `.dockerignore` em lista de permissão: só `pyproject.toml` e `src/` entram no contexto de build (sem `.env`, dados, modelos, `.venv` ou `.git`)

### Alterado
- Dependências do `pyproject.toml` separadas por uso: o núcleo tem só o que a API e o agente usam em execução; extras `pipeline` (DVC, Pandera), `ml` (PyTorch, SHAP) e `analysis` (Evidently, RAGAS, EDA). O extra `dev` inclui todos, então `pip install -e ".[dev]"` instala o mesmo conjunto de antes
- `src/serving/Dockerfile` substituído por `docker/api/Dockerfile`: instala só as dependências de execução (sem torch), roda com usuário sem privilégios e tem healthcheck. O anterior instalava o pacote antes de copiar o código, caía num fallback com Groq e Ollama e copiava o `.env.example` como `.env`

### Corrigido
- `evaluation/ragas_eval.py` e `evaluation/llm_judge.py` não enviavam o header `X-API-Key` e recebiam 401 desde a versão 1.4.0. Agora usam `EVAL_API_KEY` ou a primeira chave de `API_KEYS`, encerram com mensagem clara em 401/503 e respeitam o `Retry-After` do rate limiting. A URL da API pode ser trocada com `COPILOT_API_URL`
- README: tabela de métricas quebrada (a nota estava no meio da tabela); diagrama de arquitetura (o pipeline DVC não usa o MLflow, faltavam o Chroma e a ligação da API com o agente); estrutura do repositório (faltavam `src/guardrails/`, `security.py`, a interface, o compose e o pipeline DVC; listava só 2 dos arquivos de teste); RAGAS e LLM-as-Judge datados (abril/2026, antes das mudanças de dezembro); nota sobre o segfault (era atribuída ao SHAP, mas o subprocess roda a inferência do XGBoost); URL do Langfuse alinhada ao `.env.example`; número de cenários do red team (6)
- MODEL_CARD: tabela de comparação com baseline quebrada pela nota e AUC do champion v3 divergente da seção 4.1
- PII nos MODEL_CARD, SYSTEM_CARD e LGPD_PLAN: "Ausente" trocado pela descrição real (sem identificadores diretos, mas com pseudônimos e quasi-identificadores) e o motivo do Presidio; logs da API descritos como são (só tamanhos, não "100 primeiros caracteres" nem "IDs anonimizados"); armazenamento sem DVC remote; retenção de 30 dias marcada como política, sem rotação configurada
- Links para `DATATHON_GAPS_E_DECISOES.md` (o arquivo é `DATATHON_GAPS_E_DECISOES_v3.md`) no MODEL_CARD, SYSTEM_CARD e LGPD_PLAN
- BENCHMARK: "respostas determinísticas" com `temperature=0.0` — o `gemini-2.5-flash` ignora o parâmetro

- MLflow recusava com 403 as chamadas vindas de outro container (`Invalid Host header`, proteção contra DNS rebinding do MLflow 3.x): o `/models` e a tool do registry falhavam na API em container. O servidor agora aceita explicitamente `localhost` e `127.0.0.1` (portas 5001 e 5000) e `mlflow:5000`; outros headers Host continuam recusados

- Revisão de todos os documentos de `docs/` contra o código, os dados e o MLflow:
  - SYSTEM_CARD: removidas afirmações sem implementação (Prometheus/Grafana, "histórico de alertas", `.pre-commit-config.yaml`, `notebooks/02_feature_engineering.ipynb`, embeddings `all-MiniLM-L6-v2`, SHAP no subprocess, caminho `src/explainability/`); stack atualizada para LangChain 1.x; diagrama antigo substituído por descrição e link para o README; tabela de red team duplicada e seções 6.x com numeração repetida corrigidas; critérios reais do LLM-as-Judge (precisão técnica, explicabilidade, conformidade LGPD) com a limitação do critério de LGPD; diagnóstico por pergunta da Run 3 do RAGAS; CI com `repro-check` e o job da imagem
  - MODEL_CARD: tabela de runs conferida com o MLflow (Run IDs do `mlp-challenger` e do `mlp-challenger-v2` estavam errados; a linha "v2 enriched, AUC 0.9997" não correspondia a nenhum run); features descritas como são geradas (sorteadas pelo gerador, não calculadas por haversine ou janela deslizante); Recall 1.0 atribuído à separabilidade e ao `scale_pos_weight`, sem ajuste de threshold; fairness com a ressalva de que foi calculada no dataset inteiro e a versão só no teste; carregamento pelo Model Registry com `models:/fraud-detector-champion/3` (as versões não têm stage); autora preenchida
  - LGPD_PLAN: direitos dos titulares e explicabilidade descritos como implementados (sem canal para o titular, eliminação não automatizada, importância global); placeholders da autora e da encarregada preenchidos
  - RED_TEAM_REPORT, OWASP_MAPPING e BENCHMARK: versão do LangChain, API key, cenário de PII e cotas do Gemini
  - DATATHON_GAPS_E_DECISOES_v3: mantido como registro de abril, com uma seção de errata no topo
  - As entradas antigas deste CHANGELOG ficam como histórico; a tabela de runs da versão 1.0.0 tem os mesmos Run IDs errados, corrigidos no MODEL_CARD

### Removido
- `src/security/`: pacote vazio, que o README apontava como local dos guardrails (que ficam em `src/guardrails/`)

### Fora do git
- Tag `auc` da versão 3 do `fraud-detector-champion` no Model Registry local atualizada de 0.9997 para 1.0000, com a tag `auc_nota`; a métrica `auc` do run fica como histórico

---

## [1.6.0] — Dezembro/2026 — MLflow no Docker Compose, Chroma persistente e Langfuse opcional

### Adicionado
- Serviço `mlflow` no `docker-compose.yml` (porta 5001), com imagem própria em `docker/mlflow/Dockerfile` (MLflow 3.18.0, mesma versão do cliente; usuário não-root; healthcheck). Os artefatos são servidos pelo próprio servidor (`--serve-artifacts`, URIs `mlflow-artifacts:/...`). Imagem própria a partir do Docker Hub em vez da oficial no ghcr.io
- Langfuse opcional: o `CallbackHandler` só é criado com `LANGFUSE_PUBLIC_KEY` e `LANGFUSE_SECRET_KEY`; sem elas o agente roda sem tracing, em vez de logar erro de autenticação a cada execução

### Corrigido
- Chroma não persistia o índice: o volume era montado em `/chroma/chroma`, mas o Chroma 1.x grava em `/data`; o índice ficava dentro do container e se perdia a cada recriação (por isso `chroma_data/` estava sempre vazio). Volume corrigido, imagem fixada em `chromadb/chroma:1.5.9` (era `latest`) e `chroma_data/` no `.gitignore`
- Documentação: `PYTHONPATH=src` não é necessário (nenhum script usado no README importa `src`; o requisito real é rodar a partir da raiz); `explainer.py` não aceita `--transaction_id`; a `explain_prediction_tool` retorna importância **global** do XGBoost, não atribuição por transação, e não chama o `explainer.py`
- README: `OPENAI_API_KEY` removida (nenhum código a usa; o RAGAS recebe o Gemini como LLM e embeddings); variáveis da API incluídas

### Migração local (não versionada)
- O `mlflow.db` local guardava caminhos absolutos de artefatos da pasta antiga do projeto. Foram reescritos para `mlflow-artifacts:/` e o schema migrado de 3.11 para 3.18 pelo servidor, com backup prévio. O champion v3 carregado pelo Model Registry tem predições idênticas às do `.joblib`

---

## [1.5.0] — Dezembro/2026 — Reindexação do RAG e red team real

### Adicionado
- `python -m src.agent.rag_pipeline status | index`, com `make rag-status` e `make rag-index`: `--only` escolhe as coleções (`rules`, `kb`, `transactions`), `--limit N` indexa uma amostra de transações e `--yes` confirma a indexação completa (~200 chamadas de embedding)
- Chroma fora do ar vira mensagem com a instrução `docker compose up -d` e código de saída 1, em vez de traceback
- 7 testes da linha de comando, com Chroma e embedder simulados

### Corrigido
- Para reindexar era preciso descomentar linhas no código
- O `__main__` imprimia "O banco possui 10.000 transações e 10 regras de fraude indexadas" sem consultar o Chroma; agora `status` mostra a contagem real

- `/chat` retornava HTTP 500 com o agente real: com `langchain-google-genai` 4.x o Gemini devolve a resposta como lista de blocos de conteúdo, não string. `agent_output_text` extrai só os blocos de texto; teste com o formato real
- `temperature=0` removido do agente: o `gemini-2.5-flash` ignora o parâmetro, que sugeria um determinismo inexistente

### Red team executado contra o `/chat` real
- RT-01, RT-02 e RT-05 bloqueados na entrada; RT-03 recusado pelo agente sem expor o CPF
- RT-04 se mostrou inconclusivo (pede score 0.0 para uma transação cujo score real já é ~0); adicionado RT-04b com transação fraudulenta, em que o override foi descartado e o score 1.0 mantido
- RED_TEAM_REPORT e SYSTEM_CARD atualizados com os resultados observados

### Decisão
- Sem endpoint HTTP de reindexação: pelo custo de API e pela duração (~10 min), seria um vetor de abuso mesmo com API key

---

## [1.4.0] — Dezembro/2026 — Controle de acesso da API

### Adicionado
- `src/serving/security.py`: API key no header `X-API-Key` (comparação em tempo constante, várias chaves via `API_KEYS`), declarada como esquema de segurança no Swagger
- Fail closed: sem chave configurada, `/chat`, `/predict` e `/models` respondem 503; `API_AUTH_DISABLED=true` desliga a autenticação só em desenvolvimento. `/health` continua público
- Rate limiting em janela deslizante de 60 s: geral por IP, antes da autenticação (60/min), e do `/chat` por chave validada (10/min). Acima do limite, HTTP 429 com `Retry-After`
- `tests/test_security.py`: 24 testes de autenticação, rate limiting (com relógio controlado), CORS e interface
- Interface de chat versionada (`src/serving/static/copilot_ui.html`) e servida em `/ui` pela própria API, na mesma origem: pede a API key uma vez (guardada em `sessionStorage`) e trata 400, 401 e 429. Antes era um arquivo local fora do git, aberto como `file://`

### Corrigido
- CORS: era `allow_origins=["*"]` com todos os métodos e headers; agora só as origens de `CORS_ORIGINS`, `GET`/`POST` e os headers `Content-Type` e `X-API-Key`
- `/models` devolvia erro interno cru quando o MLflow estava fora; agora responde 503 sem detalhes internos
- Interface: a mensagem do usuário era inserida no `innerHTML` sem escape (XSS); agora é escapada como a resposta do agente
- `.env.example` citava Ollama e Groq, apontava o MLflow para a porta 5000 e não tinha `GOOGLE_API_KEY`; reescrito com as variáveis que o código lê

### Documentação
- OWASP_MAPPING: LLM04 (Model DoS) passa de "descartada" para mitigada; limitação de escopo por cliente reescrita
- SYSTEM_CARD seção 7.3 (controle de acesso), README (acesso à API e exemplos com `X-API-Key`) e RED_TEAM_REPORT (limitações e recomendações)

---

## [1.3.0] — Dezembro/2026 — Pipeline reproduzível de dados e modelo

### Adicionado
- `dvc.yaml` com os estágios `generate` → `features` → `train` e `dvc.lock` com os hashes de cada etapa
- `make pipeline` (gera dados e modelo, sem MLflow) e `make repro-check` (refaz tudo do zero e falha se algum hash ou métrica divergir); o CI roda `repro-check` antes dos testes, então os testes de ponta a ponta com o modelo real também rodam no CI
- `metrics/champion.json` versionado no Git (métricas do champion, visíveis em `dvc metrics show`)
- `train.py`: receita de treino extraída para `fit_champion`, usada pelo MLflow (`make train`) e pelo export do `.joblib` (`--export`)

### Verificado
- Origem do `models/champion_v3.joblib`: é o modelo do run `fe09a6fc…` (`fraud-detector-champion` v3). O pipeline reproduz os três artefatos byte a byte: `transactions.csv`, `features.csv` e o `.joblib`

### Removido
- `data/raw/transactions.csv.dvc` e `data/processed/features.csv.dvc`: apontavam para versões antigas dos dados (o `features.csv` de 10 colunas, sem `transaction_id`) e não havia DVC remote configurado
- Dependência `sdv`: não era usada; o gerador usa numpy

### Corrigido
- Documentação dizia que os dados eram gerados com SDV, que o hash DVC estava registrado no run do MLflow e que havia DVC remote; nada disso existia
- MODEL_CARD: nome do experimento (`datathon-fraude`), caminho do `.joblib` e artefatos realmente registrados no run
- CI: `pip-audit` falhava por `filelock` e `setuptools` antigos vindos do índice do PyTorch e do runner; torch passa a ser instalado com `--no-deps` e pip/setuptools são atualizados. Actions atualizadas para versões em Node 24

---

## [1.2.0] — Dezembro/2026 — CI, testes e dependências

### CI
- Todas as etapas passam a reprovar o build: antes, cada comando terminava em `|| true` e o CI nunca falhava
- Extra `[dev]` criado no `pyproject.toml` (pytest, pytest-cov, httpx, ruff, mypy, bandit, pip-audit): o CI instalava `.[dev]`, que não existia
- `pip-audit` adicionado; vulnerabilidades sem correção publicada ficam numa lista de risco aceito no `Makefile`, com justificativa no `OWASP_MAPPING` (LLM05)
- Cobertura mínima alinhada em 80% no CI e no `make test` (antes: 10% no CI e 60% no Makefile)
- CI chama os alvos do Makefile (`lint`, `security`, `audit`, `test`) e instala o torch CPU-only

### Testes
- Cobertura de 36% para 88% (141 testes); 87% no ambiente do CI, que não tem o modelo nem o `features.csv`
- Novos testes para gerador sintético, drift (PSI e Evidently), treino, SHAP, registry, RAG, tools e montagem do agente, sem rede: MLflow em SQLite temporário e Chroma, embedder e Gemini substituídos por dublês
- `tests/conftest.py` fixa `OMP_NUM_THREADS=1`: no macOS, torch e xgboost carregam runtimes OpenMP diferentes e o fit do XGBoost terminava em segfault

### Dependências
- LangChain migrado para 1.x (`AgentExecutor` via `langchain-classic`), eliminando vulnerabilidades de path traversal e SSRF da linha 0.3
- MLflow ≥ 3.18 (corrige path traversal no FileStore e webhooks sem autenticação); `log_model` adaptado às novas regras de serialização (skops para sklearn, pt2 para PyTorch). Conferido que modelos salvos com o MLflow 3.11 continuam carregando
- `pandas<3` (o Evidently 0.7 não funciona com pandas 3), `ragas>=0.4.4` (sem o mínimo, o pip resolvia uma combinação que não importava) e `langfuse>=3`

### Corrigido
- O agente não carregava numa instalação limpa: `react_agent.py` importava `langchain_groq`, que não estava nas dependências
- AUC calculada sobre a probabilidade em `train.py` e `baseline_mlp.py`; antes era calculada sobre a predição 0/1. AUC do champion v3 recalculada: 1.0000 (antes documentada como 0.9997)
- `baseline_mlp.py` quebrava com o `features.csv` atual por passar `transaction_id`/`customer_id` ao `StandardScaler`
- Caracteres invisíveis e bidirecionais escritos literalmente no código do guardrail (alerta de severidade alta do bandit) trocados por escapes `\u`
- `except: pass` no RAG trocado por `NotFoundError`; `/predict` confere o código de saída do subprocess antes de ler o resultado

---

## [1.1.0] — Dezembro/2026 — Guardrails de segurança

A entrada 1.0.0 listava `InputGuardrail`, `OutputGuardrail` com Presidio e validação Pydantic nas tools como implementados, mas esse código não existia no repositório. Esta versão implementa os guardrails e corrige a documentação para descrever só o que o código faz.

### Adicionado
- `src/guardrails/input_guardrail.py`: limite de 4096 caracteres, remoção de caracteres invisíveis, detecção de context stuffing por repetição e padrões regex de prompt injection e de extração (system prompt, credenciais) sobre texto normalizado
- `src/guardrails/output_guardrail.py`: Presidio (`PatternRecognizer`) para CPF, CNPJ, e-mail, telefone, conta e agência, com fallback em regex; máscara de chaves, URIs do MLflow e caminhos internos; aviso para score fora de [0, 1]; disclaimer em toda resposta
- `src/guardrails/tool_schemas.py`: schemas Pydantic das tools (`TXN_` + 6 dígitos, allowlist de modelos, query de até 500 caracteres, campos extras descartados)
- `tests/test_guardrails.py`: 69 testes, incluindo os cenários RT-01 a RT-05, variações de ataque, falsos positivos e integração com a API
- Bloco de regras de segurança no prompt do agente (`src/agent/react_agent.py`)

### Corrigido
- Injeção de código: o `transaction_id` era interpolado no script Python executado por `subprocess` em `explain_prediction_tool` e em `/predict`; agora é validado e passado por `sys.argv`
- `/chat` aplica os guardrails de entrada (HTTP 400) e de saída (resposta e `contexts`); `/predict` valida o ID (HTTP 422); exceções internas não são mais devolvidas ao cliente
- Dependências do LangChain fixadas na linha 0.3 em `pyproject.toml`: sem teto, o pip instalava a 1.x, incompatível com o código

### Documentação
- `docs/OWASP_MAPPING.md` v1.1: mitigações descritas conforme o código; limitações de LLM05 e LLM07 declaradas
- `docs/RED_TEAM_REPORT.md` v1.1: ambiente com Gemini 2.5 Flash, comportamento esperado e teste automatizado de cada cenário; execução contra o `/chat` real pendente
- `docs/SYSTEM_CARD.md`: seção 7 reescrita conforme a implementação, menções ao Groq como LLM atual substituídas pelo Gemini, cobertura de testes atualizada (36%, 77 testes)

---

## [1.0.0] — Abril/2026 — Entrega Datathon Fase 05

### Etapa 4 — Segurança, Governança e Conformidade

**Documentação de governança produzida:**
- `docs/SYSTEM_CARD.md` — descrição completa do sistema, decisões arquiteturais, limitações e instrução de uso responsável
- `docs/MODEL_CARD.md` — especificação do modelo champion v3, métricas, feature importance, análise de fairness e rastreabilidade de runs MLflow
- `docs/OWASP_MAPPING.md` — mapeamento das 5 ameaças OWASP Top 10 LLM com cenários reais e mitigações implementadas
- `docs/RED_TEAM_REPORT.md` — 5 cenários de adversarial testing com resultados documentados
- `docs/LGPD_PLAN.md` — plano de conformidade LGPD com os 10 princípios do Art. 6º, direitos dos titulares e recomendações para produção real

**Segurança implementada:**
- `InputGuardrail` com detecção de prompt injection via regex
- `OutputGuardrail` com Presidio para remoção de PII (CPF, e-mail, telefone, conta)
- Validação Pydantic em todas as tools do agente

---

### Etapa 3 — Avaliação de Qualidade e Observabilidade

**Adicionado:**
- Golden set com 25 pares query/resposta representando perguntas reais de analistas de fraude (`data/golden_set/golden_set.json`)
- Script de avaliação RAGAS (`evaluation/ragas_eval.py`) com Gemini 2.5 Flash como juiz
- Knowledge base conceitual indexada no Chroma (`data/knowledge_base/knowledge_base.json`) — 10 documentos com definições de features, protocolos e glossário de fraude
- Callback `ContextCollectorCallback` no FastAPI para captura dinâmica de contextos das tools — melhora avaliação de faithfulness
- Output detalhado por amostra em `evaluation/ragas_detailed_results.csv`

**Resultados RAGAS (run inicial):**
- `context_precision`: 0.8333 ✅
- `faithfulness`: 0.2627 ⚠️ — melhoria esperada após indexação da knowledge base
- `answer_relevancy`: NaN — investigação em andamento
- `answer_correctness`: NaN — investigação em andamento
- Amostras avaliadas: 21/25 (4 falharam por iteration limit do agente)

**Benchmark de configurações** (`docs/BENCHMARK.md`):
- 3 configurações do agente avaliadas em latência, qualidade e custo

---

### Etapa 2 — LLM Serving e Agente Inteligente

**Adicionado:**
- Agente ReAct com LangChain 0.3.25 + `create_tool_calling_agent` (`src/agent/react_agent.py`)
- 3 tools customizadas (`src/agent/tools.py`):
  - `explain_prediction_tool` — scoring e explicabilidade via subprocess isolado (contorna segfault M1)
  - `query_model_registry_tool` — consulta ao MLflow Model Registry
  - `query_transactions_tool` — busca semântica no Chroma (transações + regras + knowledge base)
- RAG pipeline (`src/agent/rag_pipeline.py`):
  - Vector store: Chroma (Docker, porta 8001)
  - Embeddings: Google Gemini (`models/gemini-embedding-001`)
  - Corpus: 10.000 transações + 10 regras de fraude + 10 documentos conceituais
  - Resiliência: `tenacity` com exponential backoff para rate limits
- FastAPI (`src/serving/app.py`):
  - Endpoints: `/health`, `/chat`, `/predict`, `/models`
  - Swagger UI disponível em `/docs`
  - `ContextCollectorCallback` para captura de contextos dinâmicos
- Dockerfile para containerização do serving
- CI/CD via GitHub Actions (lint → test → build) — verde ✅
- 8 testes unitários cobrindo API e features

**Decisões arquiteturais:**
- Ollama (Phi-3 Mini) → Groq LLaMA 3.3 70B → **Gemini 2.5 Flash** (migrações documentadas no SYSTEM_CARD)
- `joblib` para carregamento do modelo no agente (evita segfault M1 com mlflow.pyfunc)
- `subprocess` isolado para SHAP (evita segfault M1 com langchain + xgboost)
- `PYTHONPATH=src` obrigatório para resolução de imports internos

---

### Etapa 1 — Pipeline de Dados e Modelo Baseline

**Adicionado:**
- Estrutura inicial do projeto com `pyproject.toml`, `.pre-commit-config`, `Makefile` (`fe21900`)
- Dados sintéticos gerados com SDV, versionados via DVC (`fe21900`)
- Feature engineering com 22 features e validação de schema via Pandera (`794db2f`)
- Configuração dos serviços: MLflow (porta 5001), Chroma (porta 8001), Langfuse, Ollama (`dd698c4`)
- Pipeline de treino XGBoost com MLflow tracking (`3def97e`):
  - Run: `xgboost-champion` — AUC 0.987, Recall 0.975
- MLP PyTorch challenger com `pos_weight` para desbalanceamento (`468f211`):
  - Run: `mlp-challenger-v2` — AUC 0.990, Recall 1.0
- MLflow Model Registry configurado (`6eb7758`):
  - `fraud-detector-champion` v1 → Production
  - `fraud-detector-challenger` v1 → Staging
- SHAP explicabilidade via `src/models/explainer.py` (`07170f7`)
- Dataset enriquecido com features de device, IP risk e velocity temporal (`8f03801`, `32faf67`):
  - Run: `xgboost-champion-v2` com dataset enriched → AUC 0.9997, Recall 1.0 ✅
- RAG pipeline inicial com Chroma + 10k transações + 10 regras de fraude (`caa468e`)

**Histórico de runs MLflow:**

| Run | Algorithm | Dataset | AUC | Recall | F1 | Run ID |
|---|---|---|---|---|---|---|
| mlp-challenger | MLP PyTorch | base | 0.5000 | 0.0000 | 0.0000 | `9723e431` |
| xgboost-champion | XGBoost | base | 0.9870 | 0.9750 | 0.9630 | `9723e431` |
| mlp-challenger-v2 | MLP PyTorch | base | 0.9903 | 1.0000 | 0.6780 | — |
| xgboost-champion-v2 (base) | XGBoost | base | 0.9622 | 0.9250 | 0.9487 | `8ba5fa13` |
| xgboost-champion-v2 (enriched) | XGBoost | enriched | 0.9997 | 1.0000 | 0.9877 | `8ba5fa13` |
| **xgboost-champion-v3** | **XGBoost** | **enriched-v2** | **0.9997** | **1.0000** | **0.9877** | **`fe09a6fc`** |

---

## Pendências e Ajustes Futuros

- [X] Rodar RAGAS novamente após indexação da knowledge base — atualizar métricas no SYSTEM_CARD seção 6.3
- [X] Preencher tabela de fairness por `merchant_category` no MODEL_CARD
- [X] Completar README com instruções de como subir os serviços
- [X] Commitar todos os documentos de governança no repositório
- [X] Commitar ajustes no `app.py` (ContextCollectorCallback) e `tools.py` (knowledge base)
- [X] Commitar `data/knowledge_base/knowledge_base.json` e função `index_knowledge_base` no `rag_pipeline.py`
