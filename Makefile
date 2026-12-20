.PHONY: install data pipeline repro-check train serve rag-status rag-index test lint security audit check

# Vulnerabilidades sem correção publicada em nenhuma versão (risco aceito).
# Justificativa de cada uma em docs/OWASP_MAPPING.md (LLM03, Supply Chain). Revisar a cada atualização.
#   chromadb  PYSEC-2026-311 / -3813 / -3814 / -3815: falhas no servidor Chroma (trust_remote_code,
#             RBAC multi-tenant). O servidor roda via docker só em localhost, sem autenticação
#             multi-tenant e sem trust_remote_code.
#   diskcache PYSEC-2026-2447: pickle no diretório de cache; exige acesso de escrita a ele.
#   orjson    PYSEC-2026-4403 / -4404 / -4405 / -4406 (dez/2026; a 3.13.0 é a última versão e é afetada):
#             dependência transitiva (cliente do chromadb). O texto do usuário não chega ao Chroma (só o
#             embedding, n_results e o filtro is_fraud); as respostas vêm do Chroma local, com dados
#             indexados pelo próprio projeto, e são lidas como str (a -4405 exige memoryview).
#             Remover assim que sair versão corrigida.
AUDIT_IGNORE = PYSEC-2026-311 PYSEC-2026-3813 PYSEC-2026-3814 PYSEC-2026-3815 PYSEC-2026-2447 \
               PYSEC-2026-4403 PYSEC-2026-4404 PYSEC-2026-4405 PYSEC-2026-4406

install:
	pip install -e ".[dev]"

data:
	python -m src.data.synthetic_generator

# Gera dados, features e o champion (models/champion.joblib) sem MLflow. Só refaz o que mudou.
pipeline:
	dvc repro

# Refaz o pipeline do zero e falha se algum hash ou métrica divergir do que está versionado.
repro-check:
	dvc repro --force
	git diff --exit-code -- dvc.lock metrics/ data/facts/

# Treina e registra o run no MLflow (precisa do servidor em MLFLOW_TRACKING_URI).
train:
	python -m src.models.train

serve:
	uvicorn src.serving.app:app --reload --port 8000

# RAG no Chroma (precisa de `docker compose up -d` e GOOGLE_API_KEY para indexar).
rag-status:
	python -m src.agent.rag_pipeline status

# Ex.: make rag-index ARGS="--only rules kb"  |  ARGS="--limit 500"  |  ARGS="--yes" (tudo)
rag-index:
	python -m src.agent.rag_pipeline index $(ARGS)

test:
	pytest tests/ --cov=src --cov-report=term-missing --cov-report=xml --cov-fail-under=80

lint:
	ruff check src/ tests/
	mypy src/

security:
	bandit -c pyproject.toml -r src/ -ll

audit:
	pip-audit --skip-editable $(addprefix --ignore-vuln ,$(AUDIT_IGNORE))

check: lint security audit test
