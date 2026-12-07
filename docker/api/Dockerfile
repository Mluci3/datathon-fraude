# Imagem da API (FastAPI + agente + guardrails). Contexto de build: raiz do repositório.
# Leva só as dependências de execução ([project].dependencies do pyproject.toml): sem torch,
# SHAP, Jupyter, DVC nem RAGAS, que ficam nos extras usados no desenvolvimento.
# Modelo e dados não entram na imagem: são gerados pelo pipeline (`make pipeline`) e montados
# como volumes somente leitura pelo docker-compose. Segredos vêm do ambiente, nunca da imagem.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# libgomp1: runtime OpenMP exigido pelo XGBoost (não vem na imagem slim).
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependências antes do código: a camada só é refeita quando o pyproject.toml muda.
# xgboost-cpu: mesmo módulo `xgboost`, sem o suporte a GPU (nvidia-nccl, ~430 MB) do pacote padrão no Linux.
COPY pyproject.toml .
RUN python -c "import tomllib; print('\n'.join(tomllib.load(open('pyproject.toml', 'rb'))['project']['dependencies']))" \
        | sed 's/^xgboost\([<>=!~ ]\)/xgboost-cpu\1/' > /tmp/requirements.txt \
    && grep -q '^xgboost-cpu' /tmp/requirements.txt \
    && pip install -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt

# Código pertence ao root; o processo roda como usuário sem privilégios e não pode alterá-lo.
COPY src/ ./src/
RUN useradd --create-home --uid 1000 app
USER app

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)"

CMD ["uvicorn", "src.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
