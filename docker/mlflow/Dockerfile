# Servidor MLflow do projeto. Mesma versão do cliente em pyproject.toml (mlflow>=3.18,<4).
# Imagem própria a partir do Docker Hub: não depende do ghcr.io.
FROM python:3.11-slim

ARG MLFLOW_VERSION=3.18.0
RUN pip install --no-cache-dir "mlflow==${MLFLOW_VERSION}" \
    && useradd --create-home --uid 1000 mlflow

USER mlflow
WORKDIR /mlflow
EXPOSE 5000

HEALTHCHECK --interval=10s --timeout=5s --retries=12 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:5000/health', timeout=4)"

ENTRYPOINT ["mlflow", "server"]
