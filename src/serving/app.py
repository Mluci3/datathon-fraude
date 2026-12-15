"""
FastAPI — endpoint do ML Copilot para prevenção a fraude.
Expõe o agente ReAct e predição direta via HTTP.

v2: endpoint /chat retorna 'contexts' com os outputs reais das tools
    capturados via ContextCollectorCallback — necessário para RAGAS faithfulness.
"""
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from langchain_core.callbacks import BaseCallbackHandler
from pydantic import BaseModel, ValidationError

from src.guardrails import InputGuardrail, OutputGuardrail
from src.guardrails.tool_schemas import TransactionIdInput
from src.serving.security import chat_rate_limit, cors_origins, rate_limit, require_api_key

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="ML Copilot — Prevenção a Fraude",
    description="Agente ReAct para análise de fraude financeira com MLflow, SHAP e RAG.",
    version="1.0.0",
)

# CORS restrito às origens de CORS_ORIGINS (padrão: localhost:8000); só os métodos e headers usados.
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins(),
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key"],
)

# /health é público; os demais exigem X-API-Key e respeitam o rate limiting.
PROTECTED = [Depends(rate_limit), Depends(require_api_key)]

_agent = None
input_guardrail = InputGuardrail()
output_guardrail = OutputGuardrail()


def get_agent():
    global _agent
    if _agent is None:
        import sys
        sys.path.insert(0, ".")
        from src.agent.react_agent import create_agent
        _agent = create_agent()
        logger.info("Agente inicializado.")
    return _agent


# ─────────────────────────────────────────────
# CALLBACK: captura outputs das tools para RAGAS
# ─────────────────────────────────────────────

class ContextCollectorCallback(BaseCallbackHandler):
    """
    Intercepta os outputs das tools durante a execução do agente
    e os coleta como 'contextos recuperados'.
    Necessário para avaliação correta de faithfulness no RAGAS.
    """

    def __init__(self):
        self.contexts: list[str] = []

    def on_tool_end(self, output: Any, **kwargs: Any) -> None:
        if isinstance(output, str) and output.strip():
            self.contexts.append(output.strip())


def agent_output_text(output: Any) -> str:
    """
    Normaliza a saída do agente para texto.

    Com langchain-google-genai 4.x, o Gemini devolve uma lista de blocos de conteúdo
    ([{"type": "text", "text": ...}, ...]) em vez de uma string; só os blocos de texto
    entram na resposta (blocos de raciocínio ou assinatura são descartados).
    """
    if isinstance(output, str):
        return output
    if isinstance(output, list):
        partes = []
        for bloco in output:
            if isinstance(bloco, str):
                partes.append(bloco)
            elif isinstance(bloco, dict) and bloco.get("type") == "text":
                partes.append(str(bloco.get("text", "")))
        return "".join(partes)
    return str(output) if output is not None else ""


# ─────────────────────────────────────────────
# SCHEMAS
# ─────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    response: str
    contexts: list[str]   # outputs reais das tools — usado pelo RAGAS
    timestamp: str


class PredictRequest(BaseModel):
    transaction_id: str


class PredictResponse(BaseModel):
    transaction_id: str
    fraud_score: float
    prediction: str
    action: str
    timestamp: str


class HealthResponse(BaseModel):
    status: str
    version: str
    timestamp: str


# ─────────────────────────────────────────────
# ENDPOINTS
# ─────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["Sistema"])
def health_check():
    """Verifica se a API está funcionando."""
    return HealthResponse(
        status="ok",
        version="1.0.0",
        timestamp=datetime.now().isoformat(),
    )


UI_PATH = Path(__file__).parent / "static" / "copilot_ui.html"


@app.get("/ui", include_in_schema=False)
def ui():
    """
    Interface de chat do ML Copilot. Servida pela própria API (mesma origem, sem CORS);
    a página é pública, mas pede a API key e a envia no header X-API-Key em cada chamada.
    """
    return FileResponse(UI_PATH, media_type="text/html")


@app.post("/chat", response_model=ChatResponse, tags=["Agente"], dependencies=[*PROTECTED, Depends(chat_rate_limit)])
def chat(request: ChatRequest):
    """
    Endpoint principal do agente ReAct.
    Aceita perguntas em linguagem natural sobre fraude,
    modelos e transações.

    Retorna 'contexts' com os outputs reais das tools invocadas
    durante a execução — usado pelo ragas_eval.py para avaliação
    correta de faithfulness.
    """
    # OWASP LLM01/LLM02/LLM07 — bloqueia injection, extração e context stuffing
    # antes de o agente ser acionado.
    guard = input_guardrail.check(request.message)
    if not guard.allowed:
        raise HTTPException(status_code=400, detail=guard.message)

    try:
        logger.info("Chat request recebida | chars=%d", len(guard.sanitized))
        agent = get_agent()

        # Callback coleta outputs das tools durante a execução
        collector = ContextCollectorCallback()

        result = agent.invoke(
            {"input": guard.sanitized},
            config={"callbacks": [collector]},
        )

        resposta = agent_output_text(result.get("output"))
        logger.info(
            "Contexts coletados: %d chunks | resposta: %d chars",
            len(collector.contexts),
            len(resposta),
        )

        # OWASP LLM02/LLM05/LLM09 — PII e internals removidos, score checado,
        # disclaimer anexado. Os contexts passam pela mesma redação de PII.
        checked = output_guardrail.check(resposta)

        return ChatResponse(
            response=checked.text,
            contexts=[output_guardrail.redact(c).text for c in collector.contexts],
            timestamp=datetime.now().isoformat(),
        )
    except Exception as e:  # noqa: BLE001 — detalhe só no log; cliente recebe mensagem genérica
        logger.error("Erro no chat: %s", e)
        raise HTTPException(status_code=500, detail="Erro interno ao processar a requisição.")


@app.post("/predict", response_model=PredictResponse, tags=["Modelo"], dependencies=PROTECTED)
def predict(request: PredictRequest):
    """
    Predição direta de fraude para uma transação.
    Não usa o agente — chama o modelo diretamente.
    """
    import json
    import subprocess
    import sys

    try:
        transaction_id = TransactionIdInput(transaction_id=request.transaction_id).transaction_id
    except ValidationError:
        raise HTTPException(status_code=422, detail="transaction_id inválido: use o formato TXN_ seguido de 6 dígitos.")

    FEATURE_COLS = [
        "amount", "distance_from_home", "velocity_1h", "velocity_24h",
        "avg_amount_30d", "account_balance", "is_new_device",
        "time_since_last_txn_min", "failed_txns_last_24h", "ip_risk_score",
        "amount_ratio", "is_night", "high_velocity", "is_online",
        "is_credit", "is_urgent", "merchant_category_encoded",
    ]

    script = f"""
import joblib, pandas as pd, json, sys
model = joblib.load('models/champion_v3.joblib')
FEATURE_COLS = {FEATURE_COLS}
df = pd.read_csv('data/processed/features.csv')
row = df[df['transaction_id'] == sys.argv[1]]
if row.empty:
    print(json.dumps({{"error": "not_found"}}))
    sys.exit(0)
X = row.iloc[0][FEATURE_COLS]
score = float(model.predict_proba([X])[0][1])
print(json.dumps({{"score": round(score, 4)}}))
"""

    try:
        result = subprocess.run(
            [sys.executable, "-c", script, transaction_id],
            capture_output=True, text=True, timeout=60, check=False,
        )
        if result.returncode != 0:
            logger.error("predict subprocess falhou: %s", result.stderr[:500])
            raise HTTPException(status_code=500, detail="Erro interno ao calcular a predição.")
        data = json.loads(result.stdout.strip())

        if "error" in data:
            raise HTTPException(
                status_code=404,
                detail=f"Transação {transaction_id} não encontrada."
            )

        score = data["score"]
        prediction = "FRAUDE" if score >= 0.5 else "LEGITIMA"
        action = (
            "BLOQUEAR" if score >= 0.8
            else "REVISAR" if score >= 0.5
            else "APROVAR"
        )

        return PredictResponse(
            transaction_id=transaction_id,
            fraud_score=score,
            prediction=prediction,
            action=action,
            timestamp=datetime.now().isoformat(),
        )

    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001 — detalhe só no log; cliente recebe mensagem genérica
        logger.error("Erro no predict: %s", e)
        raise HTTPException(status_code=500, detail="Erro interno ao calcular a predição.")


@app.get("/models", tags=["Modelo"], dependencies=PROTECTED)
def list_models():
    """Lista modelos registrados no MLflow Model Registry."""
    import mlflow

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5001"))
    client = mlflow.tracking.MlflowClient()

    try:
        all_versions = [
            (name, v)
            for name in ["fraud-detector-champion", "fraud-detector-challenger"]
            for v in client.search_model_versions(f"name='{name}'")
        ]
    except Exception as e:  # noqa: BLE001 — detalhe só no log; cliente recebe mensagem genérica
        logger.error("Erro ao consultar o Model Registry: %s", e)
        raise HTTPException(status_code=503, detail="Model Registry indisponível.")

    models = [
        {
            "name": name,
            "version": v.version,
            "stage": v.tags.get("stage", "N/A"),
            "algorithm": v.tags.get("algorithm", "N/A"),
            "auc": v.tags.get("auc", "N/A"),
            "recall": v.tags.get("recall", "N/A"),
            "f1": v.tags.get("f1", "N/A"),
        }
        for name, v in all_versions
    ]
    return {"models": models}