"""
Tools do agente ReAct para o ML Copilot de fraude.
3 tools: explain_prediction, query_model_registry, query_transactions.
"""
import json
import logging
import os

import mlflow
from dotenv import load_dotenv
from langchain_core.tools import Tool
from pydantic import ValidationError

from src.agent.rag_pipeline import (
    get_chroma_client,
    get_embedder,
    search_fraud_rules,
    search_similar_transactions,
)
from src.guardrails.tool_schemas import (
    ModelNameInput,
    QueryInput,
    TransactionIdInput,
    parse_tool_input,
    validation_message,
)

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5001")

FEATURE_COLS = [
    "amount", "distance_from_home", "velocity_1h", "velocity_24h",
    "avg_amount_30d", "account_balance", "is_new_device",
    "time_since_last_txn_min", "failed_txns_last_24h", "ip_risk_score",
    "amount_ratio", "is_night", "high_velocity", "is_online",
    "is_credit", "is_urgent", "merchant_category_encoded",
]

_chroma_client = None
_embedder = None


# Validação de parâmetros (OWASP LLM05 e LLM06): todo input do LLM passa por um
# schema Pydantic antes de qualquer lookup — ver src/guardrails/tool_schemas.py.

def _get_rag():
    global _chroma_client, _embedder
    if _chroma_client is None:
        _chroma_client = get_chroma_client()
        _embedder = get_embedder()
    return _chroma_client, _embedder


# ─────────────────────────────────────────────
# TOOL 1 — explain_prediction_tool
# ─────────────────────────────────────────────

def _explain_prediction_fn(input_str: str) -> str:
    """Explica predição rodando em subprocess separado — evita segfault no M1."""
    import subprocess
    import sys
    try:
        params = TransactionIdInput(transaction_id=parse_tool_input(input_str, "transaction_id"))
    except ValidationError as e:
        return validation_message(e)
    transaction_id = params.transaction_id

    try:
        # O ID nunca é interpolado no código: vai como argumento (sys.argv[1]).
        script = f"""
import joblib, pandas as pd, json, sys
sys.path.insert(0, '.')
transaction_id = sys.argv[1]

model = joblib.load('models/champion_v3.joblib')
FEATURE_COLS = {FEATURE_COLS}

df_raw = pd.read_csv('data/raw/transactions.csv')
df_feat = pd.read_csv('data/processed/features.csv')

raw_row = df_raw[df_raw['transaction_id'] == transaction_id]
feat_row = df_feat[df_feat['transaction_id'] == transaction_id]

if raw_row.empty:
    print(json.dumps({{"error": "not found"}}))
    sys.exit(0)

raw = raw_row.iloc[0].to_dict()
feat = feat_row.iloc[0].to_dict()

X = pd.DataFrame([feat])[FEATURE_COLS]
fraud_score = float(model.predict_proba(X)[0][1])
importances = model.feature_importances_
feat_imp = sorted(zip(FEATURE_COLS, importances.tolist()), key=lambda x: x[1], reverse=True)[:4]

result = {{
    "transaction_id": transaction_id,
    "customer_id": raw.get("customer_id", "N/A"),
    "fraud_score": round(fraud_score, 4),
    "prediction": "FRAUDE" if fraud_score >= 0.5 else "LEGITIMA",
    "action": "BLOQUEAR" if fraud_score >= 0.8 else ("REVISAR" if fraud_score >= 0.5 else "APROVAR"),
    "top_features": [dict(feature=n, importance=round(v,4), value=feat.get(n,"N/A")) for n,v in feat_imp],
    "amount": raw.get("amount", 0),
    "channel": raw.get("channel", "N/A"),
    "city": raw.get("city", "N/A"),
    "timestamp": raw.get("timestamp", "N/A"),
    "is_new_device": raw.get("is_new_device", 0),
    "ip_risk_score": raw.get("ip_risk_score", 0),
    "failed_txns_last_24h": raw.get("failed_txns_last_24h", 0),
    "distance_from_home": raw.get("distance_from_home", 0),
}}
print(json.dumps(result))
"""
        result = subprocess.run(
            [sys.executable, "-c", script, transaction_id],
            capture_output=True, text=True, timeout=60, check=False,
        )

        if result.returncode != 0:
            logger.error("explain_prediction subprocess falhou: %s", result.stderr[:500])
            return "Erro interno ao analisar a transação."

        data = json.loads(result.stdout.strip())

        if "error" in data:
            return f"Transação {transaction_id} não encontrada."

        output = (
            f"ANÁLISE DA TRANSAÇÃO {data['transaction_id']}\n"
            f"Cliente: {data['customer_id']}\n"
            f"Score de fraude: {data['fraud_score']}\n"
            f"Predição: {data['prediction']}\n"
            f"Ação sugerida: {data['action']}\n"
            f"\nPrincipais fatores:\n"
        )
        for f in data["top_features"]:
            output += f"  - {f['feature']}: importância {f['importance']} | valor: {f['value']}\n"

        output += (
            f"\nDetalhes:\n"
            f"  Valor: R${data['amount']:.2f}\n"
            f"  Canal: {data['channel']}\n"
            f"  Cidade: {data['city']}\n"
            f"  Horário: {data['timestamp']}\n"
            f"  Device novo: {'Sim' if data['is_new_device'] == 1 else 'Não'}\n"
            f"  IP risk score: {data['ip_risk_score']:.2f}\n"
            f"  Tentativas falhas 24h: {data['failed_txns_last_24h']}\n"
            f"  Dist. de casa: {data['distance_from_home']:.1f}km\n"
        )
        return output

    except Exception as e:  # noqa: BLE001 — tool nunca derruba o agente; erro vai para o log
        logger.error("Erro em explain_prediction_fn: %s", e)
        return "Erro interno ao analisar a transação."


# ─────────────────────────────────────────────
# TOOL 2 — query_model_registry_tool
# ─────────────────────────────────────────────

def _query_model_registry_fn(input_str: str) -> str:
    """Consulta o MLflow Model Registry."""
    try:
        params = ModelNameInput(model_name=parse_tool_input(input_str, "model_name"))
    except ValidationError as e:
        return validation_message(e)
    model_name = params.model_name

    try:
        mlflow.set_tracking_uri(MLFLOW_URI)
        client = mlflow.tracking.MlflowClient()
        registered = sorted(m.name for m in client.search_registered_models())
        versions = client.search_model_versions(f"name='{model_name}'")

        # A lista de modelos registrados vai em toda resposta: responde "quais/quantos modelos existem"
        # sem precisar de outro parâmetro na tool.
        output = f"MODELOS REGISTRADOS ({len(registered)}): {', '.join(registered) or 'nenhum'}\n\n"

        if not versions:
            return output + f"Modelo '{model_name}' não encontrado no registry."

        output += f"MODELO: {model_name}\n\n"
        for v in versions:
            tags = v.tags
            output += (
                f"Versão {v.version}:\n"
                f"  Stage: {tags.get('stage', 'N/A')}\n"
                f"  Algoritmo: {tags.get('algorithm', 'N/A')}\n"
                f"  Dataset: {tags.get('dataset', 'N/A')}\n"
                f"  AUC: {tags.get('auc', 'N/A')}\n"
                f"  Recall: {tags.get('recall', 'N/A')}\n"
                f"  F1: {tags.get('f1', 'N/A')}\n"
                f"  Decisão: {tags.get('decision', 'N/A')}\n\n"
            )
        return output

    except Exception as e:  # noqa: BLE001 — tool nunca derruba o agente; erro vai para o log
        logger.error("Erro em query_model_registry_fn: %s", e)
        return "Erro interno ao consultar o Model Registry."


# ─────────────────────────────────────────────
# TOOL 3 — query_transactions_tool
# ─────────────────────────────────────────────

def _query_transactions_fn(input_str: str) -> str:
    """Busca transações similares e knowledge base via RAG."""
    try:
        params = QueryInput(query=parse_tool_input(input_str, "query"))
    except ValidationError as e:
        return validation_message(e)
    query = params.query

    try:
        client, embedder = _get_rag()

        # Fraudes e legítimas são buscadas separadamente: numa busca só, as legítimas (98% da base)
        # ocupam quase todos os resultados e os casos de fraude não aparecem.
        similar = (
            search_similar_transactions(query, client, embedder, n_results=5, is_fraud=1)
            + search_similar_transactions(query, client, embedder, n_results=3, is_fraud=0)
        )
        rules = search_fraud_rules(query, client, embedder, n_results=2)

        # Busca na knowledge base conceitual
        try:
            kb_collection = client.get_collection("knowledge_base")
            query_embedding = embedder.embed_query(query)
            kb_results = kb_collection.query(
                query_embeddings=[query_embedding],
                n_results=3,
                include=["documents", "distances"],
            )
            kb_docs = [
                {"text": kb_results["documents"][0][i], "relevance": round(1 - kb_results["distances"][0][i], 3)}
                for i in range(len(kb_results["ids"][0]))
            ] if kb_results["ids"][0] else []
        except Exception as e:  # noqa: BLE001 — knowledge base é opcional; segue só com casos similares
            logger.warning("Knowledge base indisponível: %s", e)
            kb_docs = []

        output = f"CASOS SIMILARES para: '{query}'\n\n"

        unicas: dict[str, dict] = {}
        for s in similar:
            unicas.setdefault(s["transaction_id"], s)
        similar = list(unicas.values())

        frauds = [s for s in similar if s["status"] == "FRAUDE"]
        legit = [s for s in similar if s["status"] == "LEGITIMA"]

        if frauds:
            output += f"Fraudes confirmadas ({len(frauds)}):\n"
            for s in frauds:
                output += (
                    f"  {s['transaction_id']} | {s['customer_id']} | "
                    f"R${s['amount']:.2f} | "
                    f"similaridade: {s['similarity']}\n"
                )

        if legit:
            output += f"\nTransações legítimas similares ({len(legit)}):\n"
            for s in legit:
                output += (
                    f"  {s['transaction_id']} | {s['customer_id']} | "
                    f"R${s['amount']:.2f} | "
                    f"similaridade: {s['similarity']}\n"
                )

        if rules:
            output += "\nRegras de fraude relevantes:\n"
            for r in rules:
                output += f"  [{r['relevance']:.2f}] {r['rule'][:120]}...\n"

        if kb_docs:
            output += "\nConhecimento conceitual relevante:\n"
            for k in kb_docs:
                if k['relevance'] > 0.3:
                    output += f"  [{k['relevance']:.2f}] {k['text']}\n"

        return output

    except Exception as e:  # noqa: BLE001 — tool nunca derruba o agente; erro vai para o log
        logger.error("Erro em query_transactions_fn: %s", e)
        return "Erro interno ao buscar transações."


# ─────────────────────────────────────────────
# INSTÂNCIAS DAS TOOLS
# ─────────────────────────────────────────────

explain_prediction_tool = Tool(
    name="explain_prediction_tool",
    func=_explain_prediction_fn,
    description=(
        "Explica a predição de fraude para uma transação específica. "
        "Use quando perguntarem sobre uma transação específica, score de fraude, "
        "por que foi bloqueada ou aprovada. "
        "Input: transaction_id (ex: TXN_009930)"
    ),
)

query_model_registry_tool = Tool(
    name="query_model_registry_tool",
    func=_query_model_registry_fn,
    description=(
        "Consulta o MLflow Model Registry para informações sobre modelos em produção. "
        "Use quando perguntarem sobre métricas do modelo, qual versão está em produção, "
        "AUC, recall, histórico de versões ou quais/quantos modelos estão registrados "
        "(a resposta sempre lista todos os modelos registrados). "
        "Input: apenas o nome exato do modelo, sem texto adicional. "
        "Exemplos de input válido: fraud-detector-champion | fraud-detector-challenger"
    ),
)

query_transactions_tool = Tool(
    name="query_transactions_tool",
    func=_query_transactions_fn,
    description=(
        "Busca conhecimento geral no banco vetorial (RAG). "
        "Use para responder perguntas sobre o modelo como um todo, quais as features mais importantes, "
        "regras de negócio, precedentes históricos ou conceitos (ex: 'o que é card testing', 'padrões da madrugada'). "
        "Input: a própria pergunta ou conceito que o analista quer saber."
    ),
)

TOOLS = [
    explain_prediction_tool,
    query_model_registry_tool,
    query_transactions_tool,
]