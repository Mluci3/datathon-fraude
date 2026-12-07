"""
RAG Pipeline — indexa corpus no Chroma usando Google Gemini Embeddings.
Implementa estratégias de resiliência (Rate Limit e Exponential Backoff).

Linha de comando (também via `make rag-status` / `make rag-index`):
    python -m src.agent.rag_pipeline status
    python -m src.agent.rag_pipeline index [--only rules kb transactions] [--limit N] [--yes]

A reindexação é só por linha de comando, sem endpoint HTTP: indexar as 10.000 transações
faz ~200 chamadas à API de embeddings e leva ~10 min; expor isso por HTTP seria um vetor
de custo e de negação de serviço.
"""
import argparse
import logging
import os
import sys
import time

import chromadb
import pandas as pd
from chromadb.api import ClientAPI
from chromadb.errors import NotFoundError
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from pydantic import SecretStr
from tenacity import retry, stop_after_attempt, wait_exponential

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

CHROMA_HOST = os.getenv("CHROMA_HOST", "localhost")
CHROMA_PORT = int(os.getenv("CHROMA_PORT", "8001"))
EMBEDDING_MODEL = "models/gemini-embedding-001"

def get_chroma_client() -> ClientAPI:
    """Retorna cliente Chroma conectado."""
    client = chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)
    logger.info("Chroma conectado em %s:%s", CHROMA_HOST, CHROMA_PORT)
    return client

def get_embedder() -> GoogleGenerativeAIEmbeddings:
    """Carrega modelo de embedding do Google."""
    logger.info("Carregando modelo de embedding: %s", EMBEDDING_MODEL)
    api_key = os.getenv("GOOGLE_API_KEY")
    return GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=SecretStr(api_key) if api_key else None,
    )

@retry(stop=stop_after_attempt(5), wait=wait_exponential(multiplier=1, min=4, max=10))
def embed_with_retry(embedder, texts):
    """Gera embeddings com resiliência contra instabilidades da API e Rate Limits."""
    return embedder.embed_documents(texts)

def transaction_to_text(row: dict) -> str:
    """Converte transação em texto descritivo para indexação."""
    status = "FRAUDE CONFIRMADA" if row.get("is_fraud") == 1 else "TRANSAÇÃO LEGÍTIMA"
    device = "device NOVO" if row.get("is_new_device") == 1 else "device conhecido"
    channel = row.get("channel", "N/A")
    night = "madrugada" if row.get("is_night") == 1 else "horário comercial"

    return (
        f"{status}. Transação {row.get('transaction_id')} do cliente {row.get('customer_id')}. "
        f"Valor: R${row.get('amount', 0):.2f}. Distância: {row.get('distance_from_home', 0):.1f}km. "
        f"Canal: {channel}. Horário: {night}. Device: {device}. "
        f"IP risk: {row.get('ip_risk_score', 0):.2f}. Falhas 24h: {row.get('failed_txns_last_24h', 0)}. "
        f"Tempo: {row.get('time_since_last_txn_min', 0)} min."
    )

def index_transactions(
    client: ClientAPI,
    embedder: GoogleGenerativeAIEmbeddings,
    path: str = "data/raw/transactions.csv",
    batch_size: int = 50,
    reset_collection: bool = False,
    limit: int | None = None,
) -> None:
    """Indexa transações históricas de forma resiliente. `limit` indexa só as N primeiras."""
    if reset_collection:
        try:
            client.delete_collection("transactions")
            logger.info("Coleção 'transactions' antiga removida para reindexação total.")
        except NotFoundError:
            logger.info("Coleção 'transactions' não existia; será criada.")

    collection = client.get_or_create_collection(
        name="transactions",
        metadata={"description": "historico de transacoes com Google Embeddings"},
    )

    df = pd.read_csv(path)
    if limit is not None:
        df = df.head(limit)
    total_rows = len(df)
    logger.info("Iniciando indexação de %d transações...", total_rows)

    for i in range(0, total_rows, batch_size):
        batch = df.iloc[i : i + batch_size]
        texts = [transaction_to_text(row) for row in batch.to_dict("records")]
        ids = [str(x) for x in batch["transaction_id"].tolist()]
        
        try:
            embeddings = embed_with_retry(embedder, texts)
            
            metadatas = [
                {
                    "transaction_id": str(row["transaction_id"]),
                    "customer_id": str(row["customer_id"]),
                    "is_fraud": int(row["is_fraud"]),
                    "amount": float(row["amount"]),
                }
                for row in batch.to_dict("records")
            ]

            collection.upsert(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)
            time.sleep(3) # Pausa de segurança (Rate Limit)
            
            if (i // batch_size) % 10 == 0:
                logger.info("Progresso: %d/%d transações...", min(i + batch_size, total_rows), total_rows)
                
        except Exception as e:
            logger.error("Erro crítico no lote %d: %s", i, e)
            raise

def index_fraud_rules(client: ClientAPI, embedder: GoogleGenerativeAIEmbeddings) -> None:
    """Indexa regras de fraude completas."""
    try:
        client.delete_collection("fraud_rules")
        logger.info("🗑️ Coleção antiga de regras removida.")
    except NotFoundError:
        logger.info("Coleção 'fraud_rules' não existia; será criada.")

    collection = client.get_or_create_collection(
        name="fraud_rules",
        metadata={"description": "regras e padroes de fraude conhecidos"}
    )
    
    # As 10 regras completas do seu Datathon
    rules = [
        {"id": "rule_001", "text": "Device novo combinado com transação em menos de 30 minutos após acesso é forte indicador de fraude. Dispositivos não reconhecidos são usados em 85% dos casos de fraude por roubo de credenciais."},
        {"id": "rule_002", "text": "IP com score de risco acima de 0.7 indica origem suspeita. IPs de proxies, VPNs e redes TOR são frequentemente usados por fraudadores para mascarar localização real."},
        {"id": "rule_003", "text": "Transações realizadas entre 00h e 06h concentram fraude: 31,9% delas são fraude, contra 0,44% no restante do dia. Fraudadores operam na madrugada quando equipes de monitoramento são menores."},
        {"id": "rule_004", "text": "Mais de 2 tentativas falhas nas últimas 24h antes de uma transação aprovada é padrão clássico de ataque de força bruta em cartões. Risco deve ser escalado imediatamente."},
        {"id": "rule_005", "text": "Transação realizada a mais de 50km do endereço habitual do cliente sem notificação prévia de viagem é suspeita. Distância média em fraudes confirmadas é de 80km."},
        {"id": "rule_006", "text": "Velocity acima de 3 transações na mesma hora é anormal. Fraudadores testam cartões clonados com transações pequenas antes de realizar compras de alto valor."},
        {"id": "rule_007", "text": "Valor acima de 5x a média dos últimos 30 dias do cliente merece atenção, mas sozinho é sinal fraco: 11% dessas transações são fraude, e 22% das legítimas ficam acima de 3x a média. Combine com device novo, IP de risco e horário."},
        {"id": "rule_008", "text": "Compras em categorias de entretenimento e varejo online à madrugada com device novo combinam múltiplos fatores de risco. Probabilidade de fraude superior a 90%."},
        {"id": "rule_009", "text": "Transações online com cartão de crédito têm maior incidência de fraude que presenciais. O canal online representa 50% das fraudes mas apenas 30% das transações legítimas."},
        {"id": "rule_010", "text": "Tempo menor que 15 minutos entre transações consecutivas em localidades diferentes é fisicamente impossível e indica fraude por clonagem de cartão ou roubo de credenciais."}
    ]

    texts = [r["text"] for r in rules]
    ids = [r["id"] for r in rules]
    embeddings = embedder.embed_documents(texts)

    collection.upsert(ids=ids, embeddings=embeddings, documents=texts, metadatas=[{"rule_id": r["id"]} for r in rules])
    logger.info("✅ Regras de fraude indexadas com sucesso: %d", collection.count())

def search_similar_transactions(
    query: str,
    client: ClientAPI,
    embedder: GoogleGenerativeAIEmbeddings,
    n_results: int = 5,
    is_fraud: int | None = None,
) -> list:
    """
    Busca transações similares e retorna lista formatada.

    `is_fraud` (0 ou 1) restringe a busca a uma classe pelo metadado indexado. Sem o filtro, a busca
    semântica quase só devolve legítimas: elas são 98% da base.
    """
    collection = client.get_collection("transactions")
    query_embedding = embedder.embed_query(query)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        where={"is_fraud": is_fraud} if is_fraud is not None else None,
        include=["documents", "metadatas", "distances"],
    )

    if not results or not results["ids"] or len(results["ids"][0]) == 0:
        return []

    similar = []
    for i in range(len(results["ids"][0])):
        similar.append({
            "transaction_id": results["metadatas"][0][i].get("transaction_id", "N/A"),
            "customer_id": results["metadatas"][0][i].get("customer_id", "N/A"),
            "status": "FRAUDE" if results["metadatas"][0][i].get("is_fraud") == 1 else "LEGITIMA",
            "amount": results["metadatas"][0][i].get("amount", 0.0),
            "similarity": round(1 - results["distances"][0][i], 3),
            "description": results["documents"][0][i]
        })
    return similar

def search_fraud_rules(query: str, client: ClientAPI, embedder: GoogleGenerativeAIEmbeddings, n_results: int = 3) -> list:
    """Busca regras de fraude relevantes."""
    collection = client.get_collection("fraud_rules")
    query_embedding = embedder.embed_query(query)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        include=["documents", "distances"],
    )

    if not results or not results["ids"] or len(results["ids"][0]) == 0:
        return []

    return [
        {
            "rule": results["documents"][0][i],
            "relevance": round(1 - results["distances"][0][i], 3),
        }
        for i in range(len(results["ids"][0]))
    ]

def index_knowledge_base(client: ClientAPI, embedder: GoogleGenerativeAIEmbeddings, path: str = "data/knowledge_base/knowledge_base.json") -> None:
    """Indexa knowledge base conceitual do domínio de fraude."""
    import json
    try:
        client.delete_collection("knowledge_base")
        logger.info("Coleção antiga de knowledge_base removida.")
    except NotFoundError:
        logger.info("Coleção 'knowledge_base' não existia; será criada.")

    collection = client.get_or_create_collection(
        name="knowledge_base",
        metadata={"description": "conhecimento conceitual do dominio de fraude"}
    )

    with open(path) as f:
        docs = json.load(f)

    texts = [d["text"] for d in docs]
    ids = [d["id"] for d in docs]
    embeddings = embedder.embed_documents(texts)
    collection.upsert(ids=ids, embeddings=embeddings, documents=texts, metadatas=[{"kb_id": d["id"]} for d in docs])
    logger.info("✅ Knowledge base indexada: %d documentos", collection.count())

COLLECTIONS = ("transactions", "fraud_rules", "knowledge_base")
TARGETS = {"transactions": "transactions", "rules": "fraud_rules", "kb": "knowledge_base"}


def collection_counts(client: ClientAPI) -> dict[str, int | None]:
    """Quantidade de documentos por coleção; None quando a coleção não existe."""
    counts: dict[str, int | None] = {}
    for name in COLLECTIONS:
        try:
            counts[name] = client.get_collection(name).count()
        except NotFoundError:
            counts[name] = None
    return counts


def _print_status(client: ClientAPI) -> None:
    print(f"Chroma em {CHROMA_HOST}:{CHROMA_PORT}")
    for name, count in collection_counts(client).items():
        print(f"  {name:<16} {'ausente' if count is None else f'{count} documentos'}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.agent.rag_pipeline", description="Indexação do RAG no Chroma.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="mostra quantos documentos há em cada coleção")
    index = sub.add_parser("index", help="(re)indexa coleções do zero")
    index.add_argument("--only", nargs="+", choices=sorted(TARGETS), default=sorted(TARGETS),
                       help="coleções a indexar (padrão: todas)")
    index.add_argument("--limit", type=int, default=None, help="indexa só as N primeiras transações")
    index.add_argument("--yes", action="store_true",
                       help="confirma a indexação completa das transações (~200 chamadas de embedding)")
    args = parser.parse_args(argv)

    if args.command == "index" and "transactions" in args.only and args.limit is None and not args.yes:
        print("Indexar todas as transações faz ~200 chamadas à API de embeddings e leva ~10 min.\n"
              "Confirme com --yes, ou use --limit N para uma amostra.", file=sys.stderr)
        return 2

    try:
        # O HttpClient já tenta conectar no construtor; heartbeat confirma que o servidor responde.
        client = get_chroma_client()
        client.heartbeat()
    except Exception as e:  # noqa: BLE001 — erro de conexão vira mensagem e código de saída
        print(f"Chroma indisponível em {CHROMA_HOST}:{CHROMA_PORT} ({type(e).__name__}). "
              "Suba com: docker compose up -d", file=sys.stderr)
        return 1

    if args.command == "index":
        embedder = get_embedder()
        if "rules" in args.only:
            index_fraud_rules(client, embedder)
        if "kb" in args.only:
            index_knowledge_base(client, embedder)
        if "transactions" in args.only:
            index_transactions(client, embedder, reset_collection=True, limit=args.limit)

    _print_status(client)
    return 0


if __name__ == "__main__":
    sys.exit(main())
