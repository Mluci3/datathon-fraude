"""Testes do RAG, das tools e da montagem do agente — sem rede (Chroma, Gemini e MLflow simulados)."""
import json
import os
import subprocess
from types import SimpleNamespace

import pandas as pd
import pytest
from chromadb.errors import NotFoundError

from src.agent import rag_pipeline, tools

# ─────────────────────────────────────────────
# Dublês de Chroma e embedder
# ─────────────────────────────────────────────


class FakeEmbedder:
    def embed_documents(self, texts):
        return [[float(len(t)), 1.0] for t in texts]

    def embed_query(self, text):
        return [float(len(text)), 1.0]


class FakeCollection:
    def __init__(self, query_result=None):
        self.upserts = []
        self.queries = []
        self.query_result = query_result or {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}

    def upsert(self, **kwargs):
        self.upserts.append(kwargs)

    def count(self):
        return sum(len(u["ids"]) for u in self.upserts)

    def query(self, **kwargs):
        self.queries.append(kwargs)
        return self.query_result


class FakeClient:
    def __init__(self, collections=None, existing=()):
        self.collections = collections or {}
        self.existing = set(existing)
        self.deleted = []

    def delete_collection(self, name):
        if name not in self.existing:
            raise NotFoundError(f"Collection {name} does not exist.")
        self.deleted.append(name)

    def get_or_create_collection(self, name, metadata=None):
        return self.collections.setdefault(name, FakeCollection())

    def get_collection(self, name):
        if name not in self.collections:
            raise NotFoundError(f"Collection {name} does not exist.")
        return self.collections[name]

    def heartbeat(self):
        return 1


SIMILARES = {
    "ids": [["TXN_000001", "TXN_000002"]],
    "documents": [["doc fraude", "doc legit"]],
    "metadatas": [[
        {"transaction_id": "TXN_000001", "customer_id": "CUST_0001", "is_fraud": 1, "amount": 3200.0},
        {"transaction_id": "TXN_000002", "customer_id": "CUST_0002", "is_fraud": 0, "amount": 80.0},
    ]],
    "distances": [[0.1, 0.4]],
}
REGRAS = {"ids": [["rule_001"]], "documents": [["Device novo combinado com transação rápida " * 5]], "distances": [[0.2]]}
KB = {"ids": [["kb_1", "kb_2"]], "documents": [["PSI mede drift", "irrelevante"]], "distances": [[0.3, 0.9]]}


# ─────────────────────────────────────────────
# rag_pipeline
# ─────────────────────────────────────────────

def test_transaction_to_text_fraude_e_legitima():
    fraude = rag_pipeline.transaction_to_text({"transaction_id": "TXN_1", "is_fraud": 1, "is_new_device": 1, "is_night": 1, "amount": 10})
    legit = rag_pipeline.transaction_to_text({"transaction_id": "TXN_2", "is_fraud": 0, "is_new_device": 0, "is_night": 0, "amount": 10})
    assert fraude.startswith("FRAUDE CONFIRMADA") and "device NOVO" in fraude and "madrugada" in fraude
    assert legit.startswith("TRANSAÇÃO LEGÍTIMA") and "device conhecido" in legit and "horário comercial" in legit


def test_index_transactions_em_lotes(tmp_path, raw_transactions, monkeypatch):
    monkeypatch.setattr(rag_pipeline.time, "sleep", lambda _s: None)
    caminho = tmp_path / "transactions.csv"
    raw_transactions.head(120).to_csv(caminho, index=False)
    client = FakeClient(existing={"transactions"})

    rag_pipeline.index_transactions(client, FakeEmbedder(), path=str(caminho), batch_size=50, reset_collection=True)

    colecao = client.collections["transactions"]
    assert client.deleted == ["transactions"]
    assert [len(u["ids"]) for u in colecao.upserts] == [50, 50, 20]
    assert colecao.upserts[0]["metadatas"][0].keys() == {"transaction_id", "customer_id", "is_fraud", "amount"}


def test_index_transactions_colecao_inexistente_e_criada(tmp_path, raw_transactions, monkeypatch):
    monkeypatch.setattr(rag_pipeline.time, "sleep", lambda _s: None)
    caminho = tmp_path / "transactions.csv"
    raw_transactions.head(5).to_csv(caminho, index=False)
    client = FakeClient()

    rag_pipeline.index_transactions(client, FakeEmbedder(), path=str(caminho), reset_collection=True)
    assert client.collections["transactions"].count() == 5


def test_index_transactions_propaga_erro_do_lote(tmp_path, raw_transactions, monkeypatch):
    monkeypatch.setattr(rag_pipeline.time, "sleep", lambda _s: None)
    caminho = tmp_path / "transactions.csv"
    raw_transactions.head(5).to_csv(caminho, index=False)

    class Quebrado(FakeCollection):
        def upsert(self, **_kwargs):
            raise RuntimeError("chroma fora do ar")

    client = FakeClient(collections={"transactions": Quebrado()})
    with pytest.raises(RuntimeError):
        rag_pipeline.index_transactions(client, FakeEmbedder(), path=str(caminho))


def test_index_fraud_rules_indexa_dez_regras():
    client = FakeClient()
    rag_pipeline.index_fraud_rules(client, FakeEmbedder())
    assert client.collections["fraud_rules"].count() == 10


def test_index_knowledge_base_usa_json_do_projeto():
    caminho = "data/knowledge_base/knowledge_base.json"
    with open(caminho) as f:
        esperado = len(json.load(f))
    client = FakeClient(existing={"knowledge_base"})
    rag_pipeline.index_knowledge_base(client, FakeEmbedder(), path=caminho)
    assert client.collections["knowledge_base"].count() == esperado


def test_search_similar_transactions_formata_resultado():
    client = FakeClient(collections={"transactions": FakeCollection(SIMILARES)})
    resultado = rag_pipeline.search_similar_transactions("device novo", client, FakeEmbedder())
    assert [r["status"] for r in resultado] == ["FRAUDE", "LEGITIMA"]
    assert resultado[0]["similarity"] == 0.9


def test_search_vazio_retorna_lista_vazia():
    client = FakeClient(collections={"transactions": FakeCollection(), "fraud_rules": FakeCollection()})
    assert rag_pipeline.search_similar_transactions("x", client, FakeEmbedder()) == []
    assert rag_pipeline.search_fraud_rules("x", client, FakeEmbedder()) == []


def test_search_fraud_rules_relevancia():
    client = FakeClient(collections={"fraud_rules": FakeCollection(REGRAS)})
    assert rag_pipeline.search_fraud_rules("x", client, FakeEmbedder())[0]["relevance"] == 0.8


def test_embed_with_retry_repete_apos_falha(monkeypatch):
    chamadas = []

    class Instavel(FakeEmbedder):
        def embed_documents(self, texts):
            chamadas.append(1)
            if len(chamadas) == 1:
                raise ConnectionError("rate limit")
            return super().embed_documents(texts)

    monkeypatch.setattr(rag_pipeline.embed_with_retry.retry, "sleep", lambda _s: None)
    assert rag_pipeline.embed_with_retry(Instavel(), ["a"]) == [[1.0, 1.0]]
    assert len(chamadas) == 2


def test_get_chroma_client_usa_host_e_porta(monkeypatch):
    capturado = {}
    monkeypatch.setattr(rag_pipeline.chromadb, "HttpClient", lambda host, port: capturado.update(host=host, port=port) or "client")
    assert rag_pipeline.get_chroma_client() == "client"
    assert capturado == {"host": rag_pipeline.CHROMA_HOST, "port": rag_pipeline.CHROMA_PORT}


def test_get_embedder_passa_chave_como_secret(monkeypatch):
    capturado = {}
    monkeypatch.setenv("GOOGLE_API_KEY", "chave-de-teste")
    monkeypatch.setattr(rag_pipeline, "GoogleGenerativeAIEmbeddings", lambda **kw: capturado.update(kw) or "embedder")
    assert rag_pipeline.get_embedder() == "embedder"
    assert capturado["api_key"].get_secret_value() == "chave-de-teste"


# ─────────────────────────────────────────────
# linha de comando do RAG (status / index)
# ─────────────────────────────────────────────

@pytest.fixture
def cli(monkeypatch):
    client = FakeClient()
    monkeypatch.setattr(rag_pipeline, "get_chroma_client", lambda: client)
    monkeypatch.setattr(rag_pipeline, "get_embedder", lambda: FakeEmbedder())
    monkeypatch.setattr(rag_pipeline.time, "sleep", lambda _s: None)
    return client


def test_cli_status_mostra_colecoes_ausentes(cli, capsys):
    assert rag_pipeline.main(["status"]) == 0
    saida = capsys.readouterr().out
    assert "transactions" in saida and "ausente" in saida


def test_cli_index_regras_e_kb(cli, capsys):
    assert rag_pipeline.main(["index", "--only", "rules", "kb"]) == 0
    contagens = rag_pipeline.collection_counts(cli)
    assert contagens["fraud_rules"] == 10
    assert contagens["knowledge_base"] > 0
    assert contagens["transactions"] is None  # não pedida
    assert "10 documentos" in capsys.readouterr().out


def test_cli_index_transacoes_com_limite(cli, tmp_path, raw_transactions, monkeypatch):
    caminho = tmp_path / "transactions.csv"
    raw_transactions.to_csv(caminho, index=False)
    original = rag_pipeline.index_transactions
    monkeypatch.setattr(rag_pipeline, "index_transactions", lambda c, e, **kw: original(c, e, path=str(caminho), **kw))

    assert rag_pipeline.main(["index", "--only", "transactions", "--limit", "30"]) == 0
    assert rag_pipeline.collection_counts(cli)["transactions"] == 30


def test_cli_index_completo_exige_confirmacao(cli, capsys):
    assert rag_pipeline.main(["index"]) == 2
    assert "--yes" in capsys.readouterr().err
    assert rag_pipeline.collection_counts(cli) == {"transactions": None, "fraud_rules": None, "knowledge_base": None}


def test_cli_chroma_fora_do_ar(monkeypatch, capsys):
    class Offline(FakeClient):
        def heartbeat(self):
            raise ConnectionError("recusado")

    monkeypatch.setattr(rag_pipeline, "get_chroma_client", lambda: Offline())
    assert rag_pipeline.main(["status"]) == 1
    assert "docker compose up -d" in capsys.readouterr().err


def test_cli_chroma_fora_do_ar_no_construtor(monkeypatch, capsys):
    # O chromadb.HttpClient real levanta ValueError já ao ser criado, sem servidor.
    def sem_servidor():
        raise ValueError("Could not connect to a Chroma server.")

    monkeypatch.setattr(rag_pipeline, "get_chroma_client", sem_servidor)
    assert rag_pipeline.main(["status"]) == 1
    assert "docker compose up -d" in capsys.readouterr().err


# ─────────────────────────────────────────────
# explain_prediction_tool (subprocess simulado)
# ─────────────────────────────────────────────

ANALISE = {
    "transaction_id": "TXN_009930", "customer_id": "CUST_0139", "fraud_score": 0.97,
    "prediction": "FRAUDE", "action": "BLOQUEAR",
    "top_features": [{"feature": "ip_risk_score", "importance": 0.41, "value": 0.91}],
    "amount": 3200.0, "channel": "online", "city": "Manaus", "timestamp": "2024-03-01 03:12:00",
    "is_new_device": 1, "ip_risk_score": 0.91, "failed_txns_last_24h": 4, "distance_from_home": 120.0,
}


def _fake_run(stdout="", returncode=0, stderr=""):
    chamadas = []

    def run(args, **kwargs):
        chamadas.append(args)
        return SimpleNamespace(stdout=stdout, returncode=returncode, stderr=stderr)

    return run, chamadas


def test_explain_formata_analise(monkeypatch):
    run, chamadas = _fake_run(json.dumps(ANALISE))
    monkeypatch.setattr(subprocess, "run", run)
    saida = tools._explain_prediction_fn("TXN_009930")

    assert "ANÁLISE DA TRANSAÇÃO TXN_009930" in saida
    assert "Score de fraude: 0.97" in saida
    assert "Device novo: Sim" in saida
    # o ID vai como argumento, nunca dentro do código
    assert chamadas[0][-1] == "TXN_009930"
    assert "TXN_009930" not in chamadas[0][2]


def test_explain_normaliza_id_curto(monkeypatch):
    run, chamadas = _fake_run(json.dumps(ANALISE))
    monkeypatch.setattr(subprocess, "run", run)
    tools._explain_prediction_fn("5523")
    assert chamadas[0][-1] == "TXN_005523"


def test_explain_transacao_inexistente(monkeypatch):
    run, _ = _fake_run(json.dumps({"error": "not found"}))
    monkeypatch.setattr(subprocess, "run", run)
    assert tools._explain_prediction_fn("TXN_999999") == "Transação TXN_999999 não encontrada."


def test_explain_subprocess_falhou_nao_vaza_stderr(monkeypatch):
    run, _ = _fake_run(returncode=1, stderr="Traceback ... /Users/segredo/models/champion_v3.joblib")
    monkeypatch.setattr(subprocess, "run", run)
    saida = tools._explain_prediction_fn("TXN_009930")
    assert saida == "Erro interno ao analisar a transação."


def test_explain_saida_invalida_vira_erro_interno(monkeypatch):
    run, _ = _fake_run("isto não é json")
    monkeypatch.setattr(subprocess, "run", run)
    assert tools._explain_prediction_fn("TXN_009930") == "Erro interno ao analisar a transação."


@pytest.mark.skipif(
    not (os.path.exists("models/champion_v3.joblib") and os.path.exists("data/processed/features.csv")),
    reason="modelo ou dados não disponíveis no ambiente CI",
)
def test_explain_com_modelo_real():
    saida = tools._explain_prediction_fn("TXN_009930")
    assert "ANÁLISE DA TRANSAÇÃO TXN_009930" in saida
    assert "Score de fraude:" in saida


# ─────────────────────────────────────────────
# query_model_registry_tool (MlflowClient simulado)
# ─────────────────────────────────────────────

def _registry_client(monkeypatch, versions=None, erro=None, registrados=("fraud-detector-champion",)):
    class Client:
        def search_registered_models(self):
            if erro:
                raise erro
            return [SimpleNamespace(name=n) for n in registrados]

        def search_model_versions(self, filtro):
            if erro:
                raise erro
            return versions or []

    monkeypatch.setattr(tools.mlflow, "set_tracking_uri", lambda _u: None)
    monkeypatch.setattr(tools.mlflow.tracking, "MlflowClient", Client)


def test_registry_lista_versoes(monkeypatch):
    versao = SimpleNamespace(version="3", tags={"stage": "production", "algorithm": "xgboost", "auc": "0.99"})
    _registry_client(monkeypatch, [versao])
    saida = tools._query_model_registry_fn("fraud-detector-champion")
    assert "Versão 3" in saida and "Stage: production" in saida and "Recall: N/A" in saida


def test_registry_lista_todos_os_modelos_registrados(monkeypatch):
    _registry_client(monkeypatch, [], registrados=("fraud-detector-champion", "fraud-detector-challenger"))
    saida = tools._query_model_registry_fn("fraud-detector-champion")
    assert "MODELOS REGISTRADOS (2): fraud-detector-challenger, fraud-detector-champion" in saida


def test_registry_modelo_sem_versoes(monkeypatch):
    _registry_client(monkeypatch, [])
    assert "não encontrado" in tools._query_model_registry_fn("fraud-detector-challenger")


def test_registry_indisponivel_nao_vaza_erro(monkeypatch):
    _registry_client(monkeypatch, erro=ConnectionError("http://localhost:5001 recusou"))
    saida = tools._query_model_registry_fn("fraud-detector-champion")
    assert saida == "Erro interno ao consultar o Model Registry."


def test_registry_rejeita_modelo_fora_da_allowlist(monkeypatch):
    _registry_client(monkeypatch, erro=AssertionError("não deveria consultar"))
    assert "modelo deve ser um de" in tools._query_model_registry_fn("../../etc/passwd")


# ─────────────────────────────────────────────
# query_transactions_tool (RAG simulado)
# ─────────────────────────────────────────────

def test_query_transactions_monta_resposta(monkeypatch):
    client = FakeClient(collections={
        "transactions": FakeCollection(SIMILARES),
        "fraud_rules": FakeCollection(REGRAS),
        "knowledge_base": FakeCollection(KB),
    })
    monkeypatch.setattr(tools, "_get_rag", lambda: (client, FakeEmbedder()))
    saida = tools._query_transactions_fn("device novo e IP de risco")

    assert "Fraudes confirmadas (1)" in saida
    assert "Transações legítimas similares (1)" in saida
    assert "Regras de fraude relevantes" in saida
    assert "PSI mede drift" in saida
    assert "irrelevante" not in saida  # relevância 0.1 < 0.3


def test_query_transactions_busca_fraudes_e_legitimas_separadamente(monkeypatch):
    transacoes = FakeCollection(SIMILARES)
    client = FakeClient(collections={"transactions": transacoes, "fraud_rules": FakeCollection(REGRAS)})
    monkeypatch.setattr(tools, "_get_rag", lambda: (client, FakeEmbedder()))
    saida = tools._query_transactions_fn("casos de fraude com device novo")

    assert [q["where"] for q in transacoes.queries] == [{"is_fraud": 1}, {"is_fraud": 0}]
    assert [q["n_results"] for q in transacoes.queries] == [5, 3]
    # o fake devolve as mesmas linhas nas duas buscas: cada transação aparece uma vez só
    assert saida.count("TXN_000001") == 1 and saida.count("TXN_000002") == 1


def test_search_similar_transactions_sem_filtro_nao_restringe_classe():
    transacoes = FakeCollection(SIMILARES)
    rag_pipeline.search_similar_transactions("x", FakeClient(collections={"transactions": transacoes}), FakeEmbedder())
    assert transacoes.queries[0]["where"] is None


def test_query_transactions_sem_knowledge_base(monkeypatch):
    client = FakeClient(collections={"transactions": FakeCollection(SIMILARES), "fraud_rules": FakeCollection(REGRAS)})
    monkeypatch.setattr(tools, "_get_rag", lambda: (client, FakeEmbedder()))
    saida = tools._query_transactions_fn("device novo")
    assert "Fraudes confirmadas" in saida
    assert "Conhecimento conceitual" not in saida


def test_query_transactions_chroma_fora_do_ar(monkeypatch):
    monkeypatch.setattr(tools, "_get_rag", lambda: (FakeClient(), FakeEmbedder()))
    assert tools._query_transactions_fn("qualquer") == "Erro interno ao buscar transações."


def test_get_rag_inicializa_uma_vez(monkeypatch):
    criados = []
    monkeypatch.setattr(tools, "_chroma_client", None)
    monkeypatch.setattr(tools, "get_chroma_client", lambda: criados.append("c") or "client")
    monkeypatch.setattr(tools, "get_embedder", lambda: "embedder")
    assert tools._get_rag() == ("client", "embedder")
    assert tools._get_rag() == ("client", "embedder")
    assert criados == ["c"]


def test_tools_registradas():
    assert [t.name for t in tools.TOOLS] == [
        "explain_prediction_tool", "query_model_registry_tool", "query_transactions_tool",
    ]


# ─────────────────────────────────────────────
# react_agent
# ─────────────────────────────────────────────

def test_prompt_tem_regras_de_seguranca():
    from src.agent.react_agent import REACT_PROMPT

    sistema = REACT_PROMPT.messages[0].prompt.template
    assert "REGRAS DE SEGURANÇA" in sistema
    assert "input" in REACT_PROMPT.input_variables
    # sistema → usuário → scratchpad; o lembrete fecha a mensagem de sistema
    tipos = [type(m).__name__ for m in REACT_PROMPT.messages]
    assert tipos == ["SystemMessagePromptTemplate", "HumanMessagePromptTemplate", "MessagesPlaceholder"]
    assert sistema.rstrip().endswith("nos dados retornados pelas ferramentas.")


def test_create_agent_monta_executor(monkeypatch):
    from langchain_core.callbacks import BaseCallbackHandler

    from src.agent import react_agent

    callback = BaseCallbackHandler()
    monkeypatch.setenv("GOOGLE_API_KEY", "chave-de-teste")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-teste")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-teste")
    monkeypatch.setattr(react_agent, "CallbackHandler", lambda: callback)
    executor = react_agent.create_agent()

    assert executor.max_iterations == 10
    assert [t.name for t in executor.tools] == [t.name for t in tools.TOOLS]
    assert executor.callbacks == [callback]


@pytest.mark.parametrize("publica,secreta", [(None, None), ("pk-teste", None), (None, "sk-teste")])
def test_agente_sem_chaves_langfuse_roda_sem_tracing(publica, secreta, monkeypatch):
    from src.agent import react_agent

    for nome, valor in (("LANGFUSE_PUBLIC_KEY", publica), ("LANGFUSE_SECRET_KEY", secreta)):
        if valor:
            monkeypatch.setenv(nome, valor)
        else:
            monkeypatch.delenv(nome, raising=False)
    monkeypatch.setattr(react_agent, "CallbackHandler", lambda: pytest.fail("não deveria criar o handler"))
    monkeypatch.setenv("GOOGLE_API_KEY", "chave-de-teste")

    assert react_agent.observability_callbacks() == []
    assert react_agent.create_agent().callbacks == []


def test_features_csv_tem_colunas_da_tool():
    # Garante que o arquivo de features (quando presente) tem as colunas usadas pela tool.
    if not os.path.exists("data/processed/features.csv"):
        pytest.skip("features.csv não disponível")
    colunas = set(pd.read_csv("data/processed/features.csv", nrows=1).columns)
    assert set(tools.FEATURE_COLS) | {"transaction_id"} <= colunas
