"""Testes de treino, explicabilidade e registro dos modelos."""
from types import SimpleNamespace

import mlflow
import numpy as np
import pytest
from xgboost import XGBClassifier

from src.models import baseline_mlp, explainer, registry, train
from src.models.explainer import FEATURE_COLS, _generate_interpretation, explain_prediction


@pytest.fixture(scope="module")
def tiny_model(features_df):
    model = XGBClassifier(n_estimators=20, max_depth=3, random_state=0)
    model.fit(features_df[FEATURE_COLS], features_df["is_fraud"])
    return model


# ─────────────────────────────────────────────
# explainer
# ─────────────────────────────────────────────

def test_explain_prediction_estrutura(tiny_model, features_df):
    txn = features_df.iloc[0].to_dict()
    resultado = explain_prediction(txn, tiny_model)

    assert resultado["transaction_id"] == txn["transaction_id"]
    assert 0.0 <= resultado["fraud_score"] <= 1.0
    assert resultado["prediction"] in {"FRAUDE", "LEGITIMA"}
    assert len(resultado["top_features"]) == 4
    for f in resultado["top_features"]:
        assert f["feature"] in FEATURE_COLS
        assert f["direction"] in {"aumenta risco", "reduz risco"}
    # top features ordenadas por |SHAP|
    valores = [abs(f["shap_value"]) for f in resultado["top_features"]]
    assert valores == sorted(valores, reverse=True)


def test_explain_prediction_fraude_tem_score_maior(tiny_model, features_df):
    fraude = features_df[features_df["is_fraud"] == 1].iloc[0].to_dict()
    legit = features_df[features_df["is_fraud"] == 0].iloc[0].to_dict()
    assert explain_prediction(fraude, tiny_model)["fraud_score"] > explain_prediction(legit, tiny_model)["fraud_score"]


@pytest.mark.parametrize("score,acao", [(0.95, "BLOQUEAR"), (0.6, "REVISAR"), (0.1, "APROVAR")])
def test_acao_por_faixa_de_score(score, acao, features_df, monkeypatch):
    class ModeloFixo:
        def predict_proba(self, df):
            return [[1 - score, score]]

    # SHAP precisa de um modelo de árvore; aqui só a regra de ação interessa.
    monkeypatch.setattr(
        explainer.shap, "TreeExplainer",
        lambda _m: SimpleNamespace(shap_values=lambda df: np.zeros((1, len(FEATURE_COLS)))),
    )
    resultado = explain_prediction(features_df.iloc[0].to_dict(), ModeloFixo())
    assert resultado["action"].startswith(acao)


@pytest.mark.parametrize("score,nivel", [(0.9, "ALTO"), (0.5, "MÉDIO"), (0.1, "BAIXO")])
def test_interpretacao_por_nivel(score, nivel):
    texto = _generate_interpretation(score, [{"feature": "ip_risk_score", "direction": "aumenta risco"}])
    assert f"Risco {nivel}" in texto
    assert "ip_risk_score" in texto


def test_interpretacao_sem_features():
    assert "N/A" in _generate_interpretation(0.1, [])


def test_load_champion_usa_registry(monkeypatch):
    chamadas = []
    monkeypatch.setattr(mlflow.sklearn, "load_model", lambda uri: chamadas.append(uri) or "modelo")
    assert explainer.load_champion() == "modelo"
    assert chamadas == ["models:/fraud-detector-champion/3"]


# ─────────────────────────────────────────────
# treino (MLflow em SQLite temporário)
# ─────────────────────────────────────────────

def test_train_xgboost_loga_run(features_df, mlflow_uri, monkeypatch):
    monkeypatch.setattr(train, "MLFLOW_URI", mlflow_uri)
    run_id = train.train_xgboost(features_df)

    run = mlflow.get_run(run_id)
    assert run.info.run_name == "xgboost-champion-v2"
    for metrica in ("auc", "precision", "recall", "f1"):
        assert 0.0 <= run.data.metrics[metrica] <= 1.0
    assert run.data.tags["dataset"] == "enriched-v2"


def test_train_mlp_loga_run(features_df, mlflow_uri, monkeypatch):
    monkeypatch.setattr(baseline_mlp, "MLFLOW_URI", mlflow_uri)
    run_id = baseline_mlp.train_mlp(features_df)

    run = mlflow.get_run(run_id)
    assert run.data.params["epochs"] == "50"
    assert "loss" in run.data.metrics
    for metrica in ("auc", "precision", "recall", "f1"):
        assert 0.0 <= run.data.metrics[metrica] <= 1.0


@pytest.mark.parametrize("modulo,funcao", [(train, "train_xgboost"), (baseline_mlp, "train_mlp")])
def test_auc_calculada_sobre_probabilidade(modulo, funcao, features_df, mlflow_uri, monkeypatch):
    recebido = []
    original = modulo.roc_auc_score
    monkeypatch.setattr(modulo, "MLFLOW_URI", mlflow_uri)
    monkeypatch.setattr(modulo, "roc_auc_score", lambda y, s: recebido.append(np.asarray(s)) or original(y, s))

    getattr(modulo, funcao)(features_df)

    scores = recebido[0]
    # predição binária teria só 0 e 1; probabilidade tem valores intermediários
    assert not set(np.unique(scores)) <= {0, 1}
    assert ((scores >= 0) & (scores <= 1)).all()


def test_fraud_mlp_saida_entre_zero_e_um():
    import torch

    modelo = baseline_mlp.FraudMLP(input_dim=5)
    saida = modelo(torch.randn(8, 5))
    assert saida.shape == (8, 1)
    assert torch.all((saida >= 0) & (saida <= 1))


# ─────────────────────────────────────────────
# registry (MlflowClient simulado)
# ─────────────────────────────────────────────

class _FakeClient:
    def __init__(self, runs):
        self.runs = runs
        self.tags = {}

    def search_runs(self, **_kwargs):
        return self.runs

    def set_model_version_tag(self, name, version, key, value):
        self.tags[key] = value


def _run(nome, metricas):
    return SimpleNamespace(
        info=SimpleNamespace(run_name=nome, run_id="abc123"),
        data=SimpleNamespace(metrics=metricas),
    )


def test_register_models_registra_champion(monkeypatch):
    client = _FakeClient([_run("outro", {}), _run("xgboost-champion-v2", {"auc": 0.91234, "recall": 0.8, "f1": 0.75})])
    registrados = []
    monkeypatch.setattr(registry, "MlflowClient", lambda: client)
    monkeypatch.setattr(registry.mlflow, "set_tracking_uri", lambda _uri: None)
    monkeypatch.setattr(
        registry.mlflow, "register_model",
        lambda model_uri, name: registrados.append((model_uri, name)) or SimpleNamespace(version="7"),
    )

    registry.register_models()

    assert registrados == [("runs:/abc123/model", "fraud-detector-champion")]
    assert client.tags["stage"] == "production"
    assert client.tags["auc"] == "0.9123"


def test_register_models_sem_run_nao_registra(monkeypatch):
    client = _FakeClient([_run("outro", {})])
    monkeypatch.setattr(registry, "MlflowClient", lambda: client)
    monkeypatch.setattr(registry.mlflow, "set_tracking_uri", lambda _uri: None)
    monkeypatch.setattr(registry.mlflow, "register_model", lambda **_kw: pytest.fail("não deveria registrar"))

    registry.register_models()
    assert client.tags == {}
