"""Fatos derivados (src/data/derived_facts.py) e renderização dos marcadores (src/agent/conhecimento.py)."""

import json
import os
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import pytest

from src.agent.conhecimento import formatar, renderizar
from src.contracts import FEATURE_COLS, METRICS_PATH, MODEL_PATH
from src.data.derived_facts import FATOS_PATH, _arredondar, calcular_fatos

# ── renderização ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "valor, formato, esperado",
    [
        (0.319192, "pct1", "31,9%"),
        (0.004419, "pct2", "0,44%"),
        (0.833333, "pct0", "83%"),
        (0.936651, "dec4", "0.9367"),
        (80.7155, "dec0", "81"),
        (10000, "int", "10.000"),
        (0.5, None, "0.5"),
    ],
)
def test_formatar(valor, formato, esperado):
    assert formatar(valor, formato) == esperado


def test_renderizar_preenche_marcadores_aninhados():
    fatos = {"madrugada": {"taxa_fraude": 0.319192}, "regras": {"ip_risco_alto": 0.7}}
    texto = "Madrugada: {madrugada.taxa_fraude|pct1}; IP acima de {regras.ip_risco_alto}."
    assert renderizar(texto, fatos) == "Madrugada: 31,9%; IP acima de 0.7."


def test_renderizar_falha_com_fato_inexistente():
    with pytest.raises(KeyError):
        renderizar("{madrugada.nao_existe|pct1}", {"madrugada": {}})


def test_renderizar_falha_com_formato_desconhecido():
    with pytest.raises(ValueError):
        renderizar("{a.b|xyz}", {"a": {"b": 1}})


def test_arredondar_aninhado():
    assert _arredondar({"a": 0.1234567891, "b": {"c": 2.0000004}, "d": 3}) == {"a": 0.123457, "b": {"c": 2.0}, "d": 3}


# ── cálculo dos fatos ────────────────────────────────────────────────────────


def _cenario():
    # 4 transações na madrugada (2 fraudes) e 4 de dia (0 fraudes)
    raw = pd.DataFrame(
        {
            "transaction_id": [f"TXN_{i:06d}" for i in range(8)],
            "hour": [1, 2, 3, 4, 10, 12, 14, 16],
            "channel": ["online", "online", "presencial", "app", "online", "presencial", "app", "presencial"],
            "is_new_device": [1, 1, 0, 0, 0, 0, 0, 0],
            "merchant_category": ["varejo", "entretenimento", "saude", "varejo", "varejo", "saude", "saude", "saude"],
            "distance_from_home": [100.0, 60.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0],
            "amount": [600.0, 50.0, 10.0, 10.0, 400.0, 10.0, 10.0, 10.0],
            "avg_amount_30d": [100.0] * 8,
            "is_fraud": [1, 1, 0, 0, 0, 0, 0, 0],
        }
    )
    features = pd.DataFrame(np.zeros((8, len(FEATURE_COLS))), columns=FEATURE_COLS)
    features["is_urgent"] = [1, 1, 0, 0, 0, 0, 0, 0]
    features["amount"] = [1, 0, 0, 0, 1, 0, 0, 0]
    features["is_fraud"] = raw["is_fraud"]
    modelo = SimpleNamespace(
        feature_importances_=np.linspace(0, 1, len(FEATURE_COLS)),
        get_params=lambda: {"n_estimators": 10, "max_depth": 3},
    )
    return raw, features, modelo


def test_calcular_fatos_em_cenario_conhecido():
    raw, features, modelo = _cenario()
    fatos = calcular_fatos(raw, features, modelo, {"auc": 0.9})

    assert fatos["dataset"]["n_transacoes"] == 8 and fatos["dataset"]["n_fraudes"] == 2
    assert fatos["madrugada"]["taxa_fraude"] == 0.5  # 2 fraudes em 4 transações das 0h às 6h
    assert fatos["madrugada"]["taxa_fraude_resto_do_dia"] == 0.0
    assert fatos["madrugada"]["n_fraudes"] == 2
    assert fatos["device_novo"]["pct_das_fraudes"] == 1.0
    assert fatos["canal_online"]["pct_das_fraudes"] == 1.0
    assert fatos["canal_online"]["pct_das_legitimas"] == pytest.approx(1 / 6)
    assert fatos["canal_online"]["taxa_fraude_com_madrugada_e_device_novo"] == 1.0
    assert fatos["distancia"]["media_km_fraudes"] == 80.0
    # razão valor/média: 6x (fraude) e 4x (legítima); acima de 5x só a fraude
    assert fatos["valor"]["taxa_fraude_acima_x_media_alto"] == 1.0
    assert fatos["valor"]["pct_legitimas_acima_x_media_moderado"] == pytest.approx(1 / 6)
    assert fatos["is_urgent"]["correlacao_fraude"] == pytest.approx(1.0)
    assert fatos["modelo"]["n_estimators"] == 10 and fatos["modelo"]["metricas"] == {"auc": 0.9}


@pytest.mark.skipif(
    not (os.path.exists(MODEL_PATH) and os.path.exists("data/raw/transactions.csv")),
    reason="pipeline não gerado (rode `dvc repro`)",
)
def test_fatos_versionados_batem_com_os_dados():
    # fatos.json está no git; se os dados ou o modelo mudarem sem `dvc repro`, este teste avisa.
    raw = pd.read_csv("data/raw/transactions.csv")
    features = pd.read_csv("data/processed/features.csv")
    modelo = joblib.load(MODEL_PATH)
    with open(METRICS_PATH) as f:
        metricas = json.load(f)
    with open(FATOS_PATH) as f:
        versionados = json.load(f)
    assert _arredondar(calcular_fatos(raw, features, modelo, metricas)) == versionados
