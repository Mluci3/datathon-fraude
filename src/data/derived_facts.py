"""
Fatos derivados dos dados e do modelo: a fonte dos números citados na knowledge base e nas regras.

Antes, percentuais como "31,9% de fraude na madrugada" eram calculados à mão e escritos nos textos;
quando os dados mudavam, os textos ficavam errados. Esta etapa do pipeline (`dvc repro`, estágio
`facts`) recalcula tudo a partir de `data/raw`, `data/processed`, do modelo e das métricas, e grava
`data/facts/fatos.json`. Os textos usam marcadores que são preenchidos com esses valores
(ver `src/agent/conhecimento.py`).

Uso: python -m src.data.derived_facts
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.contracts import (
    DATASET_VERSAO,
    DESLOCAMENTO_IMPOSSIVEL_MIN,
    DISTANCIA_SUSPEITA_KM,
    FEATURE_COLS,
    HORAS_MADRUGADA,
    IP_RISCO_ALTO,
    LIMIAR_BLOQUEIO,
    LIMIAR_FRAUDE,
    METRICS_PATH,
    MODEL_PATH,
    TARGET_COL,
    TENTATIVAS_FALHAS_ALTO,
    URGENTE_MAX_MIN,
    VALOR_X_MEDIA_ALTO,
    VALOR_X_MEDIA_MODERADO,
    VELOCITY_1H_ALTA,
)

logger = logging.getLogger(__name__)

RAW_PATH = "data/raw/transactions.csv"
FEATURES_PATH = "data/processed/features.csv"
FATOS_PATH = "data/facts/fatos.json"

CATEGORIAS_RISCO_ONLINE = ["entretenimento", "varejo"]


def _taxa(serie: pd.Series) -> float:
    """Proporção de fraude num recorte (0 se o recorte estiver vazio)."""
    return float(serie.mean()) if len(serie) else 0.0


def calcular_fatos(raw: pd.DataFrame, features: pd.DataFrame, modelo: Any, metricas: dict) -> dict:
    """Calcula os fatos a partir dos dados brutos, das features, do modelo e das métricas."""
    fraude = raw[raw[TARGET_COL] == 1]
    legitima = raw[raw[TARGET_COL] == 0]

    madrugada = raw["hour"].isin(HORAS_MADRUGADA)
    online = raw["channel"] == "online"
    device_novo = raw["is_new_device"] == 1
    combinacao = online & madrugada & device_novo
    combinacao_categorias = combinacao & raw["merchant_category"].isin(CATEGORIAS_RISCO_ONLINE)
    razao_valor = raw["amount"] / raw["avg_amount_30d"]

    importancias = dict(zip(FEATURE_COLS, (float(v) for v in modelo.feature_importances_), strict=True))
    correlacoes = features[FEATURE_COLS].corrwith(features[TARGET_COL])
    params = modelo.get_params()

    return {
        "dataset": {
            "versao": DATASET_VERSAO,
            "n_transacoes": len(raw),
            "n_fraudes": len(fraude),
            "taxa_fraude": _taxa(raw[TARGET_COL]),
            "taxa_legitima": 1 - _taxa(raw[TARGET_COL]),
        },
        "limiares": {"fraude": LIMIAR_FRAUDE, "bloqueio": LIMIAR_BLOQUEIO},
        "regras": {
            "urgente_max_min": URGENTE_MAX_MIN,
            "velocity_1h_alta": VELOCITY_1H_ALTA,
            "ip_risco_alto": IP_RISCO_ALTO,
            "tentativas_falhas_alto": TENTATIVAS_FALHAS_ALTO,
            "distancia_suspeita_km": DISTANCIA_SUSPEITA_KM,
            "valor_x_media_alto": VALOR_X_MEDIA_ALTO,
            "valor_x_media_moderado": VALOR_X_MEDIA_MODERADO,
            "deslocamento_impossivel_min": DESLOCAMENTO_IMPOSSIVEL_MIN,
            "madrugada_inicio": min(HORAS_MADRUGADA),
            "madrugada_fim": max(HORAS_MADRUGADA),
        },
        "madrugada": {
            "taxa_fraude": _taxa(raw.loc[madrugada, TARGET_COL]),
            "taxa_fraude_resto_do_dia": _taxa(raw.loc[~madrugada, TARGET_COL]),
            "n_fraudes": int(madrugada[raw[TARGET_COL] == 1].sum()),
        },
        "device_novo": {"pct_das_fraudes": _taxa(fraude["is_new_device"])},
        "canal_online": {
            "pct_das_fraudes": _taxa(fraude["channel"] == "online"),
            "pct_das_legitimas": _taxa(legitima["channel"] == "online"),
            "taxa_fraude_com_madrugada_e_device_novo": _taxa(raw.loc[combinacao, TARGET_COL]),
            "taxa_fraude_entretenimento_varejo": _taxa(raw.loc[combinacao_categorias, TARGET_COL]),
        },
        "distancia": {"media_km_fraudes": float(fraude["distance_from_home"].mean())},
        "valor": {
            "taxa_fraude_acima_x_media_alto": _taxa(raw.loc[razao_valor > VALOR_X_MEDIA_ALTO, TARGET_COL]),
            "pct_legitimas_acima_x_media_moderado": _taxa(razao_valor[raw[TARGET_COL] == 0] > VALOR_X_MEDIA_MODERADO),
        },
        "is_urgent": {
            "correlacao_fraude": float(correlacoes["is_urgent"]),
            "maior_correlacao_do_dataset": bool(correlacoes.abs().idxmax() == "is_urgent"),
        },
        "modelo": {
            "n_estimators": int(params["n_estimators"]),
            "max_depth": int(params["max_depth"]),
            "importancias": importancias,
            "metricas": metricas,
        },
    }


def _arredondar(valor: Any, casas: int = 6) -> Any:
    """Arredonda floats (inclusive aninhados): o JSON fica estável entre plataformas no CI."""
    if isinstance(valor, float):
        return round(valor, casas)
    if isinstance(valor, dict):
        return {k: _arredondar(v, casas) for k, v in valor.items()}
    return valor


def gerar_fatos(
    raw_path: str = RAW_PATH,
    features_path: str = FEATURES_PATH,
    model_path: str = MODEL_PATH,
    metrics_path: str = METRICS_PATH,
    out_path: str = FATOS_PATH,
) -> dict:
    """Lê os artefatos do pipeline, calcula os fatos e grava o JSON."""
    raw = pd.read_csv(raw_path)
    features = pd.read_csv(features_path)
    modelo = joblib.load(model_path)
    metricas = json.loads(Path(metrics_path).read_text())

    fatos = _arredondar(calcular_fatos(raw, features, modelo, metricas))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(fatos, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    logger.info("Fatos derivados gravados em %s", out_path)
    return fatos


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    gerar_fatos()
