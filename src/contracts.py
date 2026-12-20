"""
Contratos do sistema: a fonte única dos fatos que o pipeline, o modelo, a API e o agente compartilham.

Antes, a lista de features estava copiada em quatro módulos e os limiares de decisão, em três.
Qualquer mudança aqui vale para todos: feature engineering, treino, explicação, /predict e tools.
"""

from __future__ import annotations

# ── Dados ────────────────────────────────────────────────────────────────────
ID_COLS = ["transaction_id", "customer_id"]
TARGET_COL = "is_fraud"

# Features do modelo, na ordem em que o champion foi treinado.
FEATURE_COLS = [
    "amount",
    "distance_from_home",
    "velocity_1h",
    "velocity_24h",
    "avg_amount_30d",
    "account_balance",
    "is_new_device",
    "time_since_last_txn_min",
    "failed_txns_last_24h",
    "ip_risk_score",
    "amount_ratio",
    "is_night",
    "high_velocity",
    "is_online",
    "is_credit",
    "is_urgent",
    "merchant_category_encoded",
]

DATASET_VERSAO = "enriched-v2"

# Horas consideradas noturnas pela feature `is_night` (22h às 6h).
HORAS_NOTURNAS = frozenset({22, 23, 0, 1, 2, 3, 4, 5, 6})
# Madrugada nas regras de fraude e nos fatos derivados: das 0h às 6h (hora 6 incluída).
# As duas definições divergem; alinhá-las muda o modelo e fica para o gerador v2.
HORAS_MADRUGADA = frozenset({0, 1, 2, 3, 4, 5, 6})

# ── Regras de negócio ────────────────────────────────────────────────────────
# Parâmetros das regras de fraude (data/rules/fraud_rules.json) e de features derivadas.
# As estatísticas associadas a eles são calculadas em src/data/derived_facts.py.
URGENTE_MAX_MIN = 30  # is_urgent: device novo e menos de 30 min desde a última transação
VELOCITY_1H_ALTA = 3  # high_velocity: mais de 3 transações na mesma hora
IP_RISCO_ALTO = 0.7  # ip_risk_score acima disso indica proxy, VPN ou TOR
TENTATIVAS_FALHAS_ALTO = 2  # mais de 2 tentativas falhas nas últimas 24h
DISTANCIA_SUSPEITA_KM = 50  # transação a mais de 50 km do endereço habitual
VALOR_X_MEDIA_ALTO = 5  # valor acima de 5x a média dos últimos 30 dias
VALOR_X_MEDIA_MODERADO = 3  # referência para legítimas acima de 3x a média
DESLOCAMENTO_IMPOSSIVEL_MIN = 15  # transações em localidades diferentes em menos de 15 min

# ── Modelo ───────────────────────────────────────────────────────────────────
MODEL_PATH = "models/champion.joblib"
METRICS_PATH = "metrics/champion.json"

# ── Decisão ──────────────────────────────────────────────────────────────────
# Score >= LIMIAR_FRAUDE: classificada como FRAUDE.
# Ação sugerida ao analista (a decisão final é humana):
#   APROVAR abaixo de LIMIAR_FRAUDE; REVISAR de LIMIAR_FRAUDE até abaixo de LIMIAR_BLOQUEIO;
#   BLOQUEAR a partir de LIMIAR_BLOQUEIO.
LIMIAR_FRAUDE = 0.5
LIMIAR_BLOQUEIO = 0.8


def classificacao(score: float) -> str:
    """FRAUDE ou LEGITIMA, pelo limiar de classificação."""
    return "FRAUDE" if score >= LIMIAR_FRAUDE else "LEGITIMA"


def acao_sugerida(score: float) -> str:
    """Ação sugerida ao analista: APROVAR, REVISAR ou BLOQUEAR."""
    if score >= LIMIAR_BLOQUEIO:
        return "BLOQUEAR"
    if score >= LIMIAR_FRAUDE:
        return "REVISAR"
    return "APROVAR"
