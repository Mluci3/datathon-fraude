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

# Horas consideradas noturnas pela feature `is_night` (22h às 6h).
# As regras de fraude falam em madrugada (0h às 6h); o alinhamento das duas definições
# muda o modelo e fica para o gerador v2.
HORAS_NOTURNAS = frozenset({22, 23, 0, 1, 2, 3, 4, 5, 6})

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
