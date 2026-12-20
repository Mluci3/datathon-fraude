"""
Feature engineering atualizado — schema moderno com device, IP e velocity temporal.
"""
import logging

import pandas as pd
import pandera.pandas as pa
from pandera.pandas import Column, DataFrameSchema

from src.contracts import (
    FEATURE_COLS,
    HORAS_NOTURNAS,
    ID_COLS,
    TARGET_COL,
    URGENTE_MAX_MIN,
    VELOCITY_1H_ALTA,
)

logger = logging.getLogger(__name__)

INPUT_SCHEMA = DataFrameSchema({
    "transaction_id": Column(str),
    "customer_id": Column(str),
    "amount": Column(float, pa.Check.gt(0)),
    "hour": Column(int, pa.Check.in_range(0, 23)),
    "day_of_week": Column(int, pa.Check.in_range(0, 6)),
    "merchant_category": Column(str),
    "channel": Column(str),
    "card_type": Column(str),
    "distance_from_home": Column(float, pa.Check.ge(0)),
    "account_balance": Column(float, pa.Check.ge(0)),
    "velocity_1h": Column(int, pa.Check.ge(0)),
    "velocity_24h": Column(int, pa.Check.ge(0)),
    "avg_amount_30d": Column(float, pa.Check.gt(0)),
    "is_new_device": Column(int, pa.Check.isin([0, 1])),
    "time_since_last_txn_min": Column(int, pa.Check.ge(0)),
    "failed_txns_last_24h": Column(int, pa.Check.ge(0)),
    "ip_risk_score": Column(float, pa.Check.in_range(0, 1)),
    "is_fraud": Column(int, pa.Check.isin([0, 1])),
})

CATEGORY_MAP = {
    "alimentacao": 0, "transporte": 1, "saude": 2,
    "educacao": 3, "varejo": 4, "entretenimento": 5,
}
CHANNEL_MAP = {"presencial": 0, "online": 1, "app": 2}
CARD_MAP = {"debito": 0, "credito": 1}

# Colunas de saída: IDs, as features do modelo (contrato) e o rótulo.
OUTPUT_COLS = ID_COLS + FEATURE_COLS + [TARGET_COL]


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aplica feature engineering nos dados brutos.

    Args:
        df: DataFrame com transações brutas.

    Returns:
        DataFrame com features + IDs preservados.
    """
    logger.info("Validando schema de entrada...")
    INPUT_SCHEMA.validate(df)

    logger.info("Calculando features...")
    result = df.copy()

    # features derivadas existentes
    result["amount_ratio"] = (result["amount"] / result["avg_amount_30d"]).round(4)
    result["is_night"] = result["hour"].isin(HORAS_NOTURNAS).astype(int)
    result["high_velocity"] = (result["velocity_1h"] > VELOCITY_1H_ALTA).astype(int)
    result["is_online"] = result["channel"].map(CHANNEL_MAP).apply(lambda x: 1 if x == 1 else 0)
    result["is_credit"] = result["card_type"].map(CARD_MAP)
    result["merchant_category_encoded"] = result["merchant_category"].map(CATEGORY_MAP)

    # nova feature — transação urgente: device novo + pouco tempo desde última
    result["is_urgent"] = (
        (result["is_new_device"] == 1) &
        (result["time_since_last_txn_min"] < URGENTE_MAX_MIN)
    ).astype(int)

    result = result[OUTPUT_COLS]

    logger.info("Features: %d colunas, %d linhas.", len(result.columns), len(result))
    return result


def save_features(df: pd.DataFrame, path: str = "data/processed/features.csv") -> None:
    """Salva as features processadas."""
    from pathlib import Path
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info("Features salvas em: %s", output_path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    raw = pd.read_csv("data/raw/transactions.csv")
    features = compute_features(raw)
    save_features(features)

    print("\n--- Features Geradas ---")
    print(f"Shape: {features.shape}")
    print("\nCorrelação com is_fraud:")
    numeric = features.drop(columns=ID_COLS)
    print(numeric.corr()["is_fraud"].sort_values(ascending=False).round(3))