"""
Treino do XGBoost champion.

A receita (split, hiperparâmetros e métricas) fica em `fit_champion`, usada por dois caminhos:
- `train_xgboost`: treina e registra o run no MLflow (`make train`);
- `export_champion`: treina e grava `models/champion_v3.joblib` + `metrics/champion.json`,
  sem MLflow — é o estágio `train` do pipeline DVC (`dvc repro`).

Com `data/processed/features.csv` gerado pelo pipeline, o modelo exportado é idêntico ao
registrado como `fraud-detector-champion` v3 no MLflow (run fe09a6fc…).
"""
import json
import logging
import os
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from dotenv import load_dotenv
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5001")
EXPERIMENT_NAME = "datathon-fraude"
ID_COLS = ["transaction_id", "customer_id"]
MODEL_PATH = "models/champion_v3.joblib"
METRICS_PATH = "metrics/champion.json"


def fit_champion(df: pd.DataFrame) -> tuple[XGBClassifier, dict, dict]:
    """
    Treina o champion com a receita fixa do projeto.

    Returns:
        (modelo, parâmetros, métricas no conjunto de teste)
    """
    X = df.drop(columns=ID_COLS + ["is_fraud"])
    y = df["is_fraud"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    params = {
        "n_estimators": 300,
        "max_depth": 6,
        "learning_rate": 0.1,
        "scale_pos_weight": int((y == 0).sum() / (y == 1).sum()),
        "random_state": 42,
        "eval_metric": "auc",
    }

    model = XGBClassifier(**params)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        # AUC é calculada sobre a probabilidade; sobre a predição 0/1 ela fica subestimada
        "auc": float(roc_auc_score(y_test, y_prob)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "n_features": int(X_train.shape[1]),
        "n_samples_train": int(X_train.shape[0]),
        "n_samples_test": int(X_test.shape[0]),
    }
    return model, params, metrics


def export_champion(
    features_path: str = "data/processed/features.csv",
    model_path: str = MODEL_PATH,
    metrics_path: str = METRICS_PATH,
) -> dict:
    """Treina o champion e grava modelo e métricas em disco (sem MLflow)."""
    df = pd.read_csv(features_path)
    model, _params, metrics = fit_champion(df)

    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)

    Path(metrics_path).parent.mkdir(parents=True, exist_ok=True)
    rounded = {k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()}
    Path(metrics_path).write_text(json.dumps(rounded, indent=2) + "\n")

    logger.info("Champion exportado em %s — AUC: %.4f | Recall: %.4f | F1: %.4f",
                model_path, metrics["auc"], metrics["recall"], metrics["f1"])
    return rounded


def train_xgboost(df: pd.DataFrame) -> str:
    """Treina o champion e registra o run no MLflow."""
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    model, params, metrics = fit_champion(df)

    with mlflow.start_run(run_name="xgboost-champion-v2") as run:
        mlflow.log_params(params)
        mlflow.log_param("n_features", metrics["n_features"])
        mlflow.log_param("n_samples_train", metrics["n_samples_train"])
        mlflow.log_param("dataset_version", "enriched-v2")
        mlflow.set_tag("model_name", "xgboost-fraud-detector")
        mlflow.set_tag("model_version", "2.0.0")
        mlflow.set_tag("model_type", "classification")
        mlflow.set_tag("owner", "datathon-6mlet")
        mlflow.set_tag("risk_level", "high")
        mlflow.set_tag("fairness_checked", "true")  # analisada post-hoc — ver docs/MODEL_CARD.md seção 5
        mlflow.set_tag("phase", "datathon-fase05")
        mlflow.set_tag("dataset", "enriched-v2")

        mlflow.log_metrics({k: metrics[k] for k in ("auc", "precision", "recall", "f1")})
        # MLflow 3.18 serializa sklearn via skops, que exige declarar os tipos confiáveis.
        mlflow.sklearn.log_model(
            model,
            name="model",
            skops_trusted_types=["xgboost.core.Booster", "xgboost.sklearn.XGBClassifier"],
        )
        logger.info("XGBoost — AUC: %.4f | Recall: %.4f | F1: %.4f",
                    metrics["auc"], metrics["recall"], metrics["f1"])
        return run.info.run_id


if __name__ == "__main__":
    import sys

    if "--export" in sys.argv:
        export_champion()
    else:
        df = pd.read_csv("data/processed/features.csv")
        run_id = train_xgboost(df)
        print(f"\nTreino concluído! Run ID: {run_id}")
        print(f"Visualize em: {MLFLOW_URI}")
