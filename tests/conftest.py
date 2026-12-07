"""Configuração compartilhada dos testes."""
import os

# No macOS, torch e xgboost trazem runtimes OpenMP diferentes: com torch já
# importado, o fit do XGBoost multi-thread termina em segfault. Uma thread
# evita o conflito. Precisa ser definido antes de qualquer import dessas libs.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, ".")


@pytest.fixture
def mlflow_uri(tmp_path, monkeypatch):
    """MLflow em SQLite temporário, isolado do servidor em localhost:5001."""
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    # Artefatos dentro do tmp_path, não em ./mlruns do projeto.
    monkeypatch.chdir(tmp_path)
    return uri


@pytest.fixture(scope="session")
def raw_transactions() -> pd.DataFrame:
    """Transações sintéticas pequenas, geradas pelo próprio gerador do projeto."""
    from src.data.synthetic_generator import generate_transactions

    np.random.seed(0)
    return generate_transactions(n=400)


@pytest.fixture(scope="session")
def features_df(raw_transactions) -> pd.DataFrame:
    from src.features.feature_engineering import compute_features

    return compute_features(raw_transactions)
