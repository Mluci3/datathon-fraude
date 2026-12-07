"""Testes do monitoramento de drift (PSI + Evidently)."""
import numpy as np
import pandas as pd
import pytest

from src.monitoring import drift
from src.monitoring.drift import PSI_RETRAIN, calculate_psi, load_data, run_drift_detection


def test_psi_zero_para_distribuicoes_identicas():
    serie = pd.Series(np.random.default_rng(0).normal(size=2000))
    assert calculate_psi(serie, serie) == 0.0


def test_psi_alto_para_distribuicao_deslocada():
    rng = np.random.default_rng(0)
    ref = pd.Series(rng.normal(0, 1, 2000))
    cur = pd.Series(rng.normal(2, 1, 2000))
    assert calculate_psi(ref, cur) > PSI_RETRAIN


def test_psi_feature_binaria_usa_proporcao():
    ref = pd.Series([0] * 90 + [1] * 10)
    igual = pd.Series([0] * 90 + [1] * 10)
    diferente = pd.Series([0] * 50 + [1] * 50)
    assert calculate_psi(ref, igual) == 0.0
    assert calculate_psi(ref, diferente) > 0.1


def test_load_data_divide_sem_sobreposicao(tmp_path, features_df):
    caminho = tmp_path / "features.csv"
    features_df.to_csv(caminho, index=False)

    ref, cur = load_data(str(caminho), reference_frac=0.7)

    assert len(ref) + len(cur) == len(features_df)
    assert len(ref) == round(len(features_df) * 0.7)
    assert set(ref.columns) <= set(drift.MONITORED_FEATURES)


@pytest.fixture
def features_csv(tmp_path, features_df):
    caminho = tmp_path / "features.csv"
    features_df.to_csv(caminho, index=False)
    return caminho


def test_run_drift_detection_sem_mlflow(tmp_path, features_csv):
    resultado = run_drift_detection(str(features_csv), output_dir=str(tmp_path / "out"), log_to_mlflow=False)

    assert resultado["reference_size"] + resultado["current_size"] == 400
    assert 0.0 <= resultado["share_drifted_evidently"] <= 1.0
    assert set(resultado["psi_by_feature"]) <= set(drift.MONITORED_FEATURES)
    assert resultado["recommendation"].split()[0] in {"STABLE", "WARNING", "RETRAIN"}
    assert list((tmp_path / "out").glob("drift_report_*.html"))
    assert resultado["n_features_stable"] + resultado["n_features_warning"] + resultado["n_features_retrain_trigger"] == len(
        [v for v in resultado["psi_by_feature"].values() if v is not None]
    )


def test_run_drift_detection_loga_no_mlflow(tmp_path, features_csv, mlflow_uri, monkeypatch):
    import mlflow

    monkeypatch.setattr(drift, "MLFLOW_URI", mlflow_uri)
    run_drift_detection(str(features_csv), output_dir=str(tmp_path / "out"), log_to_mlflow=True)

    mlflow.set_tracking_uri(mlflow_uri)
    runs = mlflow.search_runs(experiment_names=["datathon-fraude"])
    assert len(runs) == 1
    assert "metrics.psi_max" in runs.columns


def test_mlflow_indisponivel_nao_interrompe(tmp_path, features_csv, monkeypatch):
    import mlflow

    def falha(*_args, **_kwargs):
        raise ConnectionError("MLflow fora do ar")

    monkeypatch.setattr(mlflow, "set_experiment", falha)
    resultado = run_drift_detection(str(features_csv), output_dir=str(tmp_path / "out"), log_to_mlflow=True)
    assert "psi_max" in resultado


def test_feature_com_erro_vira_none(tmp_path, features_csv, monkeypatch):
    original = drift.calculate_psi

    def falha_em_amount(ref, cur, bins=10):
        if ref.name == "amount":
            raise ValueError("erro simulado")
        return original(ref, cur, bins)

    monkeypatch.setattr(drift, "calculate_psi", falha_em_amount)
    resultado = run_drift_detection(str(features_csv), output_dir=str(tmp_path / "out"), log_to_mlflow=False)
    assert resultado["psi_by_feature"]["amount"] is None
