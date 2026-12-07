"""Testes do gerador sintético e do pipeline gerador → features."""
import pandas as pd

from src.data.synthetic_generator import (
    FRAUD_RATE,
    _hour_distribution,
    _hour_distribution_fraud,
    _random_timestamps,
    generate_transactions,
    save_transactions,
)
from src.features.feature_engineering import compute_features, save_features


def test_distribuicoes_de_hora_somam_um():
    for dist in (_hour_distribution(), _hour_distribution_fraud()):
        assert len(dist) == 24
        assert abs(sum(dist) - 1.0) < 1e-9


def test_fraude_concentrada_na_madrugada():
    fraude = _hour_distribution_fraud()
    legit = _hour_distribution()
    assert sum(fraude[0:6]) > 0.5
    assert sum(legit[0:6]) < sum(fraude[0:6])


def test_timestamps_formato_e_quantidade():
    ts = _random_timestamps(5, fraud=True)
    assert len(ts) == 5
    for t in ts:
        pd.to_datetime(t, format="%Y-%m-%d %H:%M:%S")


def test_gerador_respeita_tamanho_e_taxa_de_fraude(raw_transactions):
    assert len(raw_transactions) == 400
    assert raw_transactions["is_fraud"].sum() == int(400 * FRAUD_RATE)
    assert raw_transactions["transaction_id"].is_unique
    assert raw_transactions["transaction_id"].str.match(r"^TXN_\d{6}$").all()


def test_sinais_de_fraude_separam_as_classes():
    # Amostra maior para a comparação de médias ser estável.
    df = generate_transactions(n=2000)
    medias = df.groupby("is_fraud")[["ip_risk_score", "failed_txns_last_24h", "distance_from_home"]].mean()
    assert (medias.loc[1] > medias.loc[0]).all()
    tempo = df.groupby("is_fraud")["time_since_last_txn_min"].mean()
    assert tempo.loc[1] < tempo.loc[0]


def test_save_transactions_cria_diretorio(tmp_path, raw_transactions):
    destino = tmp_path / "raw" / "transactions.csv"
    save_transactions(raw_transactions.head(10), str(destino))
    assert destino.exists()
    assert len(pd.read_csv(destino)) == 10


def test_pipeline_gerador_para_features(features_df, raw_transactions):
    assert len(features_df) == len(raw_transactions)
    assert features_df.isna().sum().sum() == 0
    for col in ("amount_ratio", "is_night", "high_velocity", "merchant_category_encoded", "is_fraud"):
        assert col in features_df.columns


def test_save_features_roundtrip(tmp_path, features_df):
    destino = tmp_path / "processed" / "features.csv"
    save_features(features_df, str(destino))
    lido = pd.read_csv(destino)
    assert list(lido.columns) == list(features_df.columns)
    assert len(lido) == len(features_df)


def test_compute_features_mesmo_resultado_para_mesma_entrada(raw_transactions):
    a = compute_features(raw_transactions.head(50))
    b = compute_features(raw_transactions.head(50))
    pd.testing.assert_frame_equal(a, b)
