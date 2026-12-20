"""Contratos do sistema (src/contracts.py): fonte única de features, limiares e caminhos."""

import os

import joblib
import pytest

from src import contracts
from src.contracts import (
    FEATURE_COLS,
    ID_COLS,
    LIMIAR_BLOQUEIO,
    LIMIAR_FRAUDE,
    MODEL_PATH,
    TARGET_COL,
    acao_sugerida,
    classificacao,
)


@pytest.mark.parametrize(
    "score, classe, acao",
    [
        (0.0, "LEGITIMA", "APROVAR"),
        (0.4999, "LEGITIMA", "APROVAR"),
        (0.5, "FRAUDE", "REVISAR"),
        (0.7999, "FRAUDE", "REVISAR"),
        (0.8, "FRAUDE", "BLOQUEAR"),
        (1.0, "FRAUDE", "BLOQUEAR"),
    ],
)
def test_limiares_nas_bordas(score, classe, acao):
    assert classificacao(score) == classe
    assert acao_sugerida(score) == acao


def test_limiares_ordenados():
    assert 0 < LIMIAR_FRAUDE < LIMIAR_BLOQUEIO <= 1


def test_features_sem_ids_nem_rotulo():
    assert len(FEATURE_COLS) == len(set(FEATURE_COLS))
    assert not set(FEATURE_COLS) & set(ID_COLS + [TARGET_COL])


def test_todos_os_modulos_usam_o_contrato():
    # Antes, a lista de features estava copiada em quatro módulos.
    from src.agent import tools
    from src.features import feature_engineering
    from src.models import explainer

    assert tools.FEATURE_COLS is contracts.FEATURE_COLS
    assert explainer.FEATURE_COLS is contracts.FEATURE_COLS
    assert feature_engineering.OUTPUT_COLS == ID_COLS + FEATURE_COLS + [TARGET_COL]


def test_features_geradas_seguem_o_contrato(features_df):
    assert list(features_df.columns) == ID_COLS + FEATURE_COLS + [TARGET_COL]


@pytest.mark.skipif(not os.path.exists(MODEL_PATH), reason="modelo não gerado (rode `dvc repro`)")
def test_modelo_treinado_com_as_features_do_contrato():
    modelo = joblib.load(MODEL_PATH)
    assert list(modelo.feature_names_in_) == FEATURE_COLS
