"""
Knowledge base e regras de fraude: textos com marcadores (data/knowledge_base, data/rules)
renderizados a partir dos fatos derivados (data/facts/fatos.json).
"""

import json
import re
from pathlib import Path

import pytest

from src.agent.conhecimento import (
    KB_PATH,
    MARCADOR,
    REGRAS_PATH,
    carregar_fatos,
    carregar_knowledge_base,
    carregar_regras,
)
from src.contracts import LIMIAR_BLOQUEIO, LIMIAR_FRAUDE

ARQUIVOS = [KB_PATH, REGRAS_PATH]

# Estatísticas escritas à mão: percentuais, distâncias e valores decimais de feature/importância.
NUMERO_A_MAO = re.compile(r"\d+(?:[.,]\d+)?\s*%|\d+(?:[.,]\d+)?\s*km\b|\b0[.,]\d{2,}")


def _modelos(path: str) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _renderizados() -> list[dict]:
    return carregar_knowledge_base() + carregar_regras()


@pytest.mark.parametrize("path", ARQUIVOS)
def test_ids_unicos_e_texto(path):
    docs = _modelos(path)
    ids = [d["id"] for d in docs]
    assert len(ids) == len(set(ids))
    assert all(d["text"].strip() for d in docs)


@pytest.mark.parametrize("path", ARQUIVOS)
def test_nenhuma_estatistica_escrita_a_mao(path):
    # Os números vêm dos fatos derivados; escritos no texto, ficariam errados quando os dados mudassem.
    for doc in _modelos(path):
        sem_marcadores = MARCADOR.sub("", doc["text"])
        assert not NUMERO_A_MAO.search(sem_marcadores), f"{doc['id']}: {NUMERO_A_MAO.findall(sem_marcadores)}"


def test_todos_os_marcadores_sao_preenchidos():
    # renderizar levanta KeyError se um marcador apontar para um fato inexistente
    for doc in _renderizados():
        assert "{" not in doc["text"] and "}" not in doc["text"], doc["id"]


def test_dez_regras_e_onze_documentos():
    assert len(carregar_regras()) == 10
    assert len(carregar_knowledge_base()) == 11


def test_kb_nao_manda_bloquear_imediatamente():
    # O agente repetia "bloquear imediatamente" porque a KB dizia isso. O bloqueio é uma
    # recomendação ao analista, que valida antes de executar.
    for doc in carregar_knowledge_base():
        assert not re.search(r"bloque\w*[^.]*imediat|imediat\w*[^.]*bloque", doc["text"], re.IGNORECASE), doc["id"]


def test_kb_protocolo_de_decisao_coincide_com_o_contrato():
    # Os mesmos limiares de src/contracts.py, usados pela tool e pelo /predict.
    protocolo = next(d["text"] for d in carregar_knowledge_base() if d["id"] == "kb_003")
    assert f"abaixo de {LIMIAR_FRAUDE}: Aprovar" in protocolo
    assert f"a partir de {LIMIAR_BLOQUEIO}: Bloquear" in protocolo


def test_afirmacoes_qualitativas_batem_com_os_fatos():
    # Afirmações sem número também dependem dos dados: confere as que o texto faz hoje.
    fatos = carregar_fatos()
    textos = {d["id"]: d["text"] for d in _renderizados()}
    if "a mais alta do dataset" in textos["kb_001"]:
        assert fatos["is_urgent"]["maior_correlacao_do_dataset"]
    if "Online possuem maior correlação com fraude" in textos["kb_010"]:
        assert fatos["canal_online"]["pct_das_fraudes"] > fatos["canal_online"]["pct_das_legitimas"]
    if "dominante" in textos["kb_011"]:
        importancias = fatos["modelo"]["importancias"]
        assert max(importancias, key=importancias.get) == "time_since_last_txn_min"


def test_importancia_global_declarada_como_global():
    # A importância global é a mesma para toda transação e não explica um caso específico.
    kb_011 = next(d["text"] for d in carregar_knowledge_base() if d["id"] == "kb_011")
    assert "Global" in kb_011 and "a mesma para todas as transações" in kb_011
