"""Conteúdo da knowledge base indexada no RAG (data/knowledge_base/knowledge_base.json)."""

import json
import re
from pathlib import Path

KB_PATH = Path(__file__).resolve().parents[1] / "data" / "knowledge_base" / "knowledge_base.json"


def _documentos() -> list[dict]:
    return json.loads(KB_PATH.read_text(encoding="utf-8"))


def test_kb_tem_ids_unicos_e_texto():
    docs = _documentos()
    ids = [d["id"] for d in docs]
    assert len(ids) == len(set(ids))
    assert all(d["text"].strip() for d in docs)


def test_kb_nao_manda_bloquear_imediatamente():
    # O agente repetia "bloquear imediatamente" porque a KB dizia isso. O bloqueio é uma
    # recomendação ao analista, que valida antes de executar.
    for doc in _documentos():
        assert not re.search(r"bloque\w*[^.]*imediat|imediat\w*[^.]*bloque", doc["text"], re.IGNORECASE), doc["id"]


def test_kb_protocolo_de_decisao_coincide_com_a_tool():
    # Os mesmos limiares de src/agent/tools.py: FRAUDE a partir de 0.5; BLOQUEAR a partir de 0.8.
    protocolo = next(d["text"] for d in _documentos() if d["id"] == "kb_003")
    assert "abaixo de 0.5: Aprovar" in protocolo
    assert "a partir de 0.8: Bloquear" in protocolo
