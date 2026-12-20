"""
Knowledge base e regras de fraude renderizadas a partir dos fatos derivados.

Os textos em `data/knowledge_base/knowledge_base.json` e `data/rules/fraud_rules.json` não trazem
números escritos à mão: usam marcadores como `{madrugada.taxa_fraude|pct1}`, preenchidos com os
valores de `data/facts/fatos.json` (gerado pelo pipeline, ver `src/data/derived_facts.py`).
Quando os dados ou o modelo mudam, `dvc repro` recalcula os fatos e a próxima indexação do RAG
já sai com os números novos.

Formatos dos marcadores:
- pct0, pct1, pct2: proporção como percentual com vírgula decimal (0.3192 → "31,9%" com pct1)
- dec1, dec2, dec3, dec4: número com ponto decimal, como os valores de features (0.0417 com dec4)
- int: inteiro com separador de milhar (10000 → "10.000")
- sem formato: o valor como está
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

FATOS_PATH = "data/facts/fatos.json"
KB_PATH = "data/knowledge_base/knowledge_base.json"
REGRAS_PATH = "data/rules/fraud_rules.json"

MARCADOR = re.compile(r"\{([a-z0-9_]+(?:\.[a-z0-9_]+)+)(?:\|([a-z0-9]+))?\}")


def carregar_fatos(path: str = FATOS_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _valor(fatos: dict, chave: str) -> Any:
    atual: Any = fatos
    for parte in chave.split("."):
        if not isinstance(atual, dict) or parte not in atual:
            raise KeyError(f"Fato inexistente no marcador: {chave}")
        atual = atual[parte]
    return atual


def formatar(valor: Any, formato: str | None) -> str:
    if formato is None:
        return str(valor)
    if formato.startswith("pct"):
        casas = int(formato[3:])
        return f"{valor * 100:.{casas}f}".replace(".", ",") + "%"
    if formato.startswith("dec"):
        return f"{valor:.{int(formato[3:])}f}"
    if formato == "int":
        return f"{int(valor):,}".replace(",", ".")
    raise ValueError(f"Formato de marcador desconhecido: {formato}")


def renderizar(texto: str, fatos: dict) -> str:
    """Substitui cada marcador pelo valor formatado; erro se o fato não existir."""
    return MARCADOR.sub(lambda m: formatar(_valor(fatos, m.group(1)), m.group(2)), texto)


def _carregar_documentos(path: str, fatos: dict | None) -> list[dict]:
    documentos = json.loads(Path(path).read_text(encoding="utf-8"))
    fatos = carregar_fatos() if fatos is None else fatos
    return [{**doc, "text": renderizar(doc["text"], fatos)} for doc in documentos]


def carregar_knowledge_base(path: str = KB_PATH, fatos: dict | None = None) -> list[dict]:
    """Documentos da knowledge base com os números preenchidos a partir dos fatos."""
    return _carregar_documentos(path, fatos)


def carregar_regras(path: str = REGRAS_PATH, fatos: dict | None = None) -> list[dict]:
    """Regras de fraude com os números preenchidos a partir dos fatos."""
    return _carregar_documentos(path, fatos)
