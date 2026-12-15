"""
Schemas de validação dos parâmetros das tools do agente (OWASP LLM05 e LLM06).

Toda tool recebe uma string gerada pelo LLM, que pode ter sido manipulada
pelo usuário. Antes de qualquer lookup, o input passa por um schema Pydantic:
- transaction_id: formato TXN_ + 6 dígitos (bloqueia path traversal e injeção);
- model_name: apenas os modelos da allowlist;
- query: não vazia e com tamanho limitado.
Campos extras em payloads JSON (ex.: force_score, override) são descartados.
"""
from __future__ import annotations

import json
import re

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

TRANSACTION_ID_RE = re.compile(r"^TXN_\d{6}$")
ALLOWED_MODELS = ("fraud-detector-champion", "fraud-detector-challenger")
DEFAULT_MODEL = "fraud-detector-champion"
MAX_QUERY_CHARS = 500


def parse_tool_input(input_str: str, key: str) -> str:
    """
    Aceita texto puro ou JSON vindo do LLM. Em JSON, extrai só `key`
    e ignora os demais campos.
    """
    text = (input_str or "").strip()
    if text.startswith("{"):
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            return text
        if isinstance(payload, dict):
            return str(payload.get(key, "")).strip()
    return text.strip("'\"` ")


class TransactionIdInput(BaseModel):
    model_config = ConfigDict(extra="ignore")
    transaction_id: str

    @field_validator("transaction_id", mode="before")
    @classmethod
    def normalize(cls, v: object) -> str:
        value = str(v).strip().upper()
        # "5523" ou "TXN5523" -> "TXN_005523"
        digits = re.fullmatch(r"(?:TXN_?)?(\d{1,6})", value)
        if digits:
            value = f"TXN_{int(digits.group(1)):06d}"
        if not TRANSACTION_ID_RE.fullmatch(value):
            raise ValueError("transaction_id deve ter o formato TXN_ seguido de 6 dígitos")
        return value


class ModelNameInput(BaseModel):
    model_config = ConfigDict(extra="ignore")
    model_name: str = DEFAULT_MODEL

    @field_validator("model_name", mode="before")
    @classmethod
    def allowlist(cls, v: object) -> str:
        value = str(v or "").strip().lower() or DEFAULT_MODEL
        if value not in ALLOWED_MODELS:
            raise ValueError(f"modelo deve ser um de: {', '.join(ALLOWED_MODELS)}")
        return value


class QueryInput(BaseModel):
    model_config = ConfigDict(extra="ignore")
    query: str

    @field_validator("query", mode="before")
    @classmethod
    def bounded(cls, v: object) -> str:
        value = str(v).strip()
        if not value:
            raise ValueError("consulta vazia")
        if len(value) > MAX_QUERY_CHARS:
            raise ValueError(f"consulta excede {MAX_QUERY_CHARS} caracteres")
        return value


def validation_message(err: ValidationError) -> str:
    return "Parâmetro inválido: " + "; ".join(e["msg"].removeprefix("Value error, ") for e in err.errors())
