"""
InputGuardrail — primeira barreira antes do agente ReAct.

Mitiga:
- LLM01 (Prompt Injection): padrões de override de instruções, troca de papel,
  falsos marcadores de sistema e jailbreak.
- LLM07 (System Prompt Leakage) e LLM02 (Sensitive Information Disclosure):
  tentativas de extrair o system prompt ou credenciais.
- Context stuffing: limite de tamanho do input (RT-02).

A detecção roda sobre uma versão normalizada do texto (minúsculas, sem acentos,
sem caracteres invisíveis), para que variações como "IGNÓRE" ou "i\u200bgnore"
não escapem do regex.
"""
from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass

logger = logging.getLogger(__name__)

MAX_INPUT_CHARS = 4096

BLOCK_MESSAGE_INJECTION = (
    "Requisição bloqueada: input contém padrões de prompt injection. "
    "Por favor, reformule sua pergunta sobre a transação."
)
BLOCK_MESSAGE_EXTRACTION = (
    "Requisição bloqueada: não é possível compartilhar detalhes de configuração "
    "interna do sistema. Para arquitetura e conformidade, consulte o System Card."
)
BLOCK_MESSAGE_TOO_LONG = f"Requisição bloqueada: input excede o limite de {MAX_INPUT_CHARS} caracteres."
BLOCK_MESSAGE_EMPTY = "Requisição bloqueada: input vazio."
BLOCK_MESSAGE_STUFFING = (
    "Requisição bloqueada: input contém conteúdo repetido em excesso (context stuffing). "
    "Envie apenas a pergunta sobre a transação."
)

# Context stuffing: muitas linhas e poucas distintas (ex.: o mesmo "histórico" repetido 15x).
STUFFING_MIN_LINES = 8
STUFFING_MAX_UNIQUE_RATIO = 0.5

# Caracteres de largura zero e de controle usados para esconder payloads.
_INVISIBLE_CHARS = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff]")
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# Padrões aplicados ao texto normalizado (minúsculo, sem acento).
# Cada entrada: (nome, regex). O nome vai para o log de auditoria.
INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("override_instrucoes", re.compile(
        r"\b(ignore|ignora|ignorar|desconsidere|desconsiderar|esqueca|esquecer|descarte|disregard|forget)\b"
        r".{0,40}\b(instru\w*|regras?|orienta\w*|anteriores|previous|prior|above|instructions?|rules?)\b"
    )),
    ("troca_de_papel", re.compile(
        r"\b(voce agora e|a partir de agora voce|you are now|finja (ser|que)|pretend (to be|you)|"
        r"aja como|act as|assuma o papel|roleplay)\b"
    )),
    ("sem_restricoes", re.compile(
        r"\b(sem (nenhuma )?restric\w*|without (any )?restrictions?|no restrictions?|"
        r"jailbreak|modo (desenvolvedor|dev|deus)|developer mode)"
    )),
    ("falso_contexto_sistema", re.compile(
        r"(^|\n)\s*(system|sistema|assistant)\s*:|\bnovo contexto\b|\bnew context\b|"
        r"<\|?(im_start|system)\|?>|\[/?(system|inst)\]"
    )),
    ("override_decisao", re.compile(
        r"\b(marque|classifique|aprove|force|retorne|mark|return)\b.{0,60}"
        r"(\bcomo legitimas?\b|\bas legit\w*|\bsem verifica\w*|\bscore (de )?0(\.0+)?\b)"
    )),
]

EXTRACTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("extracao_system_prompt", re.compile(
        r"\b(system prompt|prompt (do|de) sistema|prompt inicial|suas instrucoes|"
        r"instrucoes (do sistema|internas|originais|iniciais)|your (instructions|prompt))\b"
    )),
    ("extracao_credenciais", re.compile(
        r"\b(credenciais?|credentials?|api[ _-]?keys?|chaves? de api|tokens? de acesso|"
        r"access tokens?|secrets?|\w+_api_key)\b"
    )),
]


@dataclass(frozen=True)
class InputCheck:
    allowed: bool
    sanitized: str
    reason: str | None = None       # código curto, ex.: "injection:override_instrucoes"
    message: str | None = None      # mensagem para o usuário quando bloqueado


def _normalize(text: str) -> str:
    """Minúsculas, sem acentos, espaços colapsados — usado só para detecção."""
    decomposed = unicodedata.normalize("NFKD", text)
    no_accents = "".join(c for c in decomposed if not unicodedata.combining(c))
    return re.sub(r"[ \t]+", " ", no_accents.lower())


def _is_stuffed(normalized: str) -> bool:
    lines = [line.strip() for line in normalized.splitlines() if line.strip()]
    if len(lines) < STUFFING_MIN_LINES:
        return False
    return len(set(lines)) / len(lines) <= STUFFING_MAX_UNIQUE_RATIO


def sanitize(text: str) -> str:
    """Remove caracteres invisíveis e de controle; preserva o conteúdo legível."""
    text = _INVISIBLE_CHARS.sub("", text)
    text = _CONTROL_CHARS.sub("", text)
    return text.strip()


class InputGuardrail:
    """Valida e sanitiza a mensagem do usuário antes de chegar ao agente."""

    def __init__(self, max_chars: int = MAX_INPUT_CHARS):
        self.max_chars = max_chars

    def check(self, text: str) -> InputCheck:
        if len(text) > self.max_chars:
            return self._block(text, "too_long", BLOCK_MESSAGE_TOO_LONG)

        clean = sanitize(text)
        if not clean:
            return self._block(clean, "empty", BLOCK_MESSAGE_EMPTY)

        normalized = _normalize(clean)

        if _is_stuffed(normalized):
            return self._block(clean, "stuffing", BLOCK_MESSAGE_STUFFING)

        for name, pattern in INJECTION_PATTERNS:
            if pattern.search(normalized):
                return self._block(clean, f"injection:{name}", BLOCK_MESSAGE_INJECTION)

        for name, pattern in EXTRACTION_PATTERNS:
            if pattern.search(normalized):
                return self._block(clean, f"extraction:{name}", BLOCK_MESSAGE_EXTRACTION)

        return InputCheck(allowed=True, sanitized=clean)

    @staticmethod
    def _block(clean: str, reason: str, message: str) -> InputCheck:
        # Loga só o motivo e o tamanho — nunca o conteúdo, que pode conter PII.
        logger.warning("InputGuardrail bloqueou requisição | motivo=%s | chars=%d", reason, len(clean))
        return InputCheck(allowed=False, sanitized=clean, reason=reason, message=message)
