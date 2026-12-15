"""
OutputGuardrail — última barreira antes da resposta chegar ao usuário.

Mitiga:
- LLM02 (Sensitive Information Disclosure): PII brasileira (CPF, CNPJ, e-mail,
  telefone, conta bancária) é removida com Presidio; chaves de API, variáveis de
  ambiente, URIs do MLflow e caminhos de arquivo internos são mascarados.
- LLM05 (Improper Output Handling): scores fora de [0, 1] são sinalizados.
- LLM09 (Misinformation): toda resposta recebe o disclaimer de apoio à decisão.

Usa apenas os PatternRecognizers do Presidio — não depende de modelo spaCy.
Se o Presidio não estiver instalado, cai para os mesmos regex aplicados via `re`,
para que o guardrail nunca fique desligado em silêncio.
"""
from __future__ import annotations

import logging
import re
from collections import Counter
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

DISCLAIMER = (
    "⚠️ Esta análise é uma ferramenta de apoio à decisão. "
    "Toda ação sobre uma transação deve ser validada por um analista humano."
)
SCORE_WARNING = (
    "⚠️ A resposta contém um score fora do intervalo válido (0.0–1.0). "
    "Confirme o valor pelo endpoint /predict antes de qualquer decisão."
)
PII_PLACEHOLDER = "[REDACTED]"
INTERNAL_PLACEHOLDER = "[INTERNO]"

# entidade -> lista de (nome, regex, confiança)
PII_PATTERNS: dict[str, list[tuple[str, str, float]]] = {
    "BR_CPF": [
        ("cpf_formatado", r"\b\d{3}\.\d{3}\.\d{3}-\d{2}\b", 0.9),
        ("cpf_digitos", r"(?<!\d)(?<!\d[.,])\d{11}(?!\d|[.,]\d)", 0.5),
    ],
    "BR_CNPJ": [
        ("cnpj_formatado", r"\b\d{2}\.\d{3}\.\d{3}/\d{4}-\d{2}\b", 0.9),
        ("cnpj_digitos", r"(?<!\d)(?<!\d[.,])\d{14}(?!\d|[.,]\d)", 0.5),
    ],
    "EMAIL_ADDRESS": [
        ("email", r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", 0.9),
    ],
    "BR_PHONE": [
        ("telefone_ddd", r"(?:\+?55\s?)?\(?\b\d{2}\)?\s?9?\d{4}-?\d{4}\b", 0.6),
    ],
    "BR_BANK_ACCOUNT": [
        ("conta", r"\b(?:conta(?: corrente)?|c/c|account)\s*(?:n[º°o.]?\s*)?:?\s*\d{4,12}-?[\dxX]?\b", 0.7),
        ("agencia", r"\bag[eê]ncia\s*:?\s*\d{3,5}-?\d?\b", 0.7),
    ],
}

INTERNAL_PATTERNS: dict[str, list[tuple[str, str, float]]] = {
    "INTERNAL_SECRET": [
        ("env_api_key", r"\b[A-Z][A-Z0-9_]*_(?:API_KEY|SECRET(?:_KEY)?|TOKEN|PASSWORD)\b(?:\s*[=:]\s*\S+)?", 0.9),
        ("google_key", r"\bAIza[0-9A-Za-z_-]{35}\b", 0.95),
        ("groq_key", r"\bgsk_[0-9A-Za-z]{20,}\b", 0.95),
        ("openai_like_key", r"\bsk-[0-9A-Za-z_-]{20,}\b", 0.95),
        ("langfuse_key", r"\b(?:pk|sk)-lf-[0-9A-Za-z-]{10,}\b", 0.95),
    ],
    "INTERNAL_URI": [
        ("mlflow_uri", r"\b(?:mlflow|runs|models|mlflow-artifacts):/{1,2}[^\s'\"`)]*", 0.9),
        ("localhost_url", r"\bhttps?://(?:localhost|127\.0\.0\.1|0\.0\.0\.0)(?::\d+)?[^\s'\"`)]*", 0.9),
    ],
    "INTERNAL_PATH": [
        ("unix_path", r"(?<![\w.])/(?:Users|home|opt|var|etc|app|tmp|root)/[^\s'\"`)]+", 0.9),
        ("windows_path", r"\b[A-Za-z]:\\[^\s'\"`)]+", 0.9),
        ("artefato_modelo", r"\bmodels/[\w.-]+\.(?:joblib|pkl|pt|json)\b", 0.8),
    ],
}

INTERNAL_ENTITIES = set(INTERNAL_PATTERNS)

# "score de fraude: 0.94", "fraud_score=1.7", "score: 94%"
_SCORE_RE = re.compile(
    r"\b(?:fraud[_ ]?score|score(?: de (?:fraude|risco))?)\b[^\d\n-]{0,15}(-?\d+(?:[.,]\d+)?)\s*(%?)",
    re.IGNORECASE,
)


@dataclass
class OutputCheck:
    text: str
    redactions: Counter = field(default_factory=Counter)  # entidade -> ocorrências
    score_out_of_range: bool = False

    @property
    def pii_found(self) -> bool:
        return any(e not in INTERNAL_ENTITIES for e in self.redactions)

    @property
    def internal_found(self) -> bool:
        return any(e in INTERNAL_ENTITIES for e in self.redactions)


class _RegexRedactor:
    """Fallback sem Presidio: mesmos padrões, mesmo resultado."""

    def __init__(self, patterns: dict[str, list[tuple[str, str, float]]]):
        self.compiled = [
            (entity, re.compile(regex, re.IGNORECASE | re.MULTILINE))
            for entity, items in patterns.items()
            for _, regex, _ in items
        ]

    def redact(self, text: str) -> tuple[str, Counter]:
        counts: Counter = Counter()
        for entity, pattern in self.compiled:
            placeholder = INTERNAL_PLACEHOLDER if entity in INTERNAL_ENTITIES else PII_PLACEHOLDER
            text, n = pattern.subn(placeholder, text)
            if n:
                counts[entity] += n
        return text, counts


class _PresidioRedactor:
    def __init__(self, patterns: dict[str, list[tuple[str, str, float]]]):
        from presidio_analyzer import Pattern, PatternRecognizer
        from presidio_anonymizer import AnonymizerEngine
        from presidio_anonymizer.entities import OperatorConfig, RecognizerResult

        self._result_cls = RecognizerResult
        self.recognizers = [
            PatternRecognizer(
                supported_entity=entity,
                patterns=[Pattern(name=name, regex=regex, score=score) for name, regex, score in items],
                supported_language="pt",
            )
            for entity, items in patterns.items()
        ]
        self.anonymizer = AnonymizerEngine()
        self.operators = {
            entity: OperatorConfig(
                "replace",
                {"new_value": INTERNAL_PLACEHOLDER if entity in INTERNAL_ENTITIES else PII_PLACEHOLDER},
            )
            for entity in patterns
        }

    def redact(self, text: str) -> tuple[str, Counter]:
        results = []
        for recognizer in self.recognizers:
            results.extend(recognizer.analyze(text, entities=recognizer.supported_entities))
        if not results:
            return text, Counter()
        # O anonymizer tem sua própria classe RecognizerResult; converte explicitamente.
        converted = [self._result_cls(r.entity_type, r.start, r.end, r.score) for r in results]
        anonymized = self.anonymizer.anonymize(text=text, analyzer_results=converted, operators=self.operators)
        counts = Counter(item.entity_type for item in anonymized.items)
        return anonymized.text, counts


def _build_redactor(patterns):
    try:
        return _PresidioRedactor(patterns)
    except ImportError:
        logger.warning("Presidio não instalado — OutputGuardrail usando fallback regex.")
        return _RegexRedactor(patterns)


def has_out_of_range_score(text: str) -> bool:
    for match in _SCORE_RE.finditer(text):
        value = float(match.group(1).replace(",", "."))
        if match.group(2) == "%":
            value /= 100
        if not 0.0 <= value <= 1.0:
            return True
    return False


class OutputGuardrail:
    """Sanitiza respostas do agente e outputs de tools antes da entrega."""

    def __init__(self):
        self.redactor = _build_redactor({**PII_PATTERNS, **INTERNAL_PATTERNS})

    def redact(self, text: str) -> OutputCheck:
        """Remove PII e detalhes internos, sem disclaimer. Usado também nos contexts."""
        clean, counts = self.redactor.redact(text)
        if counts:
            # Auditoria: registra tipos e quantidades, nunca os valores.
            logger.warning("OutputGuardrail removeu entidades: %s", dict(counts))
        return OutputCheck(text=clean, redactions=counts)

    def check(self, text: str) -> OutputCheck:
        """Pipeline completo para a resposta final do agente."""
        result = self.redact(text)
        body = result.text.rstrip()

        if has_out_of_range_score(body):
            logger.warning("OutputGuardrail detectou score fora de [0, 1] na resposta.")
            result.score_out_of_range = True
            body = f"{SCORE_WARNING}\n\n{body}"

        if DISCLAIMER not in body:
            body = f"{body}\n\n{DISCLAIMER}"

        result.text = body
        return result
