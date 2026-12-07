"""
Controles de acesso da API: API key, rate limiting e configuração de CORS.

Configuração por variável de ambiente (lida a cada requisição, para facilitar testes):
- API_KEYS: chaves aceitas, separadas por vírgula. Sem chave configurada, a API recusa
  as requisições protegidas (fail closed), a menos que API_AUTH_DISABLED=true.
- API_AUTH_DISABLED: "true" desliga a autenticação — só para desenvolvimento local.
- RATE_LIMIT_PER_MINUTE: limite geral por cliente (padrão 60).
- CHAT_RATE_LIMIT_PER_MINUTE: limite do /chat, que chama o LLM (padrão 10).
- CORS_ORIGINS: origens permitidas, separadas por vírgula.

Limitação: o rate limiting fica em memória, por processo. Com vários workers ou réplicas,
cada um conta separado, e o contador zera quando o processo reinicia. Para produção,
o estado precisaria ir para um armazenamento compartilhado (ex.: Redis).
"""
import hashlib
import hmac
import logging
import os
import threading
import time
from collections import defaultdict, deque

from fastapi import Depends, HTTPException, Request
from fastapi.security import APIKeyHeader

logger = logging.getLogger(__name__)

# Declarado como esquema de segurança: aparece no botão "Authorize" do Swagger (/docs).
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

DEFAULT_CORS_ORIGINS = ["http://localhost:8000", "http://127.0.0.1:8000"]
WINDOW_SECONDS = 60.0


def _env_list(name: str) -> list[str]:
    return [item.strip() for item in os.getenv(name, "").split(",") if item.strip()]


def cors_origins() -> list[str]:
    return _env_list("CORS_ORIGINS") or DEFAULT_CORS_ORIGINS


def _auth_disabled() -> bool:
    return os.getenv("API_AUTH_DISABLED", "").lower() == "true"


def client_id(api_key: str | None, request: Request) -> str:
    """Identifica o cliente para o rate limiting sem guardar a chave em claro."""
    if api_key:
        return "key:" + hashlib.sha256(api_key.encode()).hexdigest()[:16]
    host = request.client.host if request.client else "desconhecido"
    return f"ip:{host}"


def require_api_key(x_api_key: str | None = Depends(api_key_header)) -> str | None:
    """Dependência FastAPI: valida o header X-API-Key."""
    if _auth_disabled():
        return x_api_key

    keys = _env_list("API_KEYS")
    if not keys:
        logger.error("API_KEYS não configurada: requisição recusada (fail closed).")
        raise HTTPException(status_code=503, detail="Autenticação não configurada no servidor.")

    if not x_api_key or not any(hmac.compare_digest(x_api_key, k) for k in keys):
        raise HTTPException(
            status_code=401,
            detail="API key ausente ou inválida.",
            headers={"WWW-Authenticate": "ApiKey"},
        )
    return x_api_key


class RateLimiter:
    """Janela deslizante de 60 s por cliente e por escopo."""

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._hits: dict[tuple[str, str], deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, client: str, scope: str, limit: int) -> None:
        now = self._clock()
        with self._lock:
            hits = self._hits[(client, scope)]
            while hits and now - hits[0] >= WINDOW_SECONDS:
                hits.popleft()
            if len(hits) >= limit:
                retry_after = max(1, int(WINDOW_SECONDS - (now - hits[0])) + 1)
                logger.warning("Rate limit excedido | escopo=%s | cliente=%s", scope, client)
                raise HTTPException(
                    status_code=429,
                    detail="Limite de requisições excedido. Tente novamente em instantes.",
                    headers={"Retry-After": str(retry_after)},
                )
            hits.append(now)

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


rate_limiter = RateLimiter()


def _limit(name: str, default: int) -> int:
    try:
        return max(1, int(os.getenv(name, default)))
    except ValueError:
        return default


def rate_limit(request: Request) -> None:
    """
    Dependência FastAPI: limite geral por IP, aplicado ANTES da autenticação —
    assim tentativas de adivinhar a chave também são limitadas.
    """
    rate_limiter.check(client_id(None, request), "geral", _limit("RATE_LIMIT_PER_MINUTE", 60))


def chat_rate_limit(request: Request, api_key: str | None = Depends(require_api_key)) -> None:
    """Dependência FastAPI: limite do /chat por chave já validada (cada chamada usa o LLM)."""
    rate_limiter.check(client_id(api_key, request), "chat", _limit("CHAT_RATE_LIMIT_PER_MINUTE", 10))
