"""
Security primitives: JWT, mTLS, rate limiting.

Para uso clínico: defensa en profundidad. No basta con JWT. Cada request:
  1. Llega vía mTLS (verifica certificado de cliente)
  2. Trae JWT firmado con jwks rotables
  3. Pasa rate limit por (user_id, action)
  4. Genera trace_id para auditoría
"""
from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from typing import Annotated, Any

import redis.asyncio as redis_lib
from fastapi import Depends, Header, HTTPException, Request, status
from jose import JWTError, jwt

from app.core.config import get_settings


# ============================================================================
# JWT
# ============================================================================

def create_access_token(
    subject: str,
    *,
    role: str,
    extra: dict[str, Any] | None = None,
    expires_minutes: int | None = None,
) -> str:
    """
    Genera un JWT firmado.

    Args:
        subject: user_id (pseudonimizado, no nombre real).
        role: rol clínico (cirujano, anestesiólogo, etc).
        extra: claims adicionales.
        expires_minutes: TTL custom.

    En producción esto vive en el IdP (Keycloak, Auth0), no aquí. Este
    helper es para tests/desarrollo.
    """
    settings = get_settings()
    exp = datetime.now(timezone.utc) + timedelta(
        minutes=expires_minutes or settings.jwt_expiration_minutes
    )
    payload: dict[str, Any] = {
        "sub": subject,
        "role": role,
        "iat": int(time.time()),
        "exp": int(exp.timestamp()),
        "iss": "sgcq-idp",
    }
    if extra:
        payload.update(extra)

    return jwt.encode(
        payload,
        settings.jwt_secret.get_secret_value(),
        algorithm=settings.jwt_algorithm,
    )


def decode_token(token: str) -> dict[str, Any]:
    """Decodifica y verifica un JWT. Lanza HTTPException si inválido."""
    settings = get_settings()
    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret.get_secret_value(),
            algorithms=[settings.jwt_algorithm],
            issuer="sgcq-idp",
        )
        return payload
    except JWTError as e:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid token: {e}",
            headers={"WWW-Authenticate": "Bearer"},
        )


async def get_current_user(
    authorization: Annotated[str | None, Header()] = None,
) -> dict[str, Any]:
    """FastAPI dependency: extrae y valida JWT del header Authorization."""
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid Authorization header",
        )
    token = authorization.split(" ", 1)[1]
    return decode_token(token)


# ============================================================================
# mTLS verification
# ============================================================================

async def verify_mtls(request: Request) -> str:
    """
    Verifica certificado mTLS. Nginx/Envoy lo pasa en X-Client-Cert-* headers.
    """
    settings = get_settings()
    if not settings.require_mtls:
        return "mtls-disabled"

    cert_subject = request.headers.get("X-SSL-Client-S-DN")
    cert_verify = request.headers.get("X-SSL-Client-Verify")

    if cert_verify != "SUCCESS":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="mTLS verification failed",
        )

    if not cert_subject:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Missing client certificate subject",
        )

    return cert_subject


# ============================================================================
# Rate limiting (Redis sliding window)
# ============================================================================

class RateLimiter:
    """
    Sliding-window rate limiter usando Redis. Más justo que fixed-window.

    Llave: rl:{namespace}:{identity}
    Score: timestamp. Removemos los > window_seconds atrás. Si len >= max, deny.
    """

    def __init__(self, redis_client: redis_lib.Redis):
        self.r = redis_client

    async def check(
        self,
        identity: str,
        *,
        namespace: str,
        max_requests: int,
        window_seconds: int,
    ) -> tuple[bool, int]:
        """
        Returns (allowed, remaining).
        """
        key = f"rl:{namespace}:{identity}"
        now = time.time()
        window_start = now - window_seconds

        # Atómico: limpiar + contar + insertar
        async with self.r.pipeline(transaction=True) as pipe:
            pipe.zremrangebyscore(key, 0, window_start)
            pipe.zcard(key)
            pipe.zadd(key, {f"{now}:{namespace}": now})
            pipe.expire(key, window_seconds + 1)
            _, count, _, _ = await pipe.execute()

        if count >= max_requests:
            return (False, 0)
        return (True, max_requests - count - 1)


async def get_redis() -> redis_lib.Redis:
    settings = get_settings()
    return redis_lib.from_url(settings.redis_url.get_secret_value())


async def rate_limit_auth(
    user: Annotated[dict, Depends(get_current_user)],
    r: Annotated[redis_lib.Redis, Depends(get_redis)],
) -> None:
    """Rate limit específico para intentos de autenticación."""
    settings = get_settings()
    limiter = RateLimiter(r)
    allowed, remaining = await limiter.check(
        identity=user["sub"],
        namespace="auth",
        max_requests=settings.rate_limit_per_minute,
        window_seconds=60,
    )
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many authentication attempts. Try again later.",
            headers={"Retry-After": "60"},
        )
