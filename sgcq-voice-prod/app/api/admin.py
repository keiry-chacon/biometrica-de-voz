"""
Endpoints administrativos (admin-only) y de salud.

- DELETE /v1/admin/users/{user_id}   — derecho al olvido
- GET    /v1/admin/audit/verify       — verifica integridad de la cadena
- POST   /v1/admin/models/reload      — recarga modelos sin downtime
- GET    /healthz                     — liveness
- GET    /readyz                      — readiness (BD, modelos, redis)
- GET    /metrics                     — Prometheus
"""
from __future__ import annotations

import logging
import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.responses import Response

from app.core.config import get_settings
from app.core.security import get_current_user, verify_mtls
from app.db.repositories import (
    AuditRepository,
    TemplateRepository,
    UserRepository,
)
from app.db.session import get_db
from app.models.registry import ModelRegistry
from app.schemas.voice import DeleteUserRequest, DeleteUserResponse, HealthResponse

admin_router = APIRouter(prefix="/v1/admin", tags=["admin"])
health_router = APIRouter(tags=["health"])
logger = logging.getLogger(__name__)


# ============================================================================
# ADMIN
# ============================================================================

def _require_admin(user: dict) -> None:
    if user.get("role") != "ADMIN":
        raise HTTPException(403, "Admin role required")


@admin_router.delete(
    "/users/{user_id}",
    response_model=DeleteUserResponse,
)
async def delete_user(
    user_id: uuid.UUID,
    body: DeleteUserRequest,
    user: Annotated[dict, Depends(get_current_user)],
    _: Annotated[str, Depends(verify_mtls)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> DeleteUserResponse:
    """
    Borra biométricos del usuario (Ley 8968: derecho al olvido).
    Mantiene metadatos en audit log para trazabilidad, pero el blob cifrado
    se reemplaza por NULL → imposible reconstruir el embedding.
    """
    _require_admin(user)
    from datetime import datetime, timezone

    users = UserRepository(db)
    templates = TemplateRepository(db)

    target = await users.get_by_id(user_id)
    if not target:
        raise HTTPException(404, "User not found")

    deleted_n = await templates.delete_for_user(user_id)
    await users.soft_delete(user_id)

    return DeleteUserResponse(
        user_id=user_id,
        templates_deleted=deleted_n,
        deleted_at=datetime.now(timezone.utc).isoformat(),
    )


@admin_router.get("/audit/verify")
async def verify_audit_chain(
    user: Annotated[dict, Depends(get_current_user)],
    _: Annotated[str, Depends(verify_mtls)],
    db: Annotated[AsyncSession, Depends(get_db)],
    limit: int = 1000,
) -> dict:
    """Verifica el hash-chain del audit log. Devuelve índices rotos si hay."""
    _require_admin(user)
    from app.core.audit import verify_chain
    from app.db.models import AuditEntry
    from sqlalchemy import select

    result = await db.execute(
        select(AuditEntry).order_by(AuditEntry.sequence.desc()).limit(limit)
    )
    rows = list(result.scalars())
    rows.reverse()

    settings = get_settings()
    entries = [
        {
            "sequence": r.sequence,
            "timestamp": r.timestamp.isoformat(),
            "actor": r.actor,
            "action": r.action,
            "target": r.target,
            "outcome": r.outcome,
            "payload": r.payload,
            "prev_hash": r.prev_hash,
            "entry_hash": r.entry_hash,
            "hmac": r.hmac,
        }
        for r in rows
    ]
    ok, broken = verify_chain(
        entries, settings.audit_signing_key.get_secret_value().encode()
    )
    return {"ok": ok, "broken_indices": broken, "checked": len(entries)}


@admin_router.post("/models/reload")
async def reload_models(
    ecapa_version: str | None = None,
    aasist_version: str | None = None,
    user: Annotated[dict, Depends(get_current_user)] = None,
    _: Annotated[str, Depends(verify_mtls)] = None,
) -> dict:
    """Blue/green reload de modelos. Sin downtime."""
    _require_admin(user)
    registry = ModelRegistry()
    registry.reload(ecapa_version=ecapa_version, aasist_version=aasist_version)
    return {"ok": True, "versions": registry.models.versions}


# ============================================================================
# HEALTH
# ============================================================================

@health_router.get("/healthz")
async def liveness() -> dict:
    """Pod vivo. Solo verifica que el server responde."""
    return {"status": "alive"}


@health_router.get("/readyz", response_model=HealthResponse)
async def readiness(
    db: Annotated[AsyncSession, Depends(get_db)],
) -> HealthResponse:
    """Listo para recibir tráfico. Verifica deps."""
    from app.core.security import get_redis

    # Modelos
    registry = ModelRegistry()
    models_h = registry.health()

    # DB
    try:
        await db.execute(text("SELECT 1"))
        db_h = {"ok": True}
    except Exception as e:
        db_h = {"ok": False, "error": str(e)}

    # Redis
    try:
        r = await get_redis()
        await r.ping()
        redis_h = {"ok": True}
    except Exception as e:
        redis_h = {"ok": False, "error": str(e)}

    all_ok = models_h["ok"] and db_h["ok"] and redis_h["ok"]
    return HealthResponse(
        status="ok" if all_ok else "degraded",
        models=models_h,
        db=db_h,
        redis=redis_h,
        version="1.0.0",
    )


@health_router.get("/metrics")
async def metrics() -> Response:
    """Endpoint Prometheus."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
