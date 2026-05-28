"""
Endpoints de enrollment.

POST /v1/enrollment/consent
POST /v1/enrollment/upload    (multipart: N archivos de audio)
"""
from __future__ import annotations

import io
import logging
import uuid
from typing import Annotated

import numpy as np
import soundfile as sf
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import get_current_user, verify_mtls
from app.db.repositories import (
    AuditRepository,
    TemplateRepository,
    UserRepository,
)
from app.db.session import get_db
from app.models.registry import ModelRegistry
from app.schemas.voice import (
    ConsentGrantRequest,
    EnrollmentResponse,
)
from app.services.enrollment_service import (
    EnrollmentError,
    EnrollmentService,
)

router = APIRouter(prefix="/v1/enrollment", tags=["enrollment"])
logger = logging.getLogger(__name__)


def get_registry() -> ModelRegistry:
    return ModelRegistry()


@router.post("/consent", status_code=status.HTTP_204_NO_CONTENT)
async def grant_consent(
    body: ConsentGrantRequest,
    user: Annotated[dict, Depends(get_current_user)],
    _: Annotated[str, Depends(verify_mtls)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> None:
    """Registra el consentimiento del usuario antes de enrolar."""
    users = UserRepository(db)
    user_record = await users.get_by_external_id(user["sub"])
    if user_record is None:
        user_record = await users.create(
            external_id=user["sub"], role_code=user.get("role", "UNKN")
        )
    await users.grant_consent(user_record.id, body.consent_document_hash)


@router.post("/upload", response_model=EnrollmentResponse)
async def upload_samples(
    audio_files: Annotated[list[UploadFile], File(...)],
    role_code: Annotated[str, Form(...)],
    user: Annotated[dict, Depends(get_current_user)],
    _: Annotated[str, Depends(verify_mtls)],
    db: Annotated[AsyncSession, Depends(get_db)],
    registry: Annotated[ModelRegistry, Depends(get_registry)],
) -> EnrollmentResponse:
    """
    Sube N muestras (3..10) de audio. Acepta WAV mono.
    """
    if not (3 <= len(audio_files) <= 10):
        raise HTTPException(
            status_code=400,
            detail=f"Expected 3..10 samples, got {len(audio_files)}",
        )

    # Leer todos los audios
    samples: list[tuple[np.ndarray, int]] = []
    for f in audio_files:
        try:
            data = await f.read()
            audio, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
            if audio.ndim > 1:
                audio = audio.mean(axis=1)  # downmix a mono
            samples.append((audio.astype(np.float32), int(sr)))
        except Exception as e:
            raise HTTPException(400, f"Could not read audio file {f.filename}: {e}")

    service = EnrollmentService(
        registry=registry,
        users=UserRepository(db),
        templates=TemplateRepository(db),
        audit=AuditRepository(db),
    )

    try:
        result = await service.enroll(
            external_id=user["sub"],
            role_code=role_code,
            raw_samples=samples,
            request_id=str(uuid.uuid4()),
        )
    except EnrollmentError as e:
        raise HTTPException(status_code=422, detail=str(e))

    return EnrollmentResponse(
        template_id=result.template_id,
        sample_count=result.sample_count,
        rejected_samples=result.rejected_samples,
        quality_score=result.quality_score,
        consistency_score=result.consistency_score,
        ecapa_version=result.ecapa_version,
    )
