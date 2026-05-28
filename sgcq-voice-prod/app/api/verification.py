"""
Endpoints de autenticación.

POST /v1/auth/challenge    — pedir frase desafío
POST /v1/auth/verify       — enviar audio + transcript para verificar
"""
from __future__ import annotations

import io
import logging
import uuid
from typing import Annotated

import numpy as np
import soundfile as sf
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import (
    get_current_user,
    rate_limit_auth,
    verify_mtls,
)
from app.db.repositories import (
    AuditRepository,
    ChallengeRepository,
    DecisionRepository,
    TemplateRepository,
    UserRepository,
)
from app.db.session import get_db
from app.models.registry import ModelRegistry
from app.schemas.voice import (
    ChallengeResponse,
    VerificationResponse,
)
from app.services.decision_engine import OperationCriticality
from app.services.verification_service import VerificationService

router = APIRouter(prefix="/v1/auth", tags=["verification"])
logger = logging.getLogger(__name__)


def get_registry() -> ModelRegistry:
    return ModelRegistry()


@router.post("/challenge", response_model=ChallengeResponse)
async def issue_challenge(
    user: Annotated[dict, Depends(get_current_user)],
    _: Annotated[str, Depends(verify_mtls)],
    db: Annotated[AsyncSession, Depends(get_db)],
    registry: Annotated[ModelRegistry, Depends(get_registry)],
    __: Annotated[None, Depends(rate_limit_auth)],
) -> ChallengeResponse:
    """Emite un challenge (frase + tono ultrasónico) único."""
    service = VerificationService(
        registry=registry,
        users=UserRepository(db),
        templates=TemplateRepository(db),
        challenges=ChallengeRepository(db),
        decisions=DecisionRepository(db),
        audit=AuditRepository(db),
    )
    try:
        spec = await service.issue_challenge(user["sub"])
    except ValueError as e:
        raise HTTPException(404, str(e))

    return ChallengeResponse(
        challenge_id=spec.challenge_id,
        text=spec.text,
        words=spec.words,
        ultrasonic_freq_hz=spec.ultrasonic_freq_hz,
        ultrasonic_phase=spec.ultrasonic_phase,
        expires_in_seconds=spec.expires_at_seconds,
    )


@router.post("/verify", response_model=VerificationResponse)
async def verify_voice(
    audio: Annotated[UploadFile, File(...)],
    challenge_id: Annotated[uuid.UUID, Form(...)],
    asr_transcript: Annotated[str, Form(...)],
    asr_confidence: Annotated[float, Form(...)],
    sample_rate: Annotated[int, Form(...)],
    user: Annotated[dict, Depends(get_current_user)],
    cert_subject: Annotated[str, Depends(verify_mtls)],
    db: Annotated[AsyncSession, Depends(get_db)],
    registry: Annotated[ModelRegistry, Depends(get_registry)],
    __: Annotated[None, Depends(rate_limit_auth)],
    criticality: Annotated[str, Form()] = "standard",
    surgery_session_id: Annotated[str | None, Form()] = None,
) -> VerificationResponse:
    """
    Verifica una autenticación. El audio debe venir SIN downsampling
    (>=44.1 kHz) para que la verificación ultrasónica funcione.
    """
    # Leer audio
    try:
        data = await audio.read()
        wav, sr_read = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
    except Exception as e:
        raise HTTPException(400, f"Could not read audio: {e}")

    if sr_read != sample_rate:
        raise HTTPException(400, f"Form sample_rate {sample_rate} != WAV sr {sr_read}")

    if sample_rate < 16000:
        raise HTTPException(400, "sample_rate must be >= 16000")

    try:
        crit = OperationCriticality(criticality)
    except ValueError:
        raise HTTPException(400, f"Invalid criticality: {criticality}")

    service = VerificationService(
        registry=registry,
        users=UserRepository(db),
        templates=TemplateRepository(db),
        challenges=ChallengeRepository(db),
        decisions=DecisionRepository(db),
        audit=AuditRepository(db),
    )

    try:
        result = await service.verify(
            user_external_id=user["sub"],
            challenge_id=challenge_id,
            audio_high_sr=wav.astype(np.float32),
            sample_rate=sample_rate,
            asr_transcript=asr_transcript,
            asr_confidence=asr_confidence,
            request_id=str(uuid.uuid4()),
            criticality=crit,
            surgery_session_id=surgery_session_id,
            client_cert_subject=cert_subject,
        )
    except ValueError as e:
        raise HTTPException(400, str(e))

    return VerificationResponse(
        accepted=result.accepted,
        outcome=result.outcome,
        confidence=result.confidence,
        reasons=result.reasons,
        decision_id=result.decision_id,
    )
