"""
Schemas de request/response.

Pydantic v2. Tipos estrictos, validación en boundary.
"""
from __future__ import annotations

import uuid
from typing import Literal

from pydantic import BaseModel, Field, field_validator


# ============================================================================
# Enrollment
# ============================================================================

class ConsentGrantRequest(BaseModel):
    consent_document_hash: str = Field(..., min_length=64, max_length=64,
                                       description="SHA-256 hex del PDF de consentimiento firmado")


class EnrollmentSampleSpec(BaseModel):
    """Metadata por sample. El audio crudo va en multipart, no aquí."""
    duration_sec: float = Field(..., ge=1.0, le=15.0)
    sample_rate: int = Field(..., ge=16000, le=48000)


class EnrollmentRequest(BaseModel):
    """Headers van: usuario y rol. Audios vienen como multipart."""
    samples: list[EnrollmentSampleSpec] = Field(..., min_length=3, max_length=10)
    role_code: Literal["SURG", "ANES", "NURS", "CLEAN", "TECH"]


class EnrollmentResponse(BaseModel):
    template_id: uuid.UUID
    sample_count: int
    rejected_samples: int
    quality_score: float = Field(..., ge=0.0, le=1.0)
    consistency_score: float
    ecapa_version: str


# ============================================================================
# Challenge
# ============================================================================

class ChallengeRequest(BaseModel):
    pass


class ChallengeResponse(BaseModel):
    challenge_id: uuid.UUID
    text: str = Field(..., description="Frase a leer en voz alta")
    words: list[str]
    ultrasonic_freq_hz: float = Field(..., ge=17000, le=22000)
    ultrasonic_phase: float
    expires_in_seconds: int


# ============================================================================
# Verification
# ============================================================================

class VerificationRequest(BaseModel):
    challenge_id: uuid.UUID
    asr_transcript: str = Field(..., max_length=512)
    asr_confidence: float = Field(..., ge=0.0, le=1.0)
    sample_rate: int = Field(..., ge=16000, le=48000)
    criticality: Literal["standard", "critical"] = "standard"
    surgery_session_id: str | None = Field(None, max_length=64)

    @field_validator("asr_transcript")
    @classmethod
    def _strip(cls, v: str) -> str:
        return v.strip()


class VerificationResponse(BaseModel):
    accepted: bool
    outcome: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    reasons: list[str]
    decision_id: uuid.UUID


# ============================================================================
# Admin / Right-to-be-forgotten
# ============================================================================

class DeleteUserRequest(BaseModel):
    reason: Literal["user_request", "policy", "test"]


class DeleteUserResponse(BaseModel):
    user_id: uuid.UUID
    templates_deleted: int
    deleted_at: str


# ============================================================================
# Health
# ============================================================================

class HealthResponse(BaseModel):
    status: Literal["ok", "degraded", "down"]
    models: dict
    db: dict
    redis: dict
    version: str
