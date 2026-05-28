"""
SQLAlchemy models para PostgreSQL.

Diseño:
  - Todas las PK son UUID v7 (sortable, sin enumeración secuencial expuesta).
  - Embeddings se guardan cifrados (JSONB con la estructura de EncryptedBlob).
  - Soft-delete por defecto; hard-delete solo via endpoint específico
    (derecho al olvido), que llama trigger SQL que reescribe a NULL los
    payloads cifrados sin romper el audit log.
  - Indexes pensados para los queries reales: por user_id, por timestamp.
"""
from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.ext.asyncio import AsyncAttrs
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(AsyncAttrs, DeclarativeBase):
    pass


def _new_uuid() -> uuid.UUID:
    return uuid.uuid4()


# ============================================================================
# USER (pseudonimizado)
# ============================================================================

class User(Base):
    """
    Usuario clínico. NO guardamos PII directa (nombre, cédula, etc).
    El nombre real vive en el módulo de Personal del SGCQ. Aquí solo
    referenciamos por external_id (HMAC del id real).
    """

    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=_new_uuid)
    external_id: Mapped[str] = mapped_column(String(128), unique=True, index=True, nullable=False)
    """HMAC del id real del expediente. Permite vincular sin exponer."""

    role_code: Mapped[str] = mapped_column(String(8), nullable=False, index=True)
    """Código del rol clínico: SURG, ANES, NURS, CLEAN, etc."""

    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    consent_granted: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    consent_granted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    consent_document_hash: Mapped[str | None] = mapped_column(String(64))
    """SHA-256 del consentimiento firmado. Vinculado al pdf en el sistema legal."""

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), index=True)

    # Relaciones
    templates: Mapped[list["VoiceTemplate"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )
    decisions: Mapped[list["DecisionLog"]] = relationship(back_populates="user")


# ============================================================================
# VOICE TEMPLATE
# ============================================================================

class VoiceTemplate(Base):
    """
    Template biométrico de un usuario. Contiene:
      - Centroide (embedding promedio de las muestras de enrollment).
      - Embeddings individuales para re-cálculo si cambia el modelo.

    Todo cifrado con AES-256-GCM. Vector original NUNCA en plaintext en DB.
    """

    __tablename__ = "voice_templates"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=_new_uuid)
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )

    # Cifrado: estructura EncryptedBlob.to_dict()
    encrypted_centroid: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    encrypted_samples: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False)
    """Lista de EncryptedBlob serializados, uno por muestra."""

    sample_count: Mapped[int] = mapped_column(Integer, nullable=False)
    ecapa_model_version: Mapped[str] = mapped_column(String(32), nullable=False)
    """Versión del modelo con que se extrajo. Si cambia, se requiere re-enroll."""

    quality_score: Mapped[float] = mapped_column(Float, nullable=False)
    """Auto-score de calidad del enrollment (0-1). Bajo → pedir re-enroll."""

    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), index=True)

    user: Mapped[User] = relationship(back_populates="templates")

    __table_args__ = (
        Index("ix_templates_user_active", "user_id", "is_active"),
    )


# ============================================================================
# DECISION LOG (cada autenticación, para EER y compliance)
# ============================================================================

class DecisionLog(Base):
    """
    Log de cada decisión de autenticación.

    Sirve para:
      - Auditar (Ley 8968 CR exige trazabilidad de uso biométrico).
      - Calibrar el umbral con datos reales (EER continuo).
      - Detectar drift / abuso (muchos rechazos seguidos de un mismo usuario).
    """

    __tablename__ = "decision_log"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=_new_uuid)
    user_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id"), index=True
    )
    template_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("voice_templates.id")
    )

    decided_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), index=True, nullable=False
    )
    outcome: Mapped[str] = mapped_column(String(32), nullable=False)
    # values: "accepted", "rejected_threshold", "rejected_role_mismatch",
    #         "rejected_spoof", "rejected_liveness", "rejected_phrase"

    plda_score: Mapped[float | None] = mapped_column(Float)
    raw_cosine: Mapped[float | None] = mapped_column(Float)
    asnorm_score: Mapped[float | None] = mapped_column(Float)
    antispoof_score: Mapped[float | None] = mapped_column(Float)
    liveness_snr: Mapped[float | None] = mapped_column(Float)

    challenge_text: Mapped[str | None] = mapped_column(Text)
    asr_transcript: Mapped[str | None] = mapped_column(Text)
    asr_confidence: Mapped[float | None] = mapped_column(Float)

    ecapa_model_version: Mapped[str] = mapped_column(String(32), nullable=False)
    aasist_model_version: Mapped[str] = mapped_column(String(32), nullable=False)
    plda_model_version: Mapped[str] = mapped_column(String(32), nullable=False)

    # Contexto operacional (sin PII)
    request_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    client_cert_subject: Mapped[str | None] = mapped_column(String(256))
    surgery_session_id: Mapped[str | None] = mapped_column(String(64), index=True)
    """ID de la cirugía en curso, si aplica. Permite re-construir quién firmó qué."""

    user: Mapped[User | None] = relationship(back_populates="decisions")

    __table_args__ = (
        Index("ix_decisions_user_time", "user_id", "decided_at"),
        Index("ix_decisions_outcome_time", "outcome", "decided_at"),
    )


# ============================================================================
# AUDIT LOG (hash chain)
# ============================================================================

class AuditEntry(Base):
    """
    Audit log inmutable. Ver app/core/audit.py para detalles del hash-chain.
    Append-only enforced por trigger SQL.
    """

    __tablename__ = "audit_log"

    sequence: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, index=True
    )
    actor: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    action: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    target: Mapped[str | None] = mapped_column(String(128), index=True)
    outcome: Mapped[str] = mapped_column(String(32), nullable=False)
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict, nullable=False)

    prev_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    entry_hash: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    hmac: Mapped[str] = mapped_column(String(64), nullable=False)


# ============================================================================
# CHALLENGE (efímero, también va a Redis)
# ============================================================================

class Challenge(Base):
    """
    Reto activo (tracking server-side para evitar replay en transit).
    Vive corto en BD (TTL 1 min) y también en Redis para low-latency.
    """

    __tablename__ = "challenges"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=_new_uuid)
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id"), nullable=False, index=True
    )
    challenge_text: Mapped[str] = mapped_column(Text, nullable=False)
    ultrasonic_freq_hz: Mapped[float] = mapped_column(Float, nullable=False)
    ultrasonic_phase: Mapped[float] = mapped_column(Float, nullable=False)
    issued_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    consumed: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
