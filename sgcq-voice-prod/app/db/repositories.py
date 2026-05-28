"""
Repositories: encapsulan los queries de SQLAlchemy.

Separación de capas: los services consumen repos, no SQLAlchemy directamente.
Esto facilita testing (mockear repo) y migración a otra DB si hiciera falta.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.crypto import (
    EncryptedBlob,
    decrypt_embedding,
    encrypt_embedding,
)
from app.db.models import (
    AuditEntry,
    Challenge,
    DecisionLog,
    User,
    VoiceTemplate,
)


# ============================================================================
# Users
# ============================================================================

class UserRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def get_by_external_id(self, external_id: str) -> User | None:
        result = await self.session.execute(
            select(User).where(User.external_id == external_id, User.deleted_at.is_(None))
        )
        return result.scalar_one_or_none()

    async def get_by_id(self, user_id: uuid.UUID) -> User | None:
        return await self.session.get(User, user_id)

    async def create(self, external_id: str, role_code: str) -> User:
        user = User(external_id=external_id, role_code=role_code)
        self.session.add(user)
        try:
            await self.session.flush()
        except IntegrityError as e:
            raise ValueError(f"User with external_id {external_id} already exists") from e
        return user

    async def grant_consent(self, user_id: uuid.UUID, consent_doc_hash: str) -> None:
        await self.session.execute(
            update(User)
            .where(User.id == user_id)
            .values(
                consent_granted=True,
                consent_granted_at=datetime.now(timezone.utc),
                consent_document_hash=consent_doc_hash,
            )
        )

    async def soft_delete(self, user_id: uuid.UUID) -> None:
        """Derecho al olvido. También trigger en BD borra templates."""
        await self.session.execute(
            update(User)
            .where(User.id == user_id)
            .values(deleted_at=datetime.now(timezone.utc), is_active=False)
        )


# ============================================================================
# Voice Templates
# ============================================================================

class TemplateRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def save(
        self,
        user_id: uuid.UUID,
        centroid: np.ndarray,
        samples: list[np.ndarray],
        ecapa_version: str,
        quality_score: float,
    ) -> VoiceTemplate:
        """Cifra y persiste."""
        user_id_str = str(user_id)
        enc_centroid = encrypt_embedding(centroid, user_id_str).to_dict()
        enc_samples = [encrypt_embedding(s, user_id_str).to_dict() for s in samples]

        # Desactivar templates anteriores
        await self.session.execute(
            update(VoiceTemplate)
            .where(VoiceTemplate.user_id == user_id, VoiceTemplate.is_active.is_(True))
            .values(is_active=False)
        )

        template = VoiceTemplate(
            user_id=user_id,
            encrypted_centroid=enc_centroid,
            encrypted_samples=enc_samples,
            sample_count=len(samples),
            ecapa_model_version=ecapa_version,
            quality_score=quality_score,
            is_active=True,
        )
        self.session.add(template)
        await self.session.flush()
        return template

    async def get_active(self, user_id: uuid.UUID) -> tuple[VoiceTemplate, np.ndarray] | None:
        result = await self.session.execute(
            select(VoiceTemplate).where(
                VoiceTemplate.user_id == user_id,
                VoiceTemplate.is_active.is_(True),
                VoiceTemplate.deleted_at.is_(None),
            )
        )
        template = result.scalar_one_or_none()
        if template is None:
            return None

        blob = EncryptedBlob.from_dict(template.encrypted_centroid)
        centroid = decrypt_embedding(blob, str(user_id))
        return (template, centroid)

    async def get_all_active(self) -> list[tuple[VoiceTemplate, np.ndarray]]:
        """Para identificación 1:N (no usado por default; preferimos 1:1)."""
        result = await self.session.execute(
            select(VoiceTemplate).where(
                VoiceTemplate.is_active.is_(True),
                VoiceTemplate.deleted_at.is_(None),
            )
        )
        out: list[tuple[VoiceTemplate, np.ndarray]] = []
        for t in result.scalars():
            blob = EncryptedBlob.from_dict(t.encrypted_centroid)
            centroid = decrypt_embedding(blob, str(t.user_id))
            out.append((t, centroid))
        return out

    async def touch(self, template_id: uuid.UUID) -> None:
        await self.session.execute(
            update(VoiceTemplate)
            .where(VoiceTemplate.id == template_id)
            .values(last_used_at=datetime.now(timezone.utc))
        )

    async def delete_for_user(self, user_id: uuid.UUID) -> int:
        """Hard delete del payload cifrado (derecho al olvido)."""
        result = await self.session.execute(
            update(VoiceTemplate)
            .where(VoiceTemplate.user_id == user_id)
            .values(
                deleted_at=datetime.now(timezone.utc),
                is_active=False,
                encrypted_centroid={},
                encrypted_samples=[],
            )
            .returning(VoiceTemplate.id)
        )
        return len(result.fetchall())


# ============================================================================
# Decisions
# ============================================================================

class DecisionRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def log(self, **kwargs: Any) -> DecisionLog:
        entry = DecisionLog(**kwargs)
        self.session.add(entry)
        await self.session.flush()
        return entry

    async def recent_failures(self, user_id: uuid.UUID, window: timedelta) -> int:
        """Cuenta rechazos recientes para detección de brute-force."""
        result = await self.session.execute(
            select(DecisionLog).where(
                DecisionLog.user_id == user_id,
                DecisionLog.decided_at >= datetime.now(timezone.utc) - window,
                DecisionLog.outcome != "accepted",
            )
        )
        return len(result.scalars().all())


# ============================================================================
# Audit
# ============================================================================

class AuditRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def append(self, entry: dict[str, Any]) -> AuditEntry:
        """Append SOLO. Updates/deletes están bloqueados por trigger SQL."""
        audit = AuditEntry(
            sequence=entry["sequence"],
            timestamp=datetime.fromisoformat(entry["timestamp"]),
            actor=entry["actor"],
            action=entry["action"],
            target=entry["target"],
            outcome=entry["outcome"],
            payload=entry["payload"],
            prev_hash=entry["prev_hash"],
            entry_hash=entry["entry_hash"],
            hmac=entry["hmac"],
        )
        self.session.add(audit)
        await self.session.flush()
        return audit

    async def get_last(self) -> AuditEntry | None:
        result = await self.session.execute(
            select(AuditEntry).order_by(AuditEntry.sequence.desc()).limit(1)
        )
        return result.scalar_one_or_none()


# ============================================================================
# Challenges
# ============================================================================

class ChallengeRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def create(
        self,
        user_id: uuid.UUID,
        challenge_text: str,
        ultrasonic_freq: float,
        ultrasonic_phase: float,
        ttl_seconds: int,
    ) -> Challenge:
        c = Challenge(
            user_id=user_id,
            challenge_text=challenge_text,
            ultrasonic_freq_hz=ultrasonic_freq,
            ultrasonic_phase=ultrasonic_phase,
            expires_at=datetime.now(timezone.utc) + timedelta(seconds=ttl_seconds),
        )
        self.session.add(c)
        await self.session.flush()
        return c

    async def consume(self, challenge_id: uuid.UUID) -> Challenge | None:
        """One-shot consumption."""
        result = await self.session.execute(
            select(Challenge).where(
                Challenge.id == challenge_id,
                Challenge.consumed.is_(False),
                Challenge.expires_at > datetime.now(timezone.utc),
            )
        )
        c = result.scalar_one_or_none()
        if c:
            c.consumed = True
            await self.session.flush()
        return c
