"""
Enrollment service.

Flujo:
  1. Cliente envía N (típicamente 5) muestras de audio del usuario.
  2. Para cada muestra:
     - VAD para recortar silencio
     - Anti-spoof preliminar (rechaza si claramente sintético)
     - Extracción de embedding ECAPA
  3. Validar consistencia: las muestras deben parecerse entre sí
     (intra-speaker variance baja). Si no, rechaza enrollment.
  4. Calcular centroide = media L2-normalizada.
  5. Calcular quality_score basado en (consistencia, SNR, duración).
  6. Cifrar y persistir.
  7. Auditar.

Idempotencia: si el usuario ya tiene un template activo, se desactiva
el viejo (no se borra: queda en historial). Solo el nuevo es buscable.
"""
from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass

import numpy as np

from app.core.audit import AuditAction, build_audit_entry
from app.core.config import get_settings
from app.db.repositories import (
    AuditRepository,
    TemplateRepository,
    UserRepository,
)
from app.models.registry import ModelRegistry
from app.utils.audio import preprocess_audio_pipeline
from app.utils.vad import apply_vad

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EnrollmentResult:
    template_id: uuid.UUID
    sample_count: int
    quality_score: float
    rejected_samples: int
    consistency_score: float
    ecapa_version: str


class EnrollmentError(Exception):
    pass


class EnrollmentService:
    MIN_SAMPLES = 3
    RECOMMENDED_SAMPLES = 5
    MIN_QUALITY_SCORE = 0.55
    MIN_INTER_SAMPLE_COSINE = 0.45   # debajo de esto, las muestras no parecen del mismo hablante

    def __init__(
        self,
        registry: ModelRegistry,
        users: UserRepository,
        templates: TemplateRepository,
        audit: AuditRepository,
    ):
        self.settings = get_settings()
        self.registry = registry
        self.users = users
        self.templates = templates
        self.audit = audit

    async def enroll(
        self,
        external_id: str,
        role_code: str,
        raw_samples: list[tuple[np.ndarray, int]],
        request_id: str,
    ) -> EnrollmentResult:
        """
        Args:
            external_id: HMAC del id real del usuario.
            role_code: rol clínico.
            raw_samples: lista de (audio, sample_rate).
            request_id: para trazabilidad.
        """
        if len(raw_samples) < self.MIN_SAMPLES:
            raise EnrollmentError(
                f"At least {self.MIN_SAMPLES} samples required, got {len(raw_samples)}"
            )

        # 1. Buscar o crear usuario
        user = await self.users.get_by_external_id(external_id)
        if user is None:
            user = await self.users.create(external_id=external_id, role_code=role_code)

        if self.settings.require_consent and not user.consent_granted:
            raise EnrollmentError(
                "Consent not granted. User must accept biometric data policy first."
            )

        await self._audit(
            actor=external_id,
            action=AuditAction.ENROLLMENT_STARTED,
            target=str(user.id),
            outcome="in_progress",
            payload={"role_code": role_code, "request_id": request_id},
        )

        # 2. Pre-procesar y extraer embeddings
        embeddings: list[np.ndarray] = []
        rejected = 0
        snr_scores: list[float] = []

        for i, (audio, sr) in enumerate(raw_samples):
            try:
                processed, snr_db = preprocess_audio_pipeline(
                    audio,
                    sr,
                    target_sr=self.settings.target_sample_rate,
                )
                # VAD para asegurar que hay voz
                voiced = apply_vad(processed, self.settings.target_sample_rate)
                if voiced is None or voiced.shape[0] < self.settings.target_sample_rate * 1.0:
                    logger.warning(f"Sample {i}: rejected (insufficient voice)")
                    rejected += 1
                    continue

                # Anti-spoof preliminar
                cm_score = self.registry.models.aasist.score(voiced)
                if cm_score < self.settings.antispoof_threshold:
                    logger.warning(
                        f"Sample {i}: rejected (antispoof score {cm_score:.3f})"
                    )
                    rejected += 1
                    continue

                emb = self.registry.models.ecapa.embed(voiced)
                embeddings.append(emb)
                snr_scores.append(snr_db)

            except Exception as e:
                logger.exception(f"Sample {i} failed pipeline: {e}")
                rejected += 1
                continue

        if len(embeddings) < self.MIN_SAMPLES:
            await self._audit(
                actor=external_id,
                action=AuditAction.ENROLLMENT_FAILED,
                target=str(user.id),
                outcome="insufficient_valid_samples",
                payload={"valid": len(embeddings), "rejected": rejected},
            )
            raise EnrollmentError(
                f"Only {len(embeddings)} valid samples after preprocessing"
            )

        # 3. Consistency check
        consistency = self._intra_speaker_consistency(embeddings)
        if consistency < self.MIN_INTER_SAMPLE_COSINE:
            await self._audit(
                actor=external_id,
                action=AuditAction.ENROLLMENT_FAILED,
                target=str(user.id),
                outcome="inconsistent_samples",
                payload={"consistency": consistency},
            )
            raise EnrollmentError(
                f"Samples are inconsistent (cosine={consistency:.3f}). "
                f"They may not all be from the same speaker."
            )

        # 4. Centroide
        centroid = np.mean(np.stack(embeddings), axis=0)
        centroid = centroid / max(np.linalg.norm(centroid), 1e-9)

        # 5. Quality score: combina consistencia, snr promedio, número de muestras
        avg_snr = np.mean(snr_scores) if snr_scores else 0.0
        snr_norm = min(avg_snr / 30.0, 1.0)  # 30 dB = perfecto
        sample_norm = min(len(embeddings) / self.RECOMMENDED_SAMPLES, 1.0)
        quality = float(0.5 * consistency + 0.3 * snr_norm + 0.2 * sample_norm)

        if quality < self.MIN_QUALITY_SCORE:
            await self._audit(
                actor=external_id,
                action=AuditAction.ENROLLMENT_FAILED,
                target=str(user.id),
                outcome="low_quality",
                payload={"quality": quality, "snr_db": float(avg_snr)},
            )
            raise EnrollmentError(
                f"Enrollment quality too low ({quality:.2f}). "
                f"Please record in a quieter environment."
            )

        # 6. Persistir
        template = await self.templates.save(
            user_id=user.id,
            centroid=centroid,
            samples=embeddings,
            ecapa_version=self.registry.models.versions["ecapa"],
            quality_score=quality,
        )

        await self._audit(
            actor=external_id,
            action=AuditAction.ENROLLMENT_COMPLETED,
            target=str(template.id),
            outcome="success",
            payload={
                "sample_count": len(embeddings),
                "rejected": rejected,
                "quality": quality,
                "consistency": consistency,
                "ecapa_version": self.registry.models.versions["ecapa"],
            },
        )

        return EnrollmentResult(
            template_id=template.id,
            sample_count=len(embeddings),
            quality_score=quality,
            rejected_samples=rejected,
            consistency_score=consistency,
            ecapa_version=self.registry.models.versions["ecapa"],
        )

    # ------------------------------------------------------------------
    @staticmethod
    def _intra_speaker_consistency(embeddings: list[np.ndarray]) -> float:
        """Promedio de similitud coseno entre todos los pares."""
        if len(embeddings) < 2:
            return 1.0
        arr = np.stack(embeddings)  # ya L2-normalizados
        sim_matrix = arr @ arr.T
        # Triángulo superior sin diagonal
        n = len(embeddings)
        iu = np.triu_indices(n, k=1)
        return float(sim_matrix[iu].mean())

    async def _audit(self, **kwargs) -> None:
        last = await self.audit.get_last()
        seq = (last.sequence + 1) if last else 1
        prev_hash = last.entry_hash if last else "GENESIS"
        entry = build_audit_entry(
            sequence=seq,
            prev_hash=prev_hash,
            **kwargs,
        )
        await self.audit.append(entry)
