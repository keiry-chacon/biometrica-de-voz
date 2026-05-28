"""
Verification service.

Flujo de autenticación 1:1 (usuario dice quién es y verificamos):
  1. Generar challenge (frase + tono ultrasónico).
  2. Cliente devuelve audio.
  3. Pre-procesar.
  4. AASIST anti-spoofing.
  5. Liveness ultrasónico.
  6. ASR del challenge.
  7. Embedding ECAPA.
  8. Score PLDA + AS-norm vs centroide del usuario.
  9. Decision engine fusiona todo.
  10. Log decisión + audit.
"""
from __future__ import annotations

import logging
import math
import secrets
import uuid
from dataclasses import dataclass

import numpy as np

from app.core.audit import AuditAction, build_audit_entry
from app.core.config import get_settings
from app.db.repositories import (
    AuditRepository,
    ChallengeRepository,
    DecisionRepository,
    TemplateRepository,
    UserRepository,
)
from app.models.aasist import UltrasonicChallengeVerifier
from app.models.registry import ModelRegistry
from app.services.decision_engine import (
    DecisionEngine,
    DecisionInput,
    DecisionOutcome,
    OperationCriticality,
)
from app.utils.audio import preprocess_audio_pipeline, compute_snr
from app.utils.vad import apply_vad

logger = logging.getLogger(__name__)


# Vocabulario para la frase desafío. ES neutro, palabras foneticamente distintas.
CHALLENGE_VOCAB = {
    "colors": ["verde", "azul", "rojo", "blanco", "negro", "amarillo", "naranja", "violeta"],
    "numbers": ["uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve"],
    "objects": ["montaña", "puente", "río", "piedra", "árbol", "casa", "ventana", "estrella"],
}


@dataclass(frozen=True)
class ChallengeSpec:
    challenge_id: uuid.UUID
    text: str
    words: list[str]
    ultrasonic_freq_hz: float
    ultrasonic_phase: float
    expires_at_seconds: int


@dataclass(frozen=True)
class VerificationResult:
    accepted: bool
    outcome: str
    confidence: float
    reasons: list[str]
    decision_id: uuid.UUID


class VerificationService:
    def __init__(
        self,
        registry: ModelRegistry,
        users: UserRepository,
        templates: TemplateRepository,
        challenges: ChallengeRepository,
        decisions: DecisionRepository,
        audit: AuditRepository,
    ):
        self.settings = get_settings()
        self.registry = registry
        self.users = users
        self.templates = templates
        self.challenges = challenges
        self.decisions = decisions
        self.audit = audit
        self.engine = DecisionEngine()

    # ------------------------------------------------------------------
    # CHALLENGE
    # ------------------------------------------------------------------
    async def issue_challenge(self, user_external_id: str) -> ChallengeSpec:
        user = await self.users.get_by_external_id(user_external_id)
        if not user or not user.is_active:
            raise ValueError("Unknown or inactive user")

        # Random phrase: una palabra de cada categoría
        words = [secrets.choice(v) for v in CHALLENGE_VOCAB.values()]
        text = " ".join(words)

        # Tono ultrasónico aleatorio en 17.5–20 kHz
        # (audible para muy pocos adultos, capturable por mics estándar)
        freq = 17500.0 + secrets.randbelow(2500_000) / 1000.0
        phase = (secrets.randbelow(36000) / 36000.0) * 2 * math.pi

        challenge = await self.challenges.create(
            user_id=user.id,
            challenge_text=text,
            ultrasonic_freq=freq,
            ultrasonic_phase=phase,
            ttl_seconds=self.settings.challenge_ttl_seconds,
        )

        return ChallengeSpec(
            challenge_id=challenge.id,
            text=text,
            words=words,
            ultrasonic_freq_hz=freq,
            ultrasonic_phase=phase,
            expires_at_seconds=self.settings.challenge_ttl_seconds,
        )

    # ------------------------------------------------------------------
    # VERIFY
    # ------------------------------------------------------------------
    async def verify(
        self,
        user_external_id: str,
        challenge_id: uuid.UUID,
        audio_high_sr: np.ndarray,
        sample_rate: int,
        asr_transcript: str,
        asr_confidence: float,
        request_id: str,
        criticality: OperationCriticality = OperationCriticality.STANDARD,
        surgery_session_id: str | None = None,
        client_cert_subject: str | None = None,
    ) -> VerificationResult:
        user = await self.users.get_by_external_id(user_external_id)
        if not user:
            raise ValueError("Unknown user")

        # Consumir el challenge (one-shot)
        challenge = await self.challenges.consume(challenge_id)
        if challenge is None or challenge.user_id != user.id:
            raise ValueError("Challenge invalid, expired, or already used")

        # Cargar template activo
        tpl_data = await self.templates.get_active(user.id)
        if tpl_data is None:
            raise ValueError("No active voice template enrolled for this user")
        template, centroid = tpl_data

        # ---------------- Pipeline ----------------

        # 1. Verificar liveness ANTES de tocar el audio (ultrasónico está
        #    en >17kHz, debe estar presente en el audio raw).
        verifier = UltrasonicChallengeVerifier(target_sample_rate=sample_rate)
        is_live, snr_ultra = verifier.verify(
            audio_high_sr=audio_high_sr,
            sample_rate=sample_rate,
            expected_freq_hz=challenge.ultrasonic_freq_hz,
        )

        # 2. Preprocesar (downsample 16k, dénoise, normalizar)
        audio_16k, snr_db = preprocess_audio_pipeline(
            audio_high_sr, sample_rate, target_sr=self.settings.target_sample_rate
        )
        voiced = apply_vad(audio_16k, self.settings.target_sample_rate)
        if voiced is None:
            voiced = audio_16k  # last resort

        duration = voiced.shape[0] / self.settings.target_sample_rate

        # 3. Anti-spoof
        cm_score = self.registry.models.aasist.score(voiced)

        # 4. Speaker embedding
        candidate = self.registry.models.ecapa.embed(voiced)

        # 5. Scoring: coseno + PLDA + AS-norm
        raw_cos = float(centroid @ candidate)
        plda_score = self.registry.models.plda.llr(centroid, candidate)
        asnorm_score = None  # se usa cohort; ver below

        # 6. Si hay AS-Norm normalizer cargado, usarlo
        try:
            normalizer = getattr(self.registry, "asnorm", None)
            if normalizer is not None:
                asnorm_score = normalizer.normalize(plda_score, candidate, centroid)
        except Exception as e:
            logger.warning(f"AS-norm skipped: {e}")

        # 7. Decision
        ctx = DecisionInput(
            plda_score=plda_score,
            raw_cosine=raw_cos,
            asnorm_score=asnorm_score,
            enrolled_role=user.role_code,
            antispoof_score=cm_score,
            ultrasonic_snr_db=snr_ultra if sample_rate >= 44100 else None,
            asr_transcript=asr_transcript,
            asr_confidence=asr_confidence,
            expected_phrase=challenge.challenge_text.split(),
            audio_snr_db=snr_db,
            audio_duration_sec=duration,
            requested_role=user.role_code,  # 1:1 verification: requested == enrolled
            criticality=criticality,
        )
        decision = self.engine.decide(ctx)

        # 8. Persistir decisión
        log = await self.decisions.log(
            user_id=user.id,
            template_id=template.id,
            outcome=decision.outcome.value,
            plda_score=plda_score,
            raw_cosine=raw_cos,
            asnorm_score=asnorm_score,
            antispoof_score=cm_score,
            liveness_snr=snr_ultra,
            challenge_text=challenge.challenge_text,
            asr_transcript=asr_transcript,
            asr_confidence=asr_confidence,
            ecapa_model_version=self.registry.models.versions["ecapa"],
            aasist_model_version=self.registry.models.versions["aasist"],
            plda_model_version=self.registry.models.versions["plda"],
            request_id=request_id,
            client_cert_subject=client_cert_subject,
            surgery_session_id=surgery_session_id,
        )

        # 9. Touch template
        await self.templates.touch(template.id)

        # 10. Audit
        action = (
            AuditAction.VERIFICATION_SUCCESS
            if decision.accepted
            else AuditAction.VERIFICATION_FAILED
        )
        if decision.outcome == DecisionOutcome.REJECTED_SPOOF:
            action = AuditAction.SPOOFING_DETECTED
        elif decision.outcome == DecisionOutcome.REJECTED_LIVENESS:
            action = AuditAction.LIVENESS_FAILED

        await self._audit(
            actor=user_external_id,
            action=action,
            target=str(template.id),
            outcome=decision.outcome.value,
            payload={
                "request_id": request_id,
                "criticality": criticality.value,
                "surgery_session_id": surgery_session_id,
                "decision_id": str(log.id),
                "scores": {
                    "plda": plda_score,
                    "raw_cosine": raw_cos,
                    "asnorm": asnorm_score,
                    "antispoof": cm_score,
                    "ultrasonic_snr": snr_ultra,
                },
                "thresholds": decision.thresholds_used,
            },
        )

        return VerificationResult(
            accepted=decision.accepted,
            outcome=decision.outcome.value,
            confidence=decision.final_confidence,
            reasons=decision.reasons,
            decision_id=log.id,
        )

    # ------------------------------------------------------------------
    async def _audit(self, **kwargs) -> None:
        last = await self.audit.get_last()
        seq = (last.sequence + 1) if last else 1
        prev_hash = last.entry_hash if last else "GENESIS"
        entry = build_audit_entry(sequence=seq, prev_hash=prev_hash, **kwargs)
        await self.audit.append(entry)
