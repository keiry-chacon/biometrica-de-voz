"""
Decision engine: la cabeza del sistema.

Recibe scores parciales de los distintos motores (PLDA, AS-Norm, AASIST,
liveness ultrasónico, ASR de la frase desafío) y produce una decisión
final con razón.

Diseño:
  - Reglas explícitas, no un score combinado opaco. La auditoría exige saber
    POR QUÉ se aceptó o rechazó.
  - Defensa en profundidad: cualquier check fallido = rechazo.
  - Operations críticas (firma de tarjetas controladas) usan threshold strict.
"""
from __future__ import annotations

import logging
import unicodedata
from dataclasses import dataclass
from enum import Enum

from app.core.config import get_settings

logger = logging.getLogger(__name__)


class DecisionOutcome(str, Enum):
    ACCEPTED = "accepted"
    REJECTED_THRESHOLD = "rejected_threshold"
    REJECTED_SPOOF = "rejected_spoof"
    REJECTED_LIVENESS = "rejected_liveness"
    REJECTED_PHRASE = "rejected_phrase"
    REJECTED_ROLE_MISMATCH = "rejected_role_mismatch"
    REJECTED_QUALITY = "rejected_quality"


class OperationCriticality(str, Enum):
    STANDARD = "standard"
    CRITICAL = "critical"      # firma de narcóticos, autorización de quirófano


@dataclass(frozen=True)
class DecisionInput:
    """Todos los scores parciales más contexto."""

    # Speaker
    plda_score: float
    raw_cosine: float
    asnorm_score: float | None
    enrolled_role: str

    # Anti-spoofing
    antispoof_score: float           # 0..1, 1=bonafide

    # Liveness ultrasónico
    ultrasonic_snr_db: float | None  # None si sample_rate insuficiente

    # ASR
    asr_transcript: str
    asr_confidence: float
    expected_phrase: list[str]

    # Calidad de audio
    audio_snr_db: float
    audio_duration_sec: float

    # Contexto
    requested_role: str
    criticality: OperationCriticality = OperationCriticality.STANDARD


@dataclass(frozen=True)
class DecisionResult:
    """Resultado completo de la decisión."""

    outcome: DecisionOutcome
    accepted: bool
    final_confidence: float          # [0,1] útil para UI
    reasons: list[str]               # detalle humano-legible
    thresholds_used: dict[str, float]


class DecisionEngine:
    """
    Aplica las reglas en orden estricto. La primera que falla determina
    el outcome.

    Orden:
      1. Calidad de audio (SNR, duración)
      2. Anti-spoofing (AASIST)
      3. Liveness ultrasónico (si capturado a >=44.1kHz)
      4. Frase desafío (ASR match)
      5. Speaker (PLDA + AS-norm, considerando criticality)
      6. Rol coincide
    """

    def __init__(self):
        self.settings = get_settings()

    def decide(self, ctx: DecisionInput) -> DecisionResult:
        reasons: list[str] = []
        thresholds: dict[str, float] = {}

        # ---------------- 1. Calidad ----------------
        if ctx.audio_duration_sec < self.settings.min_audio_duration_sec:
            reasons.append(
                f"audio demasiado corto: {ctx.audio_duration_sec:.2f}s "
                f"< {self.settings.min_audio_duration_sec}s"
            )
            return DecisionResult(
                outcome=DecisionOutcome.REJECTED_QUALITY,
                accepted=False,
                final_confidence=0.0,
                reasons=reasons,
                thresholds_used=thresholds,
            )

        if ctx.audio_snr_db < 5.0:
            reasons.append(f"SNR demasiado bajo: {ctx.audio_snr_db:.1f} dB")
            return DecisionResult(
                outcome=DecisionOutcome.REJECTED_QUALITY,
                accepted=False,
                final_confidence=0.0,
                reasons=reasons,
                thresholds_used=thresholds,
            )

        # ---------------- 2. Anti-spoofing ----------------
        thresholds["antispoof"] = self.settings.antispoof_threshold
        if ctx.antispoof_score < self.settings.antispoof_threshold:
            reasons.append(
                f"AASIST score {ctx.antispoof_score:.3f} bajo el umbral "
                f"{self.settings.antispoof_threshold} (posible replay/synthesis)"
            )
            return DecisionResult(
                outcome=DecisionOutcome.REJECTED_SPOOF,
                accepted=False,
                final_confidence=0.0,
                reasons=reasons,
                thresholds_used=thresholds,
            )

        # ---------------- 3. Liveness ultrasónico ----------------
        if ctx.ultrasonic_snr_db is not None:
            thresholds["ultrasonic_snr"] = 12.0
            if ctx.ultrasonic_snr_db < 12.0:
                reasons.append(
                    f"Tono ultrasónico no detectado (SNR={ctx.ultrasonic_snr_db:.1f} dB). "
                    f"Posible replay desde grabación previa."
                )
                return DecisionResult(
                    outcome=DecisionOutcome.REJECTED_LIVENESS,
                    accepted=False,
                    final_confidence=0.0,
                    reasons=reasons,
                    thresholds_used=thresholds,
                )

        # ---------------- 4. Frase desafío ----------------
        if not self._phrase_matches(ctx.asr_transcript, ctx.expected_phrase):
            reasons.append(
                f"Frase incorrecta. Esperada: '{' '.join(ctx.expected_phrase)}'. "
                f"Reconocida: '{ctx.asr_transcript}'"
            )
            return DecisionResult(
                outcome=DecisionOutcome.REJECTED_PHRASE,
                accepted=False,
                final_confidence=0.0,
                reasons=reasons,
                thresholds_used=thresholds,
            )

        if ctx.asr_confidence < 0.45:
            reasons.append(
                f"ASR confidence baja ({ctx.asr_confidence:.2f}); "
                f"frase no se reconoció con fiabilidad"
            )
            return DecisionResult(
                outcome=DecisionOutcome.REJECTED_PHRASE,
                accepted=False,
                final_confidence=0.0,
                reasons=reasons,
                thresholds_used=thresholds,
            )

        # ---------------- 5. Speaker (PLDA + AS-norm) ----------------
        # Para criticality CRITICAL usamos el umbral strict.
        spk_threshold = (
            self.settings.speaker_threshold_strict
            if ctx.criticality == OperationCriticality.CRITICAL
            else self.settings.speaker_threshold_eer
        )
        thresholds["speaker"] = spk_threshold

        # Usamos AS-norm si está disponible (mejor), sino PLDA puro.
        speaker_score = ctx.asnorm_score if ctx.asnorm_score is not None else ctx.plda_score

        if speaker_score < spk_threshold:
            reasons.append(
                f"Score de hablante {speaker_score:.3f} bajo el umbral "
                f"{spk_threshold} para criticidad {ctx.criticality.value}"
            )
            return DecisionResult(
                outcome=DecisionOutcome.REJECTED_THRESHOLD,
                accepted=False,
                final_confidence=self._sigmoid(speaker_score - spk_threshold),
                reasons=reasons,
                thresholds_used=thresholds,
            )

        # ---------------- 6. Rol ----------------
        if ctx.enrolled_role != ctx.requested_role:
            reasons.append(
                f"Voz coincide con rol {ctx.enrolled_role}, "
                f"no con el solicitado {ctx.requested_role}"
            )
            return DecisionResult(
                outcome=DecisionOutcome.REJECTED_ROLE_MISMATCH,
                accepted=False,
                final_confidence=self._sigmoid(speaker_score - spk_threshold),
                reasons=reasons,
                thresholds_used=thresholds,
            )

        # ---------------- TODO PASA ----------------
        # final_confidence: combinación monotónica de scores principales,
        # mapeada a [0,1] para UI. NO se usa para decidir.
        final_conf = self._combine_confidence(
            speaker_score - spk_threshold,
            ctx.antispoof_score,
            ctx.asr_confidence,
        )
        reasons.append("Todas las validaciones aprobadas")

        return DecisionResult(
            outcome=DecisionOutcome.ACCEPTED,
            accepted=True,
            final_confidence=final_conf,
            reasons=reasons,
            thresholds_used=thresholds,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _normalize_text(s: str) -> str:
        """Sin acentos, lowercase, solo letras y números."""
        s = unicodedata.normalize("NFD", s)
        s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
        s = s.lower()
        return "".join(c if c.isalnum() or c.isspace() else " " for c in s)

    @classmethod
    def _phrase_matches(cls, transcript: str, expected_words: list[str]) -> bool:
        norm_t = cls._normalize_text(transcript)
        norm_words = [cls._normalize_text(w) for w in expected_words]
        return all(w in norm_t for w in norm_words)

    @staticmethod
    def _sigmoid(x: float) -> float:
        import math
        return 1.0 / (1.0 + math.exp(-x))

    @classmethod
    def _combine_confidence(
        cls,
        speaker_margin: float,
        antispoof: float,
        asr_conf: float,
    ) -> float:
        # Producto geométrico: si alguno baja, baja todo.
        spk = cls._sigmoid(speaker_margin)
        return float((spk * antispoof * asr_conf) ** (1 / 3))
