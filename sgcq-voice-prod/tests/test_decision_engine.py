"""
Tests del Decision Engine.

Cubre las reglas más críticas: cada falla debe producir el outcome correcto
con razón legible, y solo la combinación correcta acepta.
"""
from __future__ import annotations

import os

os.environ.setdefault("SGCQ_LOCAL_MASTER_KEY",
                      "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef")
os.environ.setdefault("SGCQ_AUDIT_SIGNING_KEY", "test-audit-signing-key")
os.environ.setdefault("SGCQ_JWT_SECRET", "test-jwt-secret-for-testing-only")

from app.services.decision_engine import (
    DecisionEngine,
    DecisionInput,
    DecisionOutcome,
    OperationCriticality,
)


def _good_ctx(**overrides) -> DecisionInput:
    base = dict(
        plda_score=1.5,
        raw_cosine=0.85,
        asnorm_score=0.9,
        enrolled_role="SURG",
        antispoof_score=0.98,
        ultrasonic_snr_db=20.0,
        asr_transcript="verde uno montaña",
        asr_confidence=0.92,
        expected_phrase=["verde", "uno", "montaña"],
        audio_snr_db=22.0,
        audio_duration_sec=3.0,
        requested_role="SURG",
        criticality=OperationCriticality.STANDARD,
    )
    base.update(overrides)
    return DecisionInput(**base)


def test_happy_path_accepted():
    res = DecisionEngine().decide(_good_ctx())
    assert res.accepted is True
    assert res.outcome == DecisionOutcome.ACCEPTED


def test_low_quality_rejected_short_audio():
    res = DecisionEngine().decide(_good_ctx(audio_duration_sec=0.5))
    assert not res.accepted
    assert res.outcome == DecisionOutcome.REJECTED_QUALITY
    assert "demasiado corto" in res.reasons[0]


def test_spoof_rejected():
    res = DecisionEngine().decide(_good_ctx(antispoof_score=0.20))
    assert not res.accepted
    assert res.outcome == DecisionOutcome.REJECTED_SPOOF


def test_liveness_rejected_low_ultrasonic_snr():
    res = DecisionEngine().decide(_good_ctx(ultrasonic_snr_db=5.0))
    assert not res.accepted
    assert res.outcome == DecisionOutcome.REJECTED_LIVENESS


def test_liveness_skipped_when_low_sample_rate():
    # ultrasonic_snr_db=None simula audio a 16 kHz (no se pudo verificar)
    res = DecisionEngine().decide(_good_ctx(ultrasonic_snr_db=None))
    assert res.accepted  # se acepta sin la check ultrasónica


def test_wrong_phrase_rejected():
    res = DecisionEngine().decide(_good_ctx(asr_transcript="azul dos puente"))
    assert not res.accepted
    assert res.outcome == DecisionOutcome.REJECTED_PHRASE


def test_phrase_match_handles_accents():
    res = DecisionEngine().decide(
        _good_ctx(
            asr_transcript="VERDE Uno Montaña.",
            expected_phrase=["verde", "uno", "montaña"],
        )
    )
    assert res.accepted


def test_phrase_match_handles_missing_accents():
    res = DecisionEngine().decide(
        _good_ctx(
            asr_transcript="verde uno montana",     # sin tilde
            expected_phrase=["verde", "uno", "montaña"],
        )
    )
    assert res.accepted


def test_speaker_threshold_rejection():
    res = DecisionEngine().decide(_good_ctx(asnorm_score=0.0, plda_score=0.0))
    assert not res.accepted
    assert res.outcome == DecisionOutcome.REJECTED_THRESHOLD


def test_critical_uses_strict_threshold():
    # Score 0.50 → pasa STANDARD (umbral default 0.42) pero NO CRITICAL (0.65)
    std = DecisionEngine().decide(
        _good_ctx(asnorm_score=0.50, plda_score=0.50, criticality=OperationCriticality.STANDARD)
    )
    crit = DecisionEngine().decide(
        _good_ctx(asnorm_score=0.50, plda_score=0.50, criticality=OperationCriticality.CRITICAL)
    )
    assert std.accepted
    assert not crit.accepted


def test_role_mismatch_rejected():
    res = DecisionEngine().decide(
        _good_ctx(enrolled_role="SURG", requested_role="ANES")
    )
    assert not res.accepted
    assert res.outcome == DecisionOutcome.REJECTED_ROLE_MISMATCH


def test_low_asr_confidence_rejected():
    res = DecisionEngine().decide(_good_ctx(asr_confidence=0.20))
    assert not res.accepted
    assert res.outcome == DecisionOutcome.REJECTED_PHRASE


def test_first_failure_short_circuits():
    """Si calidad falla, no se evalúan más reglas."""
    res = DecisionEngine().decide(
        _good_ctx(
            audio_duration_sec=0.5,         # falla calidad
            antispoof_score=0.20,           # también fallaría si llegáramos
            asr_transcript="incorrect",     # también fallaría
        )
    )
    assert res.outcome == DecisionOutcome.REJECTED_QUALITY
    assert len(res.reasons) == 1
