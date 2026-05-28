"""
SDK Python para integrar el servicio de biometría desde el SGCQ.

Uso típico desde el módulo de quirófano del SGCQ:

    from sgcq_voice_sdk import VoiceBiometricsClient

    client = VoiceBiometricsClient(
        base_url="https://voice.sgcq.internal",
        client_cert=("/etc/sgcq/tls/cert.pem", "/etc/sgcq/tls/key.pem"),
        jwt_token=token_provider,
    )

    # 1. Solicitar challenge
    chal = client.issue_challenge()
    print(f"Pida al usuario que diga: '{chal.text}'")
    print(f"El dispositivo debe emitir tono a {chal.ultrasonic_freq_hz} Hz")

    # 2. Grabar (con cualquier librería; aquí se asume bytes WAV)
    audio_bytes = capture_audio(seconds=4, rate=48000)
    asr_transcript, asr_conf = run_asr(audio_bytes)  # ASR local del SGCQ

    # 3. Verificar
    result = client.verify(
        challenge_id=chal.challenge_id,
        audio_wav_bytes=audio_bytes,
        sample_rate=48000,
        asr_transcript=asr_transcript,
        asr_confidence=asr_conf,
        criticality="critical",   # firma de narcóticos
        surgery_session_id="SX-2026-04532",
    )

    if result.accepted:
        proceed_with_signature()
    else:
        log_rejection(result.reasons)
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Callable, Literal

import httpx


@dataclass(frozen=True)
class Challenge:
    challenge_id: uuid.UUID
    text: str
    words: list[str]
    ultrasonic_freq_hz: float
    ultrasonic_phase: float
    expires_in_seconds: int


@dataclass(frozen=True)
class VerificationResult:
    accepted: bool
    outcome: str
    confidence: float
    reasons: list[str]
    decision_id: uuid.UUID


@dataclass(frozen=True)
class EnrollmentResult:
    template_id: uuid.UUID
    sample_count: int
    rejected_samples: int
    quality_score: float
    consistency_score: float
    ecapa_version: str


class VoiceBiometricsError(Exception):
    pass


class VoiceBiometricsClient:
    """Cliente sincrónico. Para asíncrono, usar `AsyncVoiceBiometricsClient`."""

    def __init__(
        self,
        base_url: str,
        client_cert: tuple[str, str] | None = None,
        ca_bundle: str | None = None,
        jwt_token: str | Callable[[], str] | None = None,
        timeout: float = 10.0,
    ):
        self._base = base_url.rstrip("/")
        self._token_provider = (
            jwt_token if callable(jwt_token) else (lambda: jwt_token) if jwt_token else None
        )
        self._client = httpx.Client(
            base_url=self._base,
            cert=client_cert,
            verify=ca_bundle if ca_bundle else True,
            timeout=timeout,
        )

    def _headers(self) -> dict[str, str]:
        h = {"Accept": "application/json"}
        if self._token_provider:
            tok = self._token_provider()
            if tok:
                h["Authorization"] = f"Bearer {tok}"
        return h

    # ------------------------------------------------------------------
    # ENROLLMENT
    # ------------------------------------------------------------------
    def grant_consent(self, consent_document_sha256: str) -> None:
        r = self._client.post(
            "/v1/enrollment/consent",
            json={"consent_document_hash": consent_document_sha256},
            headers=self._headers(),
        )
        self._raise_for(r)

    def enroll(
        self,
        audio_wav_files: list[bytes],
        role_code: Literal["SURG", "ANES", "NURS", "CLEAN", "TECH"],
    ) -> EnrollmentResult:
        files = [
            ("audio_files", (f"sample_{i}.wav", buf, "audio/wav"))
            for i, buf in enumerate(audio_wav_files)
        ]
        data = {"role_code": role_code}
        r = self._client.post(
            "/v1/enrollment/upload",
            files=files,
            data=data,
            headers=self._headers(),
        )
        self._raise_for(r)
        j = r.json()
        return EnrollmentResult(
            template_id=uuid.UUID(j["template_id"]),
            sample_count=j["sample_count"],
            rejected_samples=j["rejected_samples"],
            quality_score=j["quality_score"],
            consistency_score=j["consistency_score"],
            ecapa_version=j["ecapa_version"],
        )

    # ------------------------------------------------------------------
    # AUTHENTICATION
    # ------------------------------------------------------------------
    def issue_challenge(self) -> Challenge:
        r = self._client.post("/v1/auth/challenge", headers=self._headers())
        self._raise_for(r)
        j = r.json()
        return Challenge(
            challenge_id=uuid.UUID(j["challenge_id"]),
            text=j["text"],
            words=j["words"],
            ultrasonic_freq_hz=j["ultrasonic_freq_hz"],
            ultrasonic_phase=j["ultrasonic_phase"],
            expires_in_seconds=j["expires_in_seconds"],
        )

    def verify(
        self,
        challenge_id: uuid.UUID,
        audio_wav_bytes: bytes,
        sample_rate: int,
        asr_transcript: str,
        asr_confidence: float,
        criticality: Literal["standard", "critical"] = "standard",
        surgery_session_id: str | None = None,
    ) -> VerificationResult:
        files = {"audio": ("verify.wav", audio_wav_bytes, "audio/wav")}
        data = {
            "challenge_id": str(challenge_id),
            "asr_transcript": asr_transcript,
            "asr_confidence": str(asr_confidence),
            "sample_rate": str(sample_rate),
            "criticality": criticality,
        }
        if surgery_session_id:
            data["surgery_session_id"] = surgery_session_id

        r = self._client.post(
            "/v1/auth/verify",
            files=files,
            data=data,
            headers=self._headers(),
        )
        self._raise_for(r)
        j = r.json()
        return VerificationResult(
            accepted=j["accepted"],
            outcome=j["outcome"],
            confidence=j["confidence"],
            reasons=j["reasons"],
            decision_id=uuid.UUID(j["decision_id"]),
        )

    # ------------------------------------------------------------------
    # ADMIN
    # ------------------------------------------------------------------
    def delete_user(self, user_id: uuid.UUID, reason: str = "user_request") -> dict:
        r = self._client.request(
            "DELETE",
            f"/v1/admin/users/{user_id}",
            json={"reason": reason},
            headers=self._headers(),
        )
        self._raise_for(r)
        return r.json()

    # ------------------------------------------------------------------
    def close(self) -> None:
        self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    @staticmethod
    def _raise_for(r: httpx.Response) -> None:
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail", r.text)
            except Exception:
                detail = r.text
            raise VoiceBiometricsError(f"HTTP {r.status_code}: {detail}")
