"""
Audit log inmutable con hash-chain.

Requerimientos para entornos clínicos (Ley 8968 CR, HIPAA, GDPR):
  - Cada acceso/decisión queda registrado.
  - Los registros NO pueden modificarse retroactivamente.
  - Debe ser detectable cualquier alteración de la cadena.
  - Cada registro está firmado.

Diseño:
  - Cada entry contiene: timestamp, actor, action, target, payload_hash, prev_hash, hmac.
  - prev_hash apunta al hash del entry anterior (linked-list hash-chain estilo blockchain).
  - hmac firma el entry completo con una signing key del KMS.
  - Modificar un entry pasado romper la cadena: detectable on-read.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from app.core.config import get_settings
from app.core.crypto import generate_audit_hmac


class AuditAction(str, Enum):
    """Tipos de eventos auditables. Cerrado a propósito."""

    ENROLLMENT_STARTED = "enrollment.started"
    ENROLLMENT_COMPLETED = "enrollment.completed"
    ENROLLMENT_FAILED = "enrollment.failed"

    VERIFICATION_ATTEMPTED = "verification.attempted"
    VERIFICATION_SUCCESS = "verification.success"
    VERIFICATION_FAILED = "verification.failed"

    SPOOFING_DETECTED = "antispoof.spoof_detected"
    LIVENESS_FAILED = "liveness.failed"

    TEMPLATE_CREATED = "template.created"
    TEMPLATE_UPDATED = "template.updated"
    TEMPLATE_DELETED = "template.deleted"   # derecho al olvido
    TEMPLATE_EXPORTED = "template.exported"  # nunca debería pasar; alerta

    CONSENT_GRANTED = "consent.granted"
    CONSENT_REVOKED = "consent.revoked"

    ADMIN_ACCESS = "admin.access"
    KEY_ROTATED = "kms.key_rotated"
    MODEL_DEPLOYED = "model.deployed"


def _canonical_json(payload: dict[str, Any]) -> bytes:
    """JSON canónico (keys ordenadas, sin espacios) para hashing reproducible."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()


def compute_entry_hash(entry: dict[str, Any]) -> str:
    """
    SHA-256 hex del entry, excluyendo `hmac` y `entry_hash` (ambos derivados
    del propio cómputo, no son parte del payload firmado).
    """
    payload = {k: v for k, v in entry.items() if k not in ("hmac", "entry_hash")}
    digest = hashlib.sha256(_canonical_json(payload)).hexdigest()
    return digest


def sign_entry(entry: dict[str, Any]) -> str:
    """HMAC-SHA256 del entry. Hex."""
    settings = get_settings()
    key = settings.audit_signing_key.get_secret_value().encode()
    entry_hash = compute_entry_hash(entry)
    return generate_audit_hmac(entry_hash.encode(), key).hex()


def build_audit_entry(
    *,
    actor: str,
    action: AuditAction,
    target: str | None,
    outcome: str,
    payload: dict[str, Any] | None,
    prev_hash: str,
    sequence: int,
) -> dict[str, Any]:
    """
    Construye un entry de audit listo para persistir.

    Reglas:
      - `actor`: user_id pseudonimizado, NUNCA nombre real.
      - `target`: id del recurso afectado (template_id, user_id, etc).
      - `payload`: contexto adicional. Si trae datos sensibles, deben estar
        ya pseudonimizados/hasheados antes de llegar acá.
    """
    entry = {
        "sequence": sequence,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "actor": actor,
        "action": action.value,
        "target": target,
        "outcome": outcome,
        "payload": payload or {},
        "prev_hash": prev_hash,
    }
    entry["entry_hash"] = compute_entry_hash(entry)
    entry["hmac"] = sign_entry(entry)
    return entry


def verify_chain(entries: list[dict[str, Any]], signing_key: bytes) -> tuple[bool, list[int]]:
    """
    Verifica integridad de un chunk del audit log.

    Devuelve (ok, broken_indices). Si la cadena es íntegra, broken_indices
    está vacío. Si hay tampering, indica dónde se rompió.
    """
    broken: list[int] = []
    prev_hash = "GENESIS" if not entries else entries[0].get("prev_hash", "GENESIS")

    for i, entry in enumerate(entries):
        # 1) prev_hash debe coincidir con el entry_hash del anterior
        expected_prev = "GENESIS" if i == 0 else entries[i - 1]["entry_hash"]
        if entry.get("prev_hash") != expected_prev:
            broken.append(i)
            continue

        # 2) entry_hash debe ser reproducible
        recomputed = compute_entry_hash(entry)
        if recomputed != entry.get("entry_hash"):
            broken.append(i)
            continue

        # 3) hmac debe verificar
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives import hmac as _hmac

        h = _hmac.HMAC(signing_key, hashes.SHA256())
        h.update(entry["entry_hash"].encode())
        expected_mac = h.finalize().hex()
        if expected_mac != entry.get("hmac"):
            broken.append(i)

    return (len(broken) == 0, broken)
