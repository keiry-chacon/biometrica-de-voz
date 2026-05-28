"""
Tests del audit log inmutable.

Valida:
  - Hash chain íntegra detecta cualquier tampering
  - Cualquier mutación en cualquier campo se detecta
  - HMAC se verifica con la signing key correcta
"""
from __future__ import annotations

import os

os.environ.setdefault("SGCQ_LOCAL_MASTER_KEY",
                      "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef")
os.environ.setdefault("SGCQ_AUDIT_SIGNING_KEY", "test-audit-signing-key")
os.environ.setdefault("SGCQ_JWT_SECRET", "test-jwt-secret-for-testing-only")

from app.core.audit import AuditAction, build_audit_entry, verify_chain
from app.core.config import get_settings


def _key() -> bytes:
    return get_settings().audit_signing_key.get_secret_value().encode()


def _build_chain(n: int = 5) -> list[dict]:
    entries: list[dict] = []
    prev = "GENESIS"
    for i in range(n):
        e = build_audit_entry(
            actor=f"user-{i}",
            action=AuditAction.VERIFICATION_SUCCESS,
            target=f"template-{i}",
            outcome="accepted",
            payload={"score": 0.9 + i * 0.01},
            prev_hash=prev,
            sequence=i + 1,
        )
        entries.append(e)
        prev = e["entry_hash"]
    return entries


def test_chain_valid_when_untouched():
    entries = _build_chain(10)
    ok, broken = verify_chain(entries, _key())
    assert ok
    assert broken == []


def test_chain_detects_payload_tampering():
    entries = _build_chain(5)
    entries[2]["payload"] = {"score": 0.99}   # alguien modificó el score
    ok, broken = verify_chain(entries, _key())
    assert not ok
    assert 2 in broken


def test_chain_detects_actor_tampering():
    entries = _build_chain(5)
    entries[1]["actor"] = "evil-user"
    ok, broken = verify_chain(entries, _key())
    assert not ok
    assert 1 in broken


def test_chain_detects_broken_link():
    entries = _build_chain(5)
    entries[3]["prev_hash"] = "0" * 64
    ok, broken = verify_chain(entries, _key())
    assert not ok
    assert 3 in broken


def test_chain_detects_hmac_tampering():
    entries = _build_chain(5)
    entries[0]["hmac"] = "0" * 64
    ok, broken = verify_chain(entries, _key())
    assert not ok
    assert 0 in broken


def test_wrong_key_invalidates_chain():
    entries = _build_chain(3)
    ok, broken = verify_chain(entries, b"a-completely-different-key")
    assert not ok
    assert len(broken) == 3
