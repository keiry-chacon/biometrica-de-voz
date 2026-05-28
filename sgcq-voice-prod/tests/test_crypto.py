"""
Tests del módulo de criptografía.

Valida:
  - Round-trip de embeddings cifrados
  - Cambiar el user_id (AAD) hace fallar el descifrado
  - Modificar cualquier byte del ciphertext hace fallar el descifrado
  - DEKs distintas por usuario
"""
from __future__ import annotations

import os

import numpy as np
import pytest

# Configurar entorno antes de importar
os.environ.setdefault("SGCQ_LOCAL_MASTER_KEY",
                      "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef")
os.environ.setdefault("SGCQ_AUDIT_SIGNING_KEY", "test-audit-key")
os.environ.setdefault("SGCQ_JWT_SECRET", "test-jwt-secret-for-testing-only")

from cryptography.exceptions import InvalidTag

from app.core.crypto import (
    EncryptedBlob,
    decrypt_embedding,
    derive_user_key,
    encrypt_embedding,
)


def _random_emb(dim: int = 192) -> np.ndarray:
    rng = np.random.default_rng(42)
    v = rng.standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


def test_roundtrip_192d():
    user_id = "user-abc-123"
    emb = _random_emb()
    blob = encrypt_embedding(emb, user_id)
    out = decrypt_embedding(blob, user_id)
    np.testing.assert_allclose(out, emb, rtol=1e-6)


def test_aad_mismatch_rejected():
    emb = _random_emb()
    blob = encrypt_embedding(emb, "user-A")
    with pytest.raises(ValueError, match="AAD mismatch"):
        decrypt_embedding(blob, "user-B")


def test_ciphertext_tampering_detected():
    emb = _random_emb()
    blob = encrypt_embedding(emb, "user-A")
    tampered = EncryptedBlob(
        ciphertext=bytearray(blob.ciphertext)[:-1] + b"\x00",
        nonce=blob.nonce,
        aad=blob.aad,
        kms_key_id=blob.kms_key_id,
    )
    with pytest.raises(InvalidTag):
        decrypt_embedding(tampered, "user-A")


def test_distinct_deks_per_user():
    k1 = derive_user_key("alice")
    k2 = derive_user_key("bob")
    k3 = derive_user_key("alice")
    assert k1 != k2
    assert k1 == k3
    assert len(k1) == 32


def test_blob_serialization_roundtrip():
    emb = _random_emb()
    blob = encrypt_embedding(emb, "user-x")
    d = blob.to_dict()
    blob2 = EncryptedBlob.from_dict(d)
    assert blob.ciphertext == blob2.ciphertext
    assert blob.nonce == blob2.nonce
    assert blob.aad == blob2.aad


def test_dim_mismatch_rejected_on_decrypt():
    emb = _random_emb(192)
    blob = encrypt_embedding(emb, "user-x")
    with pytest.raises(ValueError, match="wrong shape"):
        decrypt_embedding(blob, "user-x", expected_dim=256)
