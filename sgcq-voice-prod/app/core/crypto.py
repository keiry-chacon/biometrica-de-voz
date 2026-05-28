"""
Criptografía para embeddings y otros datos sensibles.

Diseño:
  - Cada embedding se cifra con AES-256-GCM usando una Data Encryption Key (DEK).
  - La DEK se deriva de la Master Key (en KMS) usando HKDF + user_id como info.
  - La DEK nunca se persiste. Se deriva on-demand.
  - Solo lo cifrado se guarda en la BD; un dump de BD no expone embeddings.

Esto es **envelope encryption** clásica adaptada a biometría.
"""
from __future__ import annotations

import base64
import os
import secrets
from dataclasses import dataclass

import numpy as np
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives import hashes

from app.core.config import get_settings


@dataclass(frozen=True)
class EncryptedBlob:
    """Estructura serializable de un secreto cifrado."""

    ciphertext: bytes
    nonce: bytes
    aad: bytes        # additional authenticated data (e.g. user_id)
    kms_key_id: str   # cuál master key se usó (rotación)

    def to_dict(self) -> dict:
        return {
            "ciphertext": base64.b64encode(self.ciphertext).decode(),
            "nonce": base64.b64encode(self.nonce).decode(),
            "aad": base64.b64encode(self.aad).decode(),
            "kms_key_id": self.kms_key_id,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "EncryptedBlob":
        return cls(
            ciphertext=base64.b64decode(d["ciphertext"]),
            nonce=base64.b64decode(d["nonce"]),
            aad=base64.b64decode(d["aad"]),
            kms_key_id=d["kms_key_id"],
        )


class MasterKeyProvider:
    """
    Abstracción del KMS. En producción usa AWS KMS / GCP KMS / Vault.
    En desarrollo usa una key local (NO hacer en prod).
    """

    def __init__(self) -> None:
        self._settings = get_settings()
        self._provider = self._settings.kms_provider
        self._kms_key_id = self._settings.kms_key_id

    def get_master_key(self) -> bytes:
        """
        Devuelve la master key plaintext. En producción esto solo pasa dentro
        del contexto del KMS (decrypt envelope) o nunca: las operaciones
        criptográficas se delegan al KMS. Aquí simplificamos para legibilidad.
        """
        if self._provider == "local":
            return bytes.fromhex(self._settings.local_master_key.get_secret_value())

        if self._provider == "aws":
            import boto3
            kms = boto3.client("kms")
            # En producción usaríamos kms.generate_data_key() y guardaríamos
            # solo la CiphertextBlob, descifrando on-demand.
            resp = kms.generate_data_key(
                KeyId=self._kms_key_id, KeySpec="AES_256"
            )
            return resp["Plaintext"]

        if self._provider == "vault":
            import hvac
            client = hvac.Client()
            resp = client.secrets.transit.generate_data_key(
                name=self._kms_key_id, key_type="aes256-gcm96"
            )
            return base64.b64decode(resp["data"]["plaintext"])

        if self._provider == "gcp":
            # google-cloud-kms equivalent
            raise NotImplementedError("GCP KMS not configured in this build")

        raise ValueError(f"Unknown KMS provider: {self._provider}")

    @property
    def key_id(self) -> str:
        return self._kms_key_id


# Singleton perezoso
_provider: MasterKeyProvider | None = None


def get_provider() -> MasterKeyProvider:
    global _provider
    if _provider is None:
        _provider = MasterKeyProvider()
    return _provider


def derive_user_key(user_id: str, master_key: bytes | None = None) -> bytes:
    """
    Deriva una DEK de 32 bytes por usuario usando HKDF.
    `user_id` se pasa como `info` para que cada usuario tenga una DEK distinta
    incluso con la misma master key.
    """
    if master_key is None:
        master_key = get_provider().get_master_key()

    hkdf = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=None,  # master key ya es high-entropy
        info=f"sgcq-voice-template:{user_id}".encode(),
    )
    return hkdf.derive(master_key)


def encrypt_embedding(embedding: np.ndarray, user_id: str) -> EncryptedBlob:
    """
    Cifra un vector embedding con AES-256-GCM.

    El embedding se serializa como float32 little-endian. El user_id se usa
    como AAD (autentica pero no cifra), así un atacante no puede mezclar
    embeddings entre usuarios sin que se note al descifrar.
    """
    if embedding.dtype != np.float32:
        embedding = embedding.astype(np.float32)

    plaintext = embedding.tobytes(order="C")
    key = derive_user_key(user_id)
    nonce = secrets.token_bytes(12)  # 96 bits, recomendado para GCM
    aad = user_id.encode()

    aesgcm = AESGCM(key)
    ciphertext = aesgcm.encrypt(nonce, plaintext, aad)

    return EncryptedBlob(
        ciphertext=ciphertext,
        nonce=nonce,
        aad=aad,
        kms_key_id=get_provider().key_id,
    )


def decrypt_embedding(blob: EncryptedBlob, user_id: str, expected_dim: int = 192) -> np.ndarray:
    """
    Descifra un embedding. Verifica AAD (user_id) y reconstruye float32.
    Si alguien intentó cambiar el user_id, AESGCM lanza InvalidTag.
    """
    if blob.aad != user_id.encode():
        # Defensa en profundidad. AESGCM ya lo detectaría.
        raise ValueError("AAD mismatch: this blob was encrypted for a different user")

    key = derive_user_key(user_id)
    aesgcm = AESGCM(key)
    plaintext = aesgcm.decrypt(blob.nonce, blob.ciphertext, blob.aad)

    arr = np.frombuffer(plaintext, dtype=np.float32)
    if arr.shape[0] != expected_dim:
        raise ValueError(
            f"Decrypted embedding has wrong shape: {arr.shape}, expected ({expected_dim},)"
        )
    return arr.copy()  # frombuffer da read-only


def secure_compare(a: bytes, b: bytes) -> bool:
    """Constant-time comparison para evitar timing attacks."""
    return secrets.compare_digest(a, b)


def generate_audit_hmac(message: bytes, signing_key: bytes) -> bytes:
    """HMAC-SHA256 para firmar entradas de audit log."""
    from cryptography.hazmat.primitives import hmac as _hmac

    h = _hmac.HMAC(signing_key, hashes.SHA256())
    h.update(message)
    return h.finalize()
