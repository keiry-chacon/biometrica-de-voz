"""
Configuración centralizada del sistema.

Todas las variables sensibles vienen de variables de entorno o de un secret
manager. Nada de credenciales hardcoded. En producción, los valores se inyectan
vía Kubernetes Secrets o AWS Secrets Manager.
"""
from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configuración tipada del servicio."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="SGCQ_",
        case_sensitive=False,
        extra="ignore",
    )

    # === Service ===
    service_name: str = "sgcq-voice-biometrics"
    environment: Literal["development", "staging", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # === API ===
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_workers: int = 4
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:8080", "http://127.0.0.1:8080", "https://sgcq.local"])

    # === Auth ===
    jwt_secret: SecretStr = SecretStr("change-me-in-production-this-must-be-from-secrets-manager")
    jwt_algorithm: str = "HS256"
    jwt_expiration_minutes: int = 15
    require_mtls: bool = True

    # === Database ===
    database_url: SecretStr = SecretStr(
        "postgresql+asyncpg://sgcq:sgcq@localhost:5432/sgcq_voice"
    )
    database_pool_size: int = 20
    database_max_overflow: int = 10

    # === Redis ===
    redis_url: SecretStr = SecretStr("redis://localhost:6379/0")
    rate_limit_per_minute: int = 30  # auth attempts/user/min
    challenge_ttl_seconds: int = 30   # challenges expire fast

    # === Crypto / KMS ===
    kms_provider: Literal["aws", "gcp", "vault", "local"] = "local"
    kms_key_id: str = "alias/sgcq-voice-templates"
    # Solo se usa cuando kms_provider="local" (desarrollo). En producción
    # la master key vive en un HSM/KMS.
    local_master_key: SecretStr = SecretStr(
        "0000000000000000000000000000000000000000000000000000000000000000"  # 32 bytes hex
    )

    # === Biometric thresholds ===
    # Umbral final calibrado por EER sobre datos del hospital. Se actualiza
    # via training/calibrate_threshold.py y se guarda en model registry.
    speaker_threshold_eer: float = 0.42       # PLDA log-likelihood ratio @ EER
    speaker_threshold_strict: float = 0.65    # Para operaciones críticas
    antispoof_threshold: float = 0.85         # CM score: 1 = bonafide, 0 = spoof
    min_audio_duration_sec: float = 1.5
    max_audio_duration_sec: float = 10.0
    target_sample_rate: int = 16000

    # === Models ===
    model_registry_uri: str = "http://mlflow:5000"
    ecapa_model_version: str = "2.3.0"
    aasist_model_version: str = "1.1.0"
    plda_model_version: str = "1.0.0"

    # === Audit & Compliance ===
    audit_log_enabled: bool = True
    audit_signing_key: SecretStr = SecretStr("change-me-audit-signing-key")
    retain_decisions_days: int = 2555  # 7 años, requerimiento clínico
    require_consent: bool = True

    # === Observability ===
    metrics_enabled: bool = True
    tracing_enabled: bool = True
    otlp_endpoint: str = "http://otel-collector:4317"

    @field_validator("local_master_key")
    @classmethod
    def _check_master_key(cls, v: SecretStr) -> SecretStr:
        raw = v.get_secret_value()
        if len(bytes.fromhex(raw)) != 32:
            raise ValueError("local_master_key must be 32 bytes (64 hex chars)")
        return v

    @field_validator("environment")
    @classmethod
    def _prod_sanity(cls, v: str, info) -> str:
        # En producción, no permitir defaults inseguros.
        if v == "production":
            data = info.data
            if data.get("jwt_secret") and "change-me" in data["jwt_secret"].get_secret_value():
                raise ValueError("Cannot use default jwt_secret in production")
        return v


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Singleton. La caché evita re-leer env en cada request."""
    return Settings()
