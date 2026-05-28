"""
Model Registry: carga, versionado, blue/green deployment de modelos.

Wrapper sobre MLflow. Permite:
  - Cargar un modelo por versión exacta o por stage (Production/Staging)
  - Cachear modelos en memoria
  - Health check (¿el modelo cargado responde?)
  - Rollback rápido cambiando una variable de entorno
"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Any

from app.core.config import get_settings
from app.models.aasist import AASISTDetector
from app.models.ecapa_tdnn import ECAPAEmbedder
from app.models.plda import TwoCovPLDA

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LoadedModels:
    """Conjunto de modelos cargados, snapshot inmutable."""

    ecapa: ECAPAEmbedder
    aasist: AASISTDetector
    plda: TwoCovPLDA
    versions: dict[str, str]


class ModelRegistry:
    """
    Singleton thread-safe. Carga los 3 modelos al startup.
    Reload sin downtime: swap atómico del dataclass.
    """

    _instance: "ModelRegistry | None" = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._models = None
                    cls._instance._reload_lock = threading.Lock()
        return cls._instance

    def load(self) -> None:
        """Carga inicial. Llamar en startup."""
        settings = get_settings()
        with self._reload_lock:
            self._models = self._load_all(settings)
            logger.info(
                "Models loaded",
                extra={"versions": self._models.versions},
            )

    def reload(self, ecapa_version: str | None = None, aasist_version: str | None = None) -> None:
        """
        Recarga modelos (para blue/green). Swap atómico al final.
        """
        settings = get_settings()
        # Crear nuevos antes de soltar los viejos
        new_models = self._load_all(
            settings,
            ecapa_version=ecapa_version,
            aasist_version=aasist_version,
        )
        with self._reload_lock:
            old = self._models
            self._models = new_models
        logger.info(
            "Models reloaded",
            extra={
                "old_versions": old.versions if old else None,
                "new_versions": new_models.versions,
            },
        )

    @property
    def models(self) -> LoadedModels:
        if self._models is None:
            raise RuntimeError("ModelRegistry not loaded. Call .load() at startup.")
        return self._models

    def health(self) -> dict[str, Any]:
        """Verifica que los modelos respondan a un input dummy."""
        import numpy as np

        if self._models is None:
            return {"ok": False, "reason": "not_loaded"}

        try:
            dummy_audio = np.zeros(16000 * 2, dtype=np.float32)
            dummy_audio += np.random.randn(*dummy_audio.shape).astype(np.float32) * 0.01

            _ = self._models.ecapa.embed(dummy_audio)
            _ = self._models.aasist.score(dummy_audio)
            # PLDA: comparar dos vectores aleatorios
            x1 = np.random.randn(192).astype(np.float32)
            x2 = np.random.randn(192).astype(np.float32)
            x1 /= np.linalg.norm(x1)
            x2 /= np.linalg.norm(x2)
            _ = self._models.plda.llr(x1, x2)

            return {"ok": True, "versions": self._models.versions}
        except Exception as e:
            logger.exception("Model health check failed")
            return {"ok": False, "reason": str(e)}

    # ------------------------------------------------------------------
    def _load_all(
        self,
        settings,
        ecapa_version: str | None = None,
        aasist_version: str | None = None,
    ) -> LoadedModels:
        ecapa_v = ecapa_version or settings.ecapa_model_version
        aasist_v = aasist_version or settings.aasist_model_version
        plda_v = settings.plda_model_version

        # Producción → MLflow. Local/test → speechbrain + onnx files.
        if settings.environment == "production":
            ecapa = ECAPAEmbedder.from_registry(
                f"models:/sgcq-ecapa/{ecapa_v}"
            )
            aasist = AASISTDetector.from_registry(
                f"models:/sgcq-aasist/{aasist_v}"
            )
            plda = TwoCovPLDA.load(f"/models/plda-{plda_v}.pkl")
        else:
            logger.warning("Loading models in dev mode (speechbrain pretrained)")
            ecapa = ECAPAEmbedder.from_speechbrain()
            # En dev, AASIST y PLDA pueden estar mockeados o ausentes;
            # cargarlos opcionalmente:
            try:
                aasist = AASISTDetector.from_onnx("./models_cache/aasist.onnx")
            except Exception:
                logger.warning("AASIST not available in dev; using fallback")
                aasist = _FallbackAASIST()
            try:
                plda = TwoCovPLDA.load("./models_cache/plda.pkl")
            except Exception:
                logger.warning("PLDA not available in dev; using identity")
                plda = _IdentityPLDA()

        return LoadedModels(
            ecapa=ecapa,
            aasist=aasist,
            plda=plda,
            versions={
                "ecapa": ecapa_v,
                "aasist": aasist_v,
                "plda": plda_v,
            },
        )


# ============================================================================
# Fallbacks (solo para dev/test)
# ============================================================================

class _FallbackAASIST:
    """Mock que aprueba todo. NO usar en producción."""

    def score(self, audio, sample_rate=16000):
        return 0.99


class _IdentityPLDA:
    """Devuelve coseno simple como LLR. NO usar en producción."""

    def llr(self, x1, x2):
        import numpy as np
        return float(np.dot(x1, x2))

    def llr_batch(self, test, enrolls):
        import numpy as np
        return (enrolls @ test).astype(np.float32)
