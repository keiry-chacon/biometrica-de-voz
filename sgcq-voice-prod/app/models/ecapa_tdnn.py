"""
ECAPA-TDNN speaker embedding model.

ECAPA-TDNN (Emphasized Channel Attention, Propagation and Aggregation in
Time-Delay Neural Networks) es el estado del arte en speaker verification:
  - Paper: Desplanques et al. 2020 (Interspeech)
  - VoxCeleb1-O EER: 0.87% (sin score normalization), 0.69% con AS-norm
  - Salida: embedding de 192d, L2-normalizable

Esta implementación usa el modelo preentrenado de SpeechBrain (`spkrec-ecapa-voxceleb`)
y lo expone con una API limpia. Soporta:
  - Inferencia PyTorch (CPU/GPU) para entrenamiento y batch
  - Inferencia ONNX Runtime para latencia baja en producción
  - Carga desde MLflow Model Registry para versionado y rollback
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

import numpy as np
import torch

logger = logging.getLogger(__name__)

# Constantes del modelo
EMBEDDING_DIM = 192
INPUT_SAMPLE_RATE = 16000
MIN_INPUT_SAMPLES = INPUT_SAMPLE_RATE  # 1 segundo mínimo


class ECAPAEmbedder:
    """
    Extractor de embeddings ECAPA-TDNN.

    Uso:
        embedder = ECAPAEmbedder.from_registry("models:/ecapa/Production")
        emb = embedder.embed(audio_array)  # np.ndarray (192,)

    Thread-safe. Pesado en memoria (~85 MB), instanciar una vez y compartir.
    """

    def __init__(
        self,
        model: torch.nn.Module | None = None,
        onnx_session=None,
        device: str = "cpu",
        backend: Literal["torch", "onnx"] = "torch",
    ):
        self._model = model
        self._onnx = onnx_session
        self._device = device
        self._backend = backend

        if backend == "torch" and model is None:
            raise ValueError("torch backend requires a model instance")
        if backend == "onnx" and onnx_session is None:
            raise ValueError("onnx backend requires an inference session")

    # ------------------------------------------------------------------
    # Factory methods
    # ------------------------------------------------------------------
    @classmethod
    def from_speechbrain(cls, device: str = "cpu") -> "ECAPAEmbedder":
        """
        Carga el modelo preentrenado de SpeechBrain.
        Solo para warmup local; en producción usar from_registry().
        """
        try:
            from speechbrain.inference.speaker import EncoderClassifier
        except ImportError as e:
            raise RuntimeError(
                "SpeechBrain not installed. `pip install speechbrain`"
            ) from e

        classifier = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            run_opts={"device": device},
            savedir="/models_cache/spkrec-ecapa-voxceleb",
        )
        return cls(model=classifier, device=device, backend="torch")

    @classmethod
    def from_registry(cls, model_uri: str, device: str = "cpu") -> "ECAPAEmbedder":
        """
        Carga desde MLflow Model Registry. Esto es lo que usa producción.

        model_uri: ej. "models:/sgcq-ecapa/2.3.0"
        """
        import mlflow.pytorch

        model = mlflow.pytorch.load_model(model_uri, map_location=device)
        model.eval()
        return cls(model=model, device=device, backend="torch")

    @classmethod
    def from_onnx(cls, onnx_path: str | Path) -> "ECAPAEmbedder":
        """
        Carga desde un .onnx exportado. Mejor para inferencia de baja latencia.
        """
        import onnxruntime as ort

        providers = ["CPUExecutionProvider"]
        if ort.get_device() == "GPU":
            providers.insert(0, "CUDAExecutionProvider")

        sess = ort.InferenceSession(str(onnx_path), providers=providers)
        return cls(onnx_session=sess, backend="onnx")

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    @torch.inference_mode()
    def embed(self, audio: np.ndarray, sample_rate: int = INPUT_SAMPLE_RATE) -> np.ndarray:
        """
        Extrae embedding de un audio mono 16kHz.

        Args:
            audio: array float32 shape (N,) o (1, N)
            sample_rate: debe ser 16000 (resamplear antes si no)

        Returns:
            embedding L2-normalizado shape (192,) dtype float32
        """
        if sample_rate != INPUT_SAMPLE_RATE:
            raise ValueError(
                f"ECAPA expects {INPUT_SAMPLE_RATE} Hz, got {sample_rate}. "
                f"Resample upstream."
            )

        audio = self._prepare_audio(audio)

        if self._backend == "torch":
            return self._embed_torch(audio)
        return self._embed_onnx(audio)

    def embed_batch(self, audios: list[np.ndarray]) -> np.ndarray:
        """
        Batch embedding. Pad-and-mask. Útil para enrollment con N muestras
        o para precómputo offline.

        Returns: array (B, 192)
        """
        # Pad a la longitud máxima
        max_len = max(a.shape[-1] for a in audios)
        batch = np.zeros((len(audios), max_len), dtype=np.float32)
        lengths = np.zeros(len(audios), dtype=np.float32)
        for i, a in enumerate(audios):
            a = a.squeeze().astype(np.float32)
            batch[i, : a.shape[0]] = a
            lengths[i] = a.shape[0] / max_len  # ratio (speechbrain usa esto)

        if self._backend == "torch":
            wavs = torch.from_numpy(batch).to(self._device)
            lens = torch.from_numpy(lengths).to(self._device)
            embeddings = self._model.encode_batch(wavs, lens)  # (B, 1, 192)
            embeddings = embeddings.squeeze(1).cpu().numpy().astype(np.float32)
        else:
            # ONNX no maneja batch variable bien sin padding; usamos loop.
            embeddings = np.stack([self._embed_onnx(a) for a in batch])

        return self._l2_normalize(embeddings)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------
    def _prepare_audio(self, audio: np.ndarray) -> np.ndarray:
        a = audio.astype(np.float32).squeeze()
        if a.ndim != 1:
            raise ValueError(f"Expected mono audio, got shape {audio.shape}")
        if a.shape[0] < MIN_INPUT_SAMPLES:
            raise ValueError(
                f"Audio too short: {a.shape[0]/INPUT_SAMPLE_RATE:.2f}s, "
                f"minimum {MIN_INPUT_SAMPLES/INPUT_SAMPLE_RATE:.2f}s"
            )
        # Normalizar amplitud (evita que micrófonos calientes dominen)
        peak = np.max(np.abs(a))
        if peak > 1e-6:
            a = a / peak * 0.95
        return a

    def _embed_torch(self, audio: np.ndarray) -> np.ndarray:
        wav = torch.from_numpy(audio).unsqueeze(0).to(self._device)
        lengths = torch.tensor([1.0]).to(self._device)
        emb = self._model.encode_batch(wav, lengths)  # (1, 1, 192)
        emb = emb.squeeze().cpu().numpy().astype(np.float32)
        return self._l2_normalize(emb)

    def _embed_onnx(self, audio: np.ndarray) -> np.ndarray:
        wav = audio.reshape(1, -1).astype(np.float32)
        outputs = self._onnx.run(None, {"audio": wav})
        emb = outputs[0].squeeze().astype(np.float32)
        return self._l2_normalize(emb)

    @staticmethod
    def _l2_normalize(x: np.ndarray) -> np.ndarray:
        if x.ndim == 1:
            n = np.linalg.norm(x)
            return x / n if n > 0 else x
        n = np.linalg.norm(x, axis=-1, keepdims=True)
        n = np.where(n > 0, n, 1.0)
        return x / n


# ============================================================================
# Score-Normalization helpers (AS-Norm)
# ============================================================================

class CohortScoreNormalizer:
    """
    Adaptive Symmetric Score Normalization (AS-Norm).

    Reduce variabilidad por canal/idioma normalizando contra una cohorte
    impostor. Mejora EER en ~30% sobre coseno raw.

    Algoritmo:
        s_norm(e_test, e_enroll) = 0.5 * (
            (s - μ_imp(e_enroll)) / σ_imp(e_enroll) +
            (s - μ_imp(e_test))   / σ_imp(e_test)
        )

    donde μ y σ se calculan sobre los top-K scores contra la cohorte.
    """

    def __init__(self, cohort_embeddings: np.ndarray, top_k: int = 300):
        """
        cohort_embeddings: (N, 192) embeddings de hablantes diversos
                           (idealmente del mismo canal que las verifications).
        """
        if cohort_embeddings.ndim != 2 or cohort_embeddings.shape[1] != EMBEDDING_DIM:
            raise ValueError(f"Expected (N, {EMBEDDING_DIM}), got {cohort_embeddings.shape}")
        self.cohort = cohort_embeddings.astype(np.float32)
        self.top_k = min(top_k, len(self.cohort))

    def _cohort_stats(self, embedding: np.ndarray) -> tuple[float, float]:
        """μ, σ de los top-K scores entre embedding y la cohorte."""
        scores = self.cohort @ embedding  # coseno (todo está L2-normalized)
        top = np.partition(scores, -self.top_k)[-self.top_k:]
        return float(top.mean()), float(top.std() + 1e-9)

    def normalize(
        self,
        score: float,
        e_test: np.ndarray,
        e_enroll: np.ndarray,
    ) -> float:
        mu_e, sd_e = self._cohort_stats(e_enroll)
        mu_t, sd_t = self._cohort_stats(e_test)
        return 0.5 * ((score - mu_e) / sd_e + (score - mu_t) / sd_t)
