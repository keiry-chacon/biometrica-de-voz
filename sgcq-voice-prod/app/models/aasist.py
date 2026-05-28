"""
AASIST anti-spoofing model.

AASIST: Audio Anti-Spoofing using Integrated Spectro-Temporal graph attention.
  - Paper: Jung et al. 2022 (ICASSP)
  - Estado del arte en ASVspoof 2019 LA + PA
  - Detecta: replay attacks (PA), speech synthesis & voice conversion (LA),
    incluyendo deepfakes generados por modelos modernos.

Output:
  - Score continuo en [0, 1] donde:
      1.0 = bonafide (humano hablando en vivo)
      0.0 = spoof (grabación, TTS, deepfake)

En este sistema, el AASIST score se combina con el speaker verification score
mediante una decisión conservadora: AMBOS deben superar sus umbrales para
aprobar. Esto es defensa en profundidad.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

import numpy as np
import torch

logger = logging.getLogger(__name__)


class AASISTDetector:
    """
    Detector de spoofing AASIST. Sigue la misma estructura que ECAPAEmbedder
    para consistencia.

    Modelo: torch o ONNX.
    Input: audio mono 16kHz, 4 segundos típicamente (truncamos/padeamos).
    """

    INPUT_SAMPLE_RATE = 16000
    EXPECTED_DURATION_SEC = 4.0
    EXPECTED_SAMPLES = int(INPUT_SAMPLE_RATE * EXPECTED_DURATION_SEC)

    def __init__(
        self,
        model=None,
        onnx_session=None,
        device: str = "cpu",
        backend: Literal["torch", "onnx"] = "torch",
    ):
        self._model = model
        self._onnx = onnx_session
        self._device = device
        self._backend = backend

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------
    @classmethod
    def from_registry(cls, model_uri: str, device: str = "cpu") -> "AASISTDetector":
        import mlflow.pytorch
        model = mlflow.pytorch.load_model(model_uri, map_location=device)
        model.eval()
        return cls(model=model, device=device, backend="torch")

    @classmethod
    def from_onnx(cls, onnx_path: str | Path) -> "AASISTDetector":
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
    def score(self, audio: np.ndarray, sample_rate: int = INPUT_SAMPLE_RATE) -> float:
        """
        Devuelve la probabilidad bonafide ∈ [0, 1].
        """
        if sample_rate != self.INPUT_SAMPLE_RATE:
            raise ValueError(f"AASIST expects {self.INPUT_SAMPLE_RATE} Hz")

        a = self._prepare(audio)

        if self._backend == "torch":
            x = torch.from_numpy(a).unsqueeze(0).to(self._device)
            logits = self._model(x)  # (1, 2)
            probs = torch.softmax(logits, dim=-1)
            return float(probs[0, 1].cpu())  # idx 1 = bonafide
        else:
            x = a.reshape(1, -1).astype(np.float32)
            out = self._onnx.run(None, {"audio": x})[0]
            # softmax manual
            e = np.exp(out - out.max(axis=-1, keepdims=True))
            probs = e / e.sum(axis=-1, keepdims=True)
            return float(probs[0, 1])

    def _prepare(self, audio: np.ndarray) -> np.ndarray:
        a = audio.astype(np.float32).squeeze()
        if a.ndim != 1:
            raise ValueError(f"Expected mono audio, got {audio.shape}")

        # Pad o truncar a 4s exactos
        target = self.EXPECTED_SAMPLES
        if a.shape[0] >= target:
            # Centro
            start = (a.shape[0] - target) // 2
            a = a[start : start + target]
        else:
            a = np.pad(a, (0, target - a.shape[0]), mode="constant")

        # Normalizar
        peak = np.max(np.abs(a))
        if peak > 1e-6:
            a = a / peak * 0.95
        return a


# ============================================================================
# Liveness via ultrasonic challenge
# ============================================================================

class UltrasonicChallengeVerifier:
    """
    Verifica que el audio contiene un tono ultrasónico (>17 kHz) emitido por
    el dispositivo del cliente al momento del challenge. Esto cierra el
    ataque "altavoz reproduciendo grabación humana real":
      - El servidor genera un tono aleatorio en frecuencia/fase >17 kHz
      - El cliente lo emite mientras el usuario habla
      - La grabación captura voz + tono superpuestos
      - Al validar, hacemos un STFT en la banda 17–22 kHz y buscamos el tono

    Si la grabación es vieja (pre-attack), no contendrá el tono nuevo y
    falla. La mayoría de los altavoces estándar (incluso los de teléfono)
    pueden emitir 17-22 kHz; la mayoría de los humanos NO oyen >17 kHz.
    """

    def __init__(self, target_sample_rate: int = 16000):
        # Nota: 16 kHz no captura >8 kHz. Para esta verificación necesitamos
        # capturar a 44.1+ kHz y resamplear DESPUÉS de la verificación.
        # El cliente debe enviar audio a 48 kHz para que esto funcione.
        self.sr = target_sample_rate
        if target_sample_rate < 44100:
            logger.warning(
                "Ultrasonic challenge requires sample_rate >= 44100 Hz; "
                f"got {target_sample_rate}. Liveness check will be skipped."
            )

    def verify(
        self,
        audio_high_sr: np.ndarray,
        sample_rate: int,
        expected_freq_hz: float,
        tolerance_hz: float = 50.0,
    ) -> tuple[bool, float]:
        """
        Args:
            audio_high_sr: audio sin downsamplear, dtype float32
            sample_rate: tasa real del audio (>= 44.1k)
            expected_freq_hz: frecuencia esperada del tono
            tolerance_hz: tolerancia de detección

        Returns: (is_live, snr_db)
        """
        from scipy.signal import spectrogram

        if sample_rate < 2 * (expected_freq_hz + tolerance_hz):
            return (False, -np.inf)

        f, _, Sxx = spectrogram(
            audio_high_sr, fs=sample_rate, nperseg=4096, noverlap=2048
        )
        # Banda objetivo
        target_mask = (f >= expected_freq_hz - tolerance_hz) & (
            f <= expected_freq_hz + tolerance_hz
        )
        noise_mask = (f >= 18000) & (f <= 22000) & ~target_mask

        signal_power = Sxx[target_mask].mean()
        noise_power = max(Sxx[noise_mask].mean(), 1e-12)
        snr = 10 * np.log10(signal_power / noise_power)

        # SNR > 12 dB es un tono claramente presente
        return (bool(snr > 12.0), float(snr))
