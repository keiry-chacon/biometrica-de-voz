"""
Pipeline de pre-procesamiento de audio para biometría.

Pipeline:
  1. Validar formato (mono, float32)
  2. Resamplear a 16 kHz si hace falta
  3. Removal de DC offset
  4. Pre-emphasis filter (boost altas frecuencias para mejorar features)
  5. Estimar SNR
  6. (Opcional) denoise con filtro adaptativo simple

Nota: NO normalizamos amplitud aquí. Eso lo hace ECAPAEmbedder al final del
pipeline para mantener el SNR.
"""
from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)


def compute_snr(audio: np.ndarray, frame_ms: int = 25) -> float:
    """
    Estima SNR (dB) comparando frames con mayor energía vs los de menor.
    Asume audio mono float32.
    """
    if audio.ndim != 1:
        audio = audio.squeeze()
    if audio.size < 1000:
        return 0.0

    # Frames sin overlap
    frame_size = max(int(16000 * frame_ms / 1000), 1)
    n_frames = audio.size // frame_size
    if n_frames < 4:
        return 0.0

    frames = audio[: n_frames * frame_size].reshape(n_frames, frame_size)
    energies = np.sum(frames ** 2, axis=1)
    sorted_e = np.sort(energies)

    # 10% top vs 10% bottom
    bot = sorted_e[: max(n_frames // 10, 1)].mean()
    top = sorted_e[-max(n_frames // 10, 1) :].mean()
    if bot <= 0:
        return 50.0
    return float(10 * np.log10(top / bot))


def resample_audio(audio: np.ndarray, src_sr: int, target_sr: int) -> np.ndarray:
    """
    Resample preservando calidad. Usa librosa si disponible, sino sox-style.
    """
    if src_sr == target_sr:
        return audio
    try:
        import librosa
        return librosa.resample(audio, orig_sr=src_sr, target_sr=target_sr).astype(np.float32)
    except ImportError:
        # Fallback básico
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(src_sr, target_sr)
        up = target_sr // g
        down = src_sr // g
        return resample_poly(audio, up, down).astype(np.float32)


def remove_dc(audio: np.ndarray) -> np.ndarray:
    return audio - audio.mean()


def pre_emphasis(audio: np.ndarray, coeff: float = 0.97) -> np.ndarray:
    """y[n] = x[n] - α·x[n-1]"""
    if audio.size == 0:
        return audio
    out = np.empty_like(audio)
    out[0] = audio[0]
    out[1:] = audio[1:] - coeff * audio[:-1]
    return out


def preprocess_audio_pipeline(
    audio: np.ndarray,
    sample_rate: int,
    target_sr: int = 16000,
) -> tuple[np.ndarray, float]:
    """
    Pipeline completo. Devuelve (audio_procesado, snr_db).
    """
    audio = np.asarray(audio, dtype=np.float32).squeeze()
    if audio.ndim != 1:
        raise ValueError(f"Expected mono audio, got shape {audio.shape}")

    audio = remove_dc(audio)
    audio = resample_audio(audio, sample_rate, target_sr)
    snr_db = compute_snr(audio)
    # Pre-emphasis es opcional; SpeechBrain ya lo aplica internamente.
    # Lo dejamos fuera para evitar doble filtrado.
    return (audio, snr_db)
