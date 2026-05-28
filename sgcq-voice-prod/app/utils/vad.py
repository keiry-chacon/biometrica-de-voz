"""
Voice Activity Detection.

Usamos webrtcvad (port del VAD de WebRTC, robusto, rápido). Filtra los
segmentos de silencio antes de pasar al modelo: las features de ruido
inflan inútilmente el centroide y degradan el embedding.
"""
from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)

# Frames soportados por webrtcvad: 10, 20, 30 ms
FRAME_MS = 30


def apply_vad(
    audio: np.ndarray,
    sample_rate: int,
    aggressiveness: int = 2,
    min_voice_ratio: float = 0.4,
) -> np.ndarray | None:
    """
    Devuelve solo los frames marcados como voz.

    Args:
        audio: float32 mono, sample_rate Hz
        sample_rate: debe ser 8000, 16000, 32000 o 48000
        aggressiveness: 0..3 (3 = filtrar muy agresivo)
        min_voice_ratio: si la fracción detectada como voz es menor que esto,
                         devuelve None (audio probablemente sin voz)
    """
    try:
        import webrtcvad
    except ImportError:
        logger.warning("webrtcvad not installed, returning audio unchanged")
        return audio

    if sample_rate not in (8000, 16000, 32000, 48000):
        logger.warning(f"VAD does not support sample_rate {sample_rate}")
        return audio

    vad = webrtcvad.Vad(aggressiveness)
    frame_size = int(sample_rate * FRAME_MS / 1000)
    n_frames = audio.size // frame_size
    if n_frames == 0:
        return None

    # Convertir a int16 PCM
    audio_int16 = np.clip(audio * 32767, -32768, 32767).astype(np.int16)

    voiced_idx = []
    for i in range(n_frames):
        frame = audio_int16[i * frame_size : (i + 1) * frame_size]
        if vad.is_speech(frame.tobytes(), sample_rate):
            voiced_idx.append(i)

    if len(voiced_idx) / n_frames < min_voice_ratio:
        return None

    # Concatenar frames voiced
    voiced_audio = np.concatenate([
        audio[i * frame_size : (i + 1) * frame_size] for i in voiced_idx
    ])
    return voiced_audio
