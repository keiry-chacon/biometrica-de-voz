"""
Entrenar el backend PLDA sobre embeddings ECAPA.

Pipeline:
  1. Cargar el ECAPA actualmente promovido a Production.
  2. Extraer embeddings de TODO el corpus etiquetado del hospital.
  3. Aplicar LDA (opcional) para reducir a ~150d y centrar.
  4. Entrenar Two-Cov PLDA con EM.
  5. Persistir y registrar en MLflow.

Uso:
    python -m app.training.train_plda \\
        --data-root /data/hospital_voices \\
        --ecapa-uri models:/sgcq-ecapa/Production \\
        --output ./models_cache/plda.pkl
"""
from __future__ import annotations

import argparse
import logging
from collections import defaultdict
from pathlib import Path

import numpy as np

from app.models.ecapa_tdnn import ECAPAEmbedder
from app.models.plda import TwoCovPLDA
from app.training.finetune_ecapa import scan_dataset

logger = logging.getLogger(__name__)


def extract_all_embeddings(
    embedder: ECAPAEmbedder, items, sample_rate: int = 16000
) -> tuple[np.ndarray, np.ndarray]:
    import soundfile as sf
    from app.utils.audio import resample_audio
    from app.utils.vad import apply_vad

    embs, labels = [], []
    for i, it in enumerate(items):
        wav, sr = sf.read(it.audio_path, dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != sample_rate:
            wav = resample_audio(wav, sr, sample_rate)
        voiced = apply_vad(wav, sample_rate) or wav
        if voiced.shape[0] < sample_rate:
            continue
        try:
            emb = embedder.embed(voiced)
            embs.append(emb)
            labels.append(it.speaker_id)
        except Exception as e:
            logger.warning(f"skip {it.audio_path}: {e}")
        if (i + 1) % 500 == 0:
            logger.info(f"extracted {i+1}/{len(items)}")

    # speaker_id → int
    speakers = sorted(set(labels))
    s2i = {s: idx for idx, s in enumerate(speakers)}
    X = np.stack(embs).astype(np.float32)
    y = np.array([s2i[s] for s in labels], dtype=np.int64)
    return X, y


def apply_lda(
    X: np.ndarray, y: np.ndarray, target_dim: int = 150
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """LDA: maximiza separación entre clases. Reduce dim antes de PLDA."""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

    n_classes = len(np.unique(y))
    n_components = min(target_dim, X.shape[1], n_classes - 1)
    lda = LinearDiscriminantAnalysis(n_components=n_components, solver="eigen", shrinkage=0.1)
    X_lda = lda.fit_transform(X, y).astype(np.float32)
    # L2 normalizar después
    X_lda = X_lda / np.maximum(np.linalg.norm(X_lda, axis=1, keepdims=True), 1e-9)
    return X_lda, lda.scalings_.astype(np.float32), lda.xbar_.astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--ecapa-uri", default=None,
                        help="MLflow URI; si None usa speechbrain pretrained")
    parser.add_argument("--output", type=Path, default=Path("./models_cache/plda.pkl"))
    parser.add_argument("--em-iter", type=int, default=20)
    parser.add_argument("--lda-dim", type=int, default=150)
    parser.add_argument("--skip-lda", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    logger.info("Loading ECAPA...")
    if args.ecapa_uri:
        embedder = ECAPAEmbedder.from_registry(args.ecapa_uri)
    else:
        embedder = ECAPAEmbedder.from_speechbrain()

    logger.info("Scanning dataset...")
    items, _ = scan_dataset(args.data_root)

    logger.info("Extracting embeddings (this can take a while)...")
    X, y = extract_all_embeddings(embedder, items)
    logger.info(f"Got X={X.shape}, n_speakers={len(np.unique(y))}")

    # LDA opcional
    if not args.skip_lda:
        logger.info(f"Applying LDA to {args.lda_dim}d...")
        X_red, _, _ = apply_lda(X, y, target_dim=args.lda_dim)
    else:
        X_red = X

    logger.info("Training Two-Cov PLDA...")
    plda = TwoCovPLDA()
    plda.train(X_red, y, n_iter=args.em_iter)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    plda.save(args.output)
    logger.info(f"Saved → {args.output}")

    # Validar: distribución de LLR de pares target vs impostor
    rng = np.random.default_rng(0)
    by_sp = defaultdict(list)
    for i, lab in enumerate(y):
        by_sp[int(lab)].append(i)

    tgt, imp = [], []
    for _ in range(2000):
        sp = rng.choice(list(by_sp.keys()))
        if len(by_sp[sp]) < 2:
            continue
        i, j = rng.choice(by_sp[sp], 2, replace=False)
        tgt.append(plda.llr(X_red[i], X_red[j]))
        sp2 = rng.choice([s for s in by_sp if s != sp])
        i = rng.choice(by_sp[sp]); j = rng.choice(by_sp[sp2])
        imp.append(plda.llr(X_red[i], X_red[j]))

    logger.info(f"target LLR  mean={np.mean(tgt):.3f} std={np.std(tgt):.3f}")
    logger.info(f"impostor LLR mean={np.mean(imp):.3f} std={np.std(imp):.3f}")
    logger.info(f"d-prime = {(np.mean(tgt) - np.mean(imp)) / np.sqrt(0.5 * (np.var(tgt) + np.var(imp))):.3f}")


if __name__ == "__main__":
    main()
