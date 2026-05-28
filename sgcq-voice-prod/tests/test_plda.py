"""
Test del backend PLDA.

Smoke tests sobre datos sintéticos. Para validación real se usa el
script app/training/calibrate_threshold.py contra datos etiquetados.
"""
from __future__ import annotations

import os

os.environ.setdefault("SGCQ_LOCAL_MASTER_KEY",
                      "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef")
os.environ.setdefault("SGCQ_AUDIT_SIGNING_KEY", "test-audit")
os.environ.setdefault("SGCQ_JWT_SECRET", "test-jwt-secret-for-testing-only")

import numpy as np
import pytest

from app.models.plda import TwoCovPLDA


@pytest.fixture
def synthetic_speakers():
    """8 hablantes, 20 muestras cada uno, 64d embeddings."""
    rng = np.random.default_rng(0)
    n_sp, n_per, d = 8, 20, 64
    speaker_means = rng.standard_normal((n_sp, d)) * 2
    embs, labels = [], []
    for i in range(n_sp):
        within = rng.standard_normal((n_per, d)) * 0.3
        embs.append(speaker_means[i] + within)
        labels += [i] * n_per
    X = np.concatenate(embs).astype(np.float32)
    y = np.array(labels, dtype=np.int64)
    return X, y


def test_train_and_score(synthetic_speakers):
    X, y = synthetic_speakers
    plda = TwoCovPLDA()
    plda.train(X, y, n_iter=10)

    # Mismo hablante: score alto. Distinto: score bajo.
    target_scores = []
    impostor_scores = []
    rng = np.random.default_rng(1)
    for _ in range(50):
        sp = int(rng.choice(np.unique(y)))
        idxs = np.where(y == sp)[0]
        i, j = rng.choice(idxs, 2, replace=False)
        target_scores.append(plda.llr(X[i], X[j]))

        sp2 = int(rng.choice([s for s in np.unique(y) if s != sp]))
        idxs2 = np.where(y == sp2)[0]
        i = rng.choice(idxs); j = rng.choice(idxs2)
        impostor_scores.append(plda.llr(X[i], X[j]))

    assert np.mean(target_scores) > np.mean(impostor_scores)


def test_batch_matches_individual(synthetic_speakers):
    X, y = synthetic_speakers
    plda = TwoCovPLDA()
    plda.train(X, y, n_iter=5)

    test = X[0]
    enrolls = X[5:15]

    batch = plda.llr_batch(test, enrolls)
    one_by_one = np.array([plda.llr(test, e) for e in enrolls])

    np.testing.assert_allclose(batch, one_by_one, rtol=1e-4)


def test_save_and_load(synthetic_speakers, tmp_path):
    X, y = synthetic_speakers
    plda = TwoCovPLDA()
    plda.train(X, y, n_iter=5)

    path = tmp_path / "plda.pkl"
    plda.save(path)
    loaded = TwoCovPLDA.load(path)

    score_a = plda.llr(X[0], X[1])
    score_b = loaded.llr(X[0], X[1])
    assert abs(score_a - score_b) < 1e-5
