"""
Probabilistic Linear Discriminant Analysis (PLDA) backend.

PLDA modela un embedding como:
    x = μ + Φ·y + Γ·z + ε
donde:
    μ : media global
    y : factor "hablante" (compartido entre samples del mismo hablante)
    z : factor "sesión" (canal, ruido, idioma)
    ε : ruido residual

El score entre dos embeddings es el log-likelihood ratio:
    LLR(x1, x2) = log P(same speaker) - log P(different speakers)

Ventajas sobre coseno crudo:
  - Calibra a una métrica con interpretación probabilística clara
  - Maneja mejor variabilidad inter-sesión
  - Permite umbrales calibrados por EER reproducibles

Esta implementación es Two-Covariance PLDA (más simple y suficiente para
embeddings ya L2-normalizados con LDA previo).
"""
from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

logger = logging.getLogger(__name__)


@dataclass
class PLDAParams:
    """Parámetros aprendidos del modelo PLDA."""

    mean: np.ndarray          # (D,)  media global
    Phi: np.ndarray           # (D, K) factor between-speaker
    Sigma: np.ndarray         # (D, D) covarianza within-speaker (residual)
    inv_Sigma: np.ndarray     # cache de la inversa
    dim: int


class TwoCovPLDA:
    """
    Two-covariance PLDA.

    Entrenamiento (train()):
      Toma embeddings con labels de hablante, estima por EM (o cerrado bajo
      la suposición de Gaussianidad) las matrices between (Σ_b) y within (Σ_w),
      y construye los factores.

    Scoring (llr()):
      Dada una pareja, retorna el log-likelihood ratio.
    """

    def __init__(self, params: PLDAParams | None = None):
        self.params = params

    # ------------------------------------------------------------------
    # TRAINING
    # ------------------------------------------------------------------
    def train(
        self,
        embeddings: np.ndarray,
        speaker_labels: np.ndarray,
        n_iter: int = 20,
    ) -> None:
        """
        Entrena PLDA con cierre semi-EM.

        Args:
            embeddings: (N, D)
            speaker_labels: (N,) int, ids de hablante
            n_iter: iteraciones EM
        """
        if embeddings.ndim != 2:
            raise ValueError("embeddings must be 2D")
        N, D = embeddings.shape

        # Centrar
        mean = embeddings.mean(axis=0)
        X = embeddings - mean

        # Speakers y sus muestras
        speakers = np.unique(speaker_labels)
        groups = {sp: X[speaker_labels == sp] for sp in speakers}

        # Inicialización: between = covarianza de medias, within = pooled
        speaker_means = np.stack([g.mean(axis=0) for g in groups.values()])
        Sigma_b = np.cov(speaker_means.T) + 1e-6 * np.eye(D)

        within_residuals = np.concatenate(
            [g - g.mean(axis=0, keepdims=True) for g in groups.values()]
        )
        Sigma_w = np.cov(within_residuals.T) + 1e-6 * np.eye(D)

        # EM updates (simplificado)
        for it in range(n_iter):
            # Posterior de y_speaker dado samples
            new_speaker_means = []
            new_within = []
            for sp, g in groups.items():
                n_i = g.shape[0]
                # Posterior covariance & mean
                inv = np.linalg.inv(Sigma_b + Sigma_w / max(n_i, 1))
                post_mean = Sigma_b @ inv @ g.mean(axis=0)
                new_speaker_means.append(post_mean)
                new_within.append(g - post_mean)

            new_speaker_means = np.stack(new_speaker_means)
            Sigma_b = np.cov(new_speaker_means.T) + 1e-6 * np.eye(D)
            Sigma_w = np.cov(np.concatenate(new_within).T) + 1e-6 * np.eye(D)

            logger.info(f"PLDA EM iter {it+1}/{n_iter}")

        # Diagonalización conjunta para Φ
        eigvals, eigvecs = eigh(Sigma_b, Sigma_w)
        # Mantener componentes con varianza between > umbral
        keep = eigvals > 1e-3
        Phi = eigvecs[:, keep] * np.sqrt(eigvals[keep])

        self.params = PLDAParams(
            mean=mean.astype(np.float32),
            Phi=Phi.astype(np.float32),
            Sigma=Sigma_w.astype(np.float32),
            inv_Sigma=np.linalg.inv(Sigma_w).astype(np.float32),
            dim=D,
        )

    # ------------------------------------------------------------------
    # SCORING
    # ------------------------------------------------------------------
    def llr(self, x1: np.ndarray, x2: np.ndarray) -> float:
        """
        Log-likelihood ratio score entre dos embeddings.

        > 0 indica "mismo hablante" (con magnitud = confianza),
        < 0 indica "diferente".

        Two-cov PLDA closed-form LLR (Brümmer & de Villiers, 2010):

            LLR(x1,x2) = x1ᵀ Q x1 + x2ᵀ Q x2 + 2·x1ᵀ P x2

        donde, con Σ_tot = Σ_ac + Σ_wc (across + within speaker):
            Q = Σ_tot⁻¹ − (Σ_tot − Σ_ac · Σ_tot⁻¹ · Σ_ac)⁻¹
            P = Σ_tot⁻¹ · Σ_ac · (Σ_tot − Σ_ac · Σ_tot⁻¹ · Σ_ac)⁻¹

        La constante log-det se absorbe en el umbral operacional.
        """
        if self.params is None:
            raise RuntimeError("PLDA not trained")
        p = self.params

        x1 = (x1 - p.mean).astype(np.float64)
        x2 = (x2 - p.mean).astype(np.float64)

        Q, P = self._qp_matrices()
        s = float(x1 @ Q @ x1 + x2 @ Q @ x2 + 2.0 * x1 @ P @ x2)
        return s

    def llr_batch(self, test: np.ndarray, enrolls: np.ndarray) -> np.ndarray:
        """Vectoriza el LLR. Equivalente a llr() llamado en bucle."""
        if self.params is None:
            raise RuntimeError("PLDA not trained")
        p = self.params

        t = (test - p.mean).astype(np.float64)
        E = (enrolls - p.mean).astype(np.float64)
        Q, P = self._qp_matrices()

        const_t = float(t @ Q @ t)
        # x_iᵀ Q x_i para cada fila
        const_e = np.einsum("nd,de,ne->n", E, Q, E)
        cross = 2.0 * (t @ P @ E.T)
        return (const_t + const_e + cross).astype(np.float32)

    def _qp_matrices(self) -> tuple[np.ndarray, np.ndarray]:
        """Calcula (Q, P) según fórmula cerrada. Cacheable; aquí siempre recomputa
        para simplicidad — para alta performance, cachear con lru_cache."""
        p = self.params
        Sac = (p.Phi @ p.Phi.T).astype(np.float64)              # across (between)
        Swc = p.Sigma.astype(np.float64)                        # within
        Stot = Sac + Swc

        inv_Stot = np.linalg.inv(Stot)
        M = Stot - Sac @ inv_Stot @ Sac
        inv_M = np.linalg.inv(M)

        Q = inv_Stot - inv_M
        P = inv_Stot @ Sac @ inv_M
        return Q, P

    # ------------------------------------------------------------------
    # PERSISTENCE
    # ------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        if self.params is None:
            raise RuntimeError("Nothing to save: PLDA not trained")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(self.params, f)

    @classmethod
    def load(cls, path: str | Path) -> "TwoCovPLDA":
        with open(path, "rb") as f:
            params = pickle.load(f)
        return cls(params=params)
