"""
Calibración del umbral de decisión por EER (Equal Error Rate).

EER es el punto donde False Acceptance Rate (FAR) = False Rejection Rate (FRR).
Es el umbral "neutral" de un sistema biométrico. Para operación clínica
suelen usarse DOS umbrales:

  - **EER threshold** (operación estándar): minimiza error total.
  - **Strict threshold** (operación crítica): minFAR@FRR<2%, para firma
    de narcóticos, autorización de inicio de quirófano, etc.

Pipeline:
  1. Cargar todos los decision_log de los últimos N días (o un dataset de
     evaluación etiquetado).
  2. Calcular curva DET (Detection Error Tradeoff).
  3. Reportar EER, minDCF, umbrales en los dos puntos operativos.
  4. Si se pasa --apply, escribir los umbrales nuevos al model registry.

Uso:
    python -m app.training.calibrate_threshold \\
        --eval-dataset /data/voice_eval_pairs.jsonl \\
        --strict-far-target 0.005 \\
        --apply
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


def det_curve(scores: np.ndarray, labels: np.ndarray):
    """
    Devuelve (thresholds, FAR, FRR).
    labels: 1=target, 0=impostor.
    """
    order = np.argsort(scores)[::-1]
    s_sorted = scores[order]
    l_sorted = labels[order]
    n_pos = max(int(labels.sum()), 1)
    n_neg = max(int((1 - labels).sum()), 1)

    tp_cum = np.cumsum(l_sorted)
    fp_cum = np.cumsum(1 - l_sorted)
    tpr = tp_cum / n_pos
    fpr = fp_cum / n_neg

    far = fpr
    frr = 1 - tpr
    return s_sorted, far, frr


def find_eer(thr: np.ndarray, far: np.ndarray, frr: np.ndarray) -> tuple[float, float]:
    idx = int(np.nanargmin(np.abs(far - frr)))
    return float(thr[idx]), float(0.5 * (far[idx] + frr[idx]))


def find_threshold_at_far(thr: np.ndarray, far: np.ndarray, target_far: float) -> float:
    """Devuelve el umbral más estricto que mantiene FAR ≤ target_far."""
    candidates = np.where(far <= target_far)[0]
    if len(candidates) == 0:
        logger.warning(f"No threshold achieves FAR ≤ {target_far}; using max")
        return float(thr[0])
    return float(thr[candidates[-1]])


def min_dcf(thr: np.ndarray, far: np.ndarray, frr: np.ndarray,
            p_target: float = 0.01, c_miss: float = 1.0, c_fa: float = 1.0) -> tuple[float, float]:
    """
    minDCF normalizado (estándar NIST SRE). Métrica de costo:
        DCF(t) = c_miss * p_target * FRR(t) + c_fa * (1-p_target) * FAR(t)
    """
    dcf = c_miss * p_target * frr + c_fa * (1 - p_target) * far
    dcf_default = min(c_miss * p_target, c_fa * (1 - p_target))
    idx = int(np.nanargmin(dcf))
    return float(thr[idx]), float(dcf[idx] / dcf_default)


def load_eval_pairs(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """
    Archivo JSONL: cada línea {"score": float, "label": 0|1}.
    Generado por una pasada offline sobre pares (enroll, test) etiquetados.
    """
    scores, labels = [], []
    with path.open() as f:
        for line in f:
            obj = json.loads(line)
            scores.append(obj["score"])
            labels.append(int(obj["label"]))
    return np.array(scores, dtype=np.float64), np.array(labels, dtype=np.int64)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-dataset", type=Path, required=True,
                        help="JSONL con pares evaluados (score, label)")
    parser.add_argument("--strict-far-target", type=float, default=0.005,
                        help="FAR objetivo para el umbral estricto (default 0.5%)")
    parser.add_argument("--apply", action="store_true",
                        help="Escribe los umbrales al model registry")
    parser.add_argument("--registry-name", default="sgcq-thresholds")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    scores, labels = load_eval_pairs(args.eval_dataset)
    logger.info(f"Loaded {len(scores)} trials  (positives={int(labels.sum())})")

    thr, far, frr = det_curve(scores, labels)
    eer_thr, eer = find_eer(thr, far, frr)
    strict_thr = find_threshold_at_far(thr, far, args.strict_far_target)
    dcf_thr, mindcf = min_dcf(thr, far, frr)

    report = {
        "n_trials": int(len(scores)),
        "n_positives": int(labels.sum()),
        "eer_pct": eer * 100,
        "eer_threshold": eer_thr,
        "strict_threshold": strict_thr,
        "strict_far_target": args.strict_far_target,
        "mindcf_threshold": dcf_thr,
        "mindcf": mindcf,
    }
    print(json.dumps(report, indent=2))

    if args.apply:
        import mlflow
        mlflow.set_experiment("sgcq-threshold-calibration")
        with mlflow.start_run() as run:
            mlflow.log_metrics({k: v for k, v in report.items() if isinstance(v, (int, float))})
            artifact = Path("thresholds.json")
            artifact.write_text(json.dumps({
                "speaker_threshold_eer": eer_thr,
                "speaker_threshold_strict": strict_thr,
            }, indent=2))
            mlflow.log_artifact(str(artifact))
            logger.info(f"Logged to MLflow run {run.info.run_id}")


if __name__ == "__main__":
    main()
