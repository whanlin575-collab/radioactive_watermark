"""
Interpretable detector ensemble for radioactive provenance.

The old detector is a mean-shift test.  This module adds detectors that are
better suited to low-WR sparse mixtures:

  - mean: average score shift.
  - topk: average of largest k% scores.
  - max: maximum score.
  - mixture: simple two-normal sparse-mixture likelihood improvement.

All thresholds should be calibrated on clean/reference scores for formal use.
"""
from __future__ import annotations

from typing import Any, Dict

import numpy as np
from scipy import stats as sp_stats

try:
    from experiments.provenance_metrics import (
        aggregate_for_model as _aggregate_for_model,
        calibrated_thresholds,
        mixture_stat as _mixture_stat,
        roc_auc_tpr,
        topk_mean,
    )
except Exception:  # pragma: no cover - allows direct execution from experiments/
    from provenance_metrics import (  # type: ignore
        aggregate_for_model as _aggregate_for_model,
        calibrated_thresholds,
        mixture_stat as _mixture_stat,
        roc_auc_tpr,
        topk_mean,
    )


def _roc(pos: np.ndarray, neg: np.ndarray) -> Dict[str, float]:
    return roc_auc_tpr(pos, neg)


def _calibrated_thresholds(pos: np.ndarray, neg: np.ndarray) -> Dict[str, float]:
    """Empirical thresholds calibrated only on clean/reference scores.

    For a target FPR alpha, choose the smallest threshold whose empirical clean
    false positive rate is <= alpha, then report the corresponding positive
    detection rate. This makes top-k / mixture detectors auditable instead of
    just diagnostic ROC summaries.
    """
    return calibrated_thresholds(pos, neg)


def _welch(pos: np.ndarray, neg: np.ndarray) -> Dict[str, float]:
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    se = np.sqrt(pos.var(ddof=1) / max(len(pos), 1) + neg.var(ddof=1) / max(len(neg), 1))
    t = float((pos.mean() - neg.mean()) / (se + 1e-12))
    df = max(len(pos) + len(neg) - 2, 1)
    p = float(1.0 - sp_stats.t.cdf(t, df))
    return {"t_statistic": t, "p_value": p}


def topk_stat(scores: np.ndarray, frac: float = 0.10) -> float:
    return topk_mean(scores, frac)


def mixture_stat(scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """A lightweight sparse-mixture score.

    Fit null mean/std from negatives, then measure excess mass in the top tail.
    This is not a full EM detector, but is robust and interpretable.
    """
    return _mixture_stat(scores, neg_scores)


def aggregate_for_model(scores: np.ndarray, neg_scores: np.ndarray) -> Dict[str, float]:
    return _aggregate_for_model(scores, neg_scores)


def ensemble_metrics(pos_scores: np.ndarray, neg_scores: np.ndarray) -> Dict[str, Any]:
    pos_scores = np.asarray(pos_scores, dtype=np.float64)
    neg_scores = np.asarray(neg_scores, dtype=np.float64)
    out: Dict[str, Any] = {}

    out["mean"] = {
        **_roc(pos_scores, neg_scores),
        **_welch(pos_scores, neg_scores),
        **_calibrated_thresholds(pos_scores, neg_scores),
    }

    # Bootstrap pseudo-model statistics by chunking scores.  This lets us compute
    # ROC/AUC for aggregate detectors using one image set per model.
    def chunks(x: np.ndarray, size: int = 10):
        return [x[i:i + size] for i in range(0, len(x), size) if len(x[i:i + size]) >= max(3, size // 2)]

    pos_chunks = chunks(pos_scores)
    neg_chunks = chunks(neg_scores)
    if len(pos_chunks) >= 2 and len(neg_chunks) >= 2:
        for name in ["top10", "top20", "max", "mixture"]:
            pvals = []
            nvals = []
            for c in pos_chunks:
                pvals.append(aggregate_for_model(c, neg_scores)[name])
            for c in neg_chunks:
                nvals.append(aggregate_for_model(c, neg_scores)[name])
            p_arr = np.asarray(pvals)
            n_arr = np.asarray(nvals)
            out[name] = {
                **_roc(p_arr, n_arr),
                **_welch(p_arr, n_arr),
                **_calibrated_thresholds(p_arr, n_arr),
            }

    # A practical final score: keep FPR calibrated elsewhere, but report the
    # best AUC detector for diagnostics.
    best = max(out.items(), key=lambda kv: kv[1].get("auc", 0.5))
    out["best_detector"] = {"name": best[0], **best[1]}
    return out
