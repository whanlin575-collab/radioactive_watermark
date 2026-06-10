"""Unified metrics for training-data provenance experiments.

The paper-facing protocol uses the same primitives everywhere:
per-image scores -> model-level statistic -> null-calibrated TPR@FPR.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Sequence

import numpy as np


FPR_TARGETS: tuple[float, ...] = (0.01, 0.05, 0.10)


def _label(alpha: float) -> str:
    return f"{int(round(alpha * 100)):03d}"


def roc_auc_tpr(
    pos: Sequence[float] | np.ndarray,
    neg: Sequence[float] | np.ndarray,
    fpr_targets: Iterable[float] = FPR_TARGETS,
) -> Dict[str, float]:
    """Compute AUC and TPR@FPR with the repository-wide ``FPR <= alpha`` rule."""
    pos_arr = np.asarray(pos, dtype=np.float64).reshape(-1)
    neg_arr = np.asarray(neg, dtype=np.float64).reshape(-1)
    if pos_arr.size == 0 or neg_arr.size == 0:
        out = {"auc": 0.5}
        out.update({f"tpr_at_fpr_{_label(a)}": 0.0 for a in fpr_targets})
        return out

    scores = np.concatenate([pos_arr, neg_arr])
    labels = np.concatenate([np.ones(pos_arr.size), np.zeros(neg_arr.size)])
    order = np.argsort(-scores, kind="mergesort")
    sorted_labels = labels[order]

    tp = np.cumsum(sorted_labels == 1)
    fp = np.cumsum(sorted_labels == 0)
    tpr = np.r_[0.0, tp / max(pos_arr.size, 1)]
    fpr = np.r_[0.0, fp / max(neg_arr.size, 1)]
    if hasattr(np, "trapezoid"):
        auc = float(np.trapezoid(tpr, fpr))
    else:
        auc = float(np.trapz(tpr, fpr))

    out = {"auc": auc}
    for alpha in fpr_targets:
        ok = np.where(fpr <= alpha)[0]
        out[f"tpr_at_fpr_{_label(alpha)}"] = float(tpr[ok[-1]]) if ok.size else 0.0
    return out


def calibrated_thresholds(
    pos: Sequence[float] | np.ndarray,
    neg: Sequence[float] | np.ndarray,
    fpr_targets: Iterable[float] = FPR_TARGETS,
) -> Dict[str, float]:
    """Empirical clean-null thresholds and TPR under the same threshold."""
    pos_arr = np.asarray(pos, dtype=np.float64).reshape(-1)
    neg_arr = np.asarray(neg, dtype=np.float64).reshape(-1)
    out: Dict[str, float] = {}
    if pos_arr.size == 0 or neg_arr.size == 0:
        for alpha in fpr_targets:
            label = _label(alpha)
            out[f"cal_threshold_fpr_{label}"] = float("inf")
            out[f"cal_empirical_fpr_{label}"] = 0.0
            out[f"cal_tpr_at_fpr_{label}"] = 0.0
        return out
    candidates = np.r_[np.sort(np.unique(neg_arr)), np.inf]
    for alpha in fpr_targets:
        label = _label(alpha)
        best_thr = float("inf")
        best_tpr = 0.0
        best_fpr = 0.0
        for thr in candidates:
            fpr = float(np.mean(neg_arr >= thr))
            if fpr <= alpha:
                tpr = float(np.mean(pos_arr >= thr))
                if tpr >= best_tpr or best_thr == float("inf"):
                    best_thr = float(thr)
                    best_tpr = tpr
                    best_fpr = fpr
        out[f"cal_threshold_fpr_{label}"] = best_thr
        out[f"cal_empirical_fpr_{label}"] = best_fpr
        out[f"cal_tpr_at_fpr_{label}"] = best_tpr
    return out


def topk_mean(scores: Sequence[float] | np.ndarray, frac: float = 0.10) -> float:
    arr = np.sort(np.asarray(scores, dtype=np.float64).reshape(-1))
    if arr.size == 0:
        return 0.0
    k = max(1, int(np.ceil(arr.size * frac)))
    return float(arr[-k:].mean())


def mixture_stat(scores: Sequence[float] | np.ndarray, neg_scores: Sequence[float] | np.ndarray) -> float:
    arr = np.asarray(scores, dtype=np.float64).reshape(-1)
    neg = np.asarray(neg_scores, dtype=np.float64).reshape(-1)
    if arr.size == 0 or neg.size == 0:
        return 0.0
    z = (arr - float(neg.mean())) / (float(neg.std()) + 1e-6)
    return float(np.log1p(np.exp(z - 2.0)).mean())


def aggregate_scores(scores: np.ndarray, neg_scores: np.ndarray, detector: str) -> float:
    if detector == "mean":
        return float(np.mean(scores))
    if detector == "top10":
        return topk_mean(scores, 0.10)
    if detector == "top20":
        return topk_mean(scores, 0.20)
    if detector == "max":
        return float(np.max(scores))
    if detector == "mixture":
        return mixture_stat(scores, neg_scores)
    raise ValueError(f"unknown detector: {detector}")


def aggregate_for_model(scores: np.ndarray, neg_scores: np.ndarray) -> Dict[str, float]:
    return {
        name: aggregate_scores(np.asarray(scores, dtype=np.float64), np.asarray(neg_scores, dtype=np.float64), name)
        for name in ["mean", "top10", "top20", "max", "mixture"]
    }


def whiten_scores(scores: np.ndarray, ref: np.ndarray) -> np.ndarray:
    ref_arr = np.asarray(ref, dtype=np.float64).reshape(-1)
    return (np.asarray(scores, dtype=np.float64).reshape(-1) - float(ref_arr.mean())) / (float(ref_arr.std()) + 1e-6)


@dataclass(frozen=True)
class BootstrapResult:
    detector: str
    n_query: int
    auc: float
    tpr_at_fpr_001: float
    tpr_at_fpr_005: float
    tpr_at_fpr_010: float
    pos_mean: float
    neg_mean: float
    bootstrap_replace: bool

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


def bootstrap_detector(
    pos_pool: np.ndarray,
    neg_pool: np.ndarray,
    n_query: int,
    boot: int,
    detector: str,
    rng: np.random.Generator,
    replace: bool | None = None,
) -> BootstrapResult:
    """Bootstrap model-level null calibration for one detector/query budget.

    If the existing score pool is smaller than ``n_query``, the function samples
    with replacement and records that fact. This keeps old 150-score checkpoints
    usable while making new 200-query runs honest when larger pools exist.
    """
    pos = np.asarray(pos_pool, dtype=np.float64).reshape(-1)
    neg = np.asarray(neg_pool, dtype=np.float64).reshape(-1)
    if pos.size == 0 or neg.size == 0:
        return BootstrapResult(detector, n_query, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, True)
    do_replace = bool(replace) if replace is not None else (pos.size < n_query or neg.size < n_query)
    pos_vals = np.empty(boot, dtype=np.float64)
    neg_vals = np.empty(boot, dtype=np.float64)
    for b in range(boot):
        ip = rng.choice(pos.size, size=n_query, replace=do_replace)
        ineg = rng.choice(neg.size, size=n_query, replace=do_replace)
        ps = pos[ip]
        ns = neg[ineg]
        pos_vals[b] = aggregate_scores(ps, neg, detector)
        neg_vals[b] = aggregate_scores(ns, neg, detector)
    metrics = roc_auc_tpr(pos_vals, neg_vals)
    return BootstrapResult(
        detector=detector,
        n_query=int(n_query),
        auc=float(metrics["auc"]),
        tpr_at_fpr_001=float(metrics["tpr_at_fpr_001"]),
        tpr_at_fpr_005=float(metrics["tpr_at_fpr_005"]),
        tpr_at_fpr_010=float(metrics["tpr_at_fpr_010"]),
        pos_mean=float(pos_vals.mean()),
        neg_mean=float(neg_vals.mean()),
        bootstrap_replace=do_replace,
    )


def best_headline(rows: List[Mapping[str, Any]], tpr_first: bool = True) -> Mapping[str, Any]:
    """Pick the detector row used for paper headline metrics."""
    if not rows:
        return {}
    if tpr_first:
        return max(rows, key=lambda r: (
            float(r.get("tpr_at_fpr_005", 0.0)),
            float(r.get("tpr_at_fpr_001", 0.0)),
            float(r.get("auc", 0.5)),
        ))
    return max(rows, key=lambda r: (
        float(r.get("auc", 0.5)),
        float(r.get("tpr_at_fpr_005", 0.0)),
        float(r.get("tpr_at_fpr_001", 0.0)),
    ))
