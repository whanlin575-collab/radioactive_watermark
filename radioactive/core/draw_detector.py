"""
DRAW Detector — Aggregate Cross-Band Correlation Detection
============================================================

Detection principle:
  DRAW-shaped training data has conditional correlations between specific
  DCT frequency bands.  A model trained on this data reproduces these
  correlations in its outputs.

  For each band pair m with direction d_m:
    T_m = (1/N) Σ_n d_m · sign(f_m^n) · g_m^n

  Under H₀ (clean model):  E[T_m] = 0
  Under H₁ (DRAW model):   E[T_m] = α · ρ  (α = retention factor)

  Per-pair z-score:  z_m = T_m · √N / σ̂_m
  Combined via Fisher's method:  χ² = −2 Σ_m log(p_m) ~ χ²(2M)

Per-image score (for AUC / ROC):
  score(x) = Σ_m d_m · sign(f_m) · g_m

References:
  [1] Fisher. "Statistical Methods for Research Workers." 1932. (combination)
  [2] Welch. "The Generalization of Student's Problem." Biometrika 1947.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats as sp_stats


@dataclass
class DRAWDetectionMetrics:
    """Complete detection metrics for DRAW watermark."""
    combined_p_value: float
    combined_chi2: float
    is_watermarked: bool
    per_pair_p_values: List[float]
    per_pair_z_scores: List[float]
    per_pair_correlations: List[float]
    auc: float
    tpr_at_fpr_001: float
    tpr_at_fpr_005: float
    tpr_at_fpr_010: float
    mean_score_suspicious: float
    mean_score_clean: float
    n_suspicious: int
    n_clean: int
    n_pairs: int
    alpha: float = 0.01

    def summary(self) -> str:
        status = "WATERMARKED" if self.is_watermarked else "CLEAN"
        return (
            f"[{status}] p={self.combined_p_value:.2e}, "
            f"χ²={self.combined_chi2:.1f}, "
            f"AUC={self.auc:.4f}, "
            f"TPR@1%={self.tpr_at_fpr_001:.2%}, "
            f"TPR@5%={self.tpr_at_fpr_005:.2%}"
        )

    def to_dict(self) -> dict:
        return {
            "combined_p_value": self.combined_p_value,
            "combined_chi2": self.combined_chi2,
            "is_watermarked": self.is_watermarked,
            "per_pair_p_values": self.per_pair_p_values,
            "per_pair_z_scores": self.per_pair_z_scores,
            "per_pair_correlations": self.per_pair_correlations,
            "auc": self.auc,
            "tpr_at_fpr_001": self.tpr_at_fpr_001,
            "tpr_at_fpr_005": self.tpr_at_fpr_005,
            "tpr_at_fpr_010": self.tpr_at_fpr_010,
            "mean_score_suspicious": self.mean_score_suspicious,
            "mean_score_clean": self.mean_score_clean,
            "n_suspicious": self.n_suspicious,
            "n_clean": self.n_clean,
            "n_pairs": self.n_pairs,
        }


class DRAWDetector:
    """
    Aggregate cross-band correlation detector for DRAW watermarks.

    Usage:
        from radioactive.core.distribution_shaper import DistributionShaper
        shaper = DistributionShaper(key_seed=42)
        detector = DRAWDetector(shaper)
        metrics = detector.detect(vae, suspicious_imgs, clean_imgs)
    """

    def __init__(self, shaper: Any):
        """
        Args:
            shaper: DistributionShaper instance (provides key, pairs, carriers)
        """
        self.shaper = shaper

    def compute_per_image_scores(
        self,
        vae: Any,
        images: List[Any],
        device: str = "cuda",
    ) -> np.ndarray:
        """
        Compute per-image DRAW detection score.

        score(x) = Σ_m d_m · sign(f_m) · g_m

        Returns:
            (N,) array of per-image scores
        """
        src, tgt = self.shaper.compute_features(vae, images, device)
        N, M = src.shape
        scores = np.zeros(N, dtype=np.float64)
        for m in range(M):
            d = self.shaper.directions[m]
            signs = np.sign(src[:, m])
            signs[signs == 0] = 1.0
            scores += d * signs * tgt[:, m]
        return scores

    def aggregate_test(
        self,
        vae: Any,
        images: List[Any],
        device: str = "cuda",
        alpha: float = 0.01,
    ) -> Dict[str, Any]:
        """
        Aggregate correlation test across M band pairs.

        For each pair m:
          T_m = mean(d_m · sign(f_m) · g_m)
          z_m = T_m · √N / σ̂_m
          p_m = 1 − Φ(z_m)    (one-sided, positive direction)

        Combined: χ² = −2 Σ log(p_m), df=2M

        Returns dict with per-pair and combined results.
        """
        src, tgt = self.shaper.compute_features(vae, images, device)
        N, M = src.shape

        p_values = []
        z_scores = []
        correlations = []

        for m in range(M):
            d = self.shaper.directions[m]
            signs = np.sign(src[:, m])
            signs[signs == 0] = 1.0
            products = d * signs * tgt[:, m]

            T_m = float(np.mean(products))
            sigma_m = float(np.std(products, ddof=1))
            if sigma_m < 1e-12:
                sigma_m = 1e-12

            z_m = T_m * np.sqrt(N) / sigma_m
            p_m = float(1.0 - sp_stats.norm.cdf(z_m))
            p_m = max(p_m, 1e-300)

            p_values.append(p_m)
            z_scores.append(float(z_m))

            r_m = float(np.corrcoef(signs, tgt[:, m])[0, 1])
            if np.isnan(r_m):
                r_m = 0.0
            correlations.append(r_m * d)

        chi2_stat = -2.0 * sum(np.log(p) for p in p_values)
        df = 2 * M
        combined_p = float(1.0 - sp_stats.chi2.cdf(chi2_stat, df))

        return {
            "combined_p_value": combined_p,
            "combined_chi2": float(chi2_stat),
            "df": df,
            "is_watermarked": combined_p < alpha,
            "per_pair_p_values": p_values,
            "per_pair_z_scores": z_scores,
            "per_pair_correlations": correlations,
        }

    def detect(
        self,
        vae: Any,
        suspicious_images: List[Any],
        clean_images: List[Any],
        device: str = "cuda",
        alpha: float = 0.01,
    ) -> DRAWDetectionMetrics:
        """
        Full DRAW detection with AUC, TPR@FPR, and aggregate test.
        """
        agg = self.aggregate_test(vae, suspicious_images, device, alpha)

        scores_sus = self.compute_per_image_scores(vae, suspicious_images, device)
        scores_cln = self.compute_per_image_scores(vae, clean_images, device)

        roc = _compute_auc_and_tpr(scores_sus, scores_cln)

        return DRAWDetectionMetrics(
            combined_p_value=agg["combined_p_value"],
            combined_chi2=agg["combined_chi2"],
            is_watermarked=agg["is_watermarked"],
            per_pair_p_values=agg["per_pair_p_values"],
            per_pair_z_scores=agg["per_pair_z_scores"],
            per_pair_correlations=agg["per_pair_correlations"],
            auc=roc["auc"],
            tpr_at_fpr_001=roc["tpr_at_fpr_001"],
            tpr_at_fpr_005=roc["tpr_at_fpr_005"],
            tpr_at_fpr_010=roc["tpr_at_fpr_010"],
            mean_score_suspicious=float(scores_sus.mean()),
            mean_score_clean=float(scores_cln.mean()),
            n_suspicious=len(suspicious_images),
            n_clean=len(clean_images),
            n_pairs=self.shaper.n_pairs,
            alpha=alpha,
        )


def _compute_auc_and_tpr(
    scores_pos: np.ndarray,
    scores_neg: np.ndarray,
) -> Dict[str, float]:
    pos = np.asarray(scores_pos, dtype=np.float64)
    neg = np.asarray(scores_neg, dtype=np.float64)

    labels = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    scores = np.concatenate([pos, neg])
    sorted_idx = np.argsort(-scores)
    sorted_labels = labels[sorted_idx]

    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return {"auc": 0.5, "tpr_at_fpr_001": 0.0,
                "tpr_at_fpr_005": 0.0, "tpr_at_fpr_010": 0.0}

    tp, fp = 0, 0
    tpr_list, fpr_list = [0.0], [0.0]
    for lbl in sorted_labels:
        if lbl == 1:
            tp += 1
        else:
            fp += 1
        tpr_list.append(tp / n_pos)
        fpr_list.append(fp / n_neg)

    tpr_arr = np.array(tpr_list)
    fpr_arr = np.array(fpr_list)
    if hasattr(np, "trapezoid"):
        auc = float(np.trapezoid(tpr_arr, fpr_arr))
    else:
        auc = float(np.trapz(tpr_arr, fpr_arr))

    def _tpr_at_fpr(target):
        idx = np.searchsorted(fpr_arr, target, side="right") - 1
        return float(tpr_arr[max(0, min(idx, len(tpr_arr) - 1))])

    return {
        "auc": auc,
        "tpr_at_fpr_001": _tpr_at_fpr(0.01),
        "tpr_at_fpr_005": _tpr_at_fpr(0.05),
        "tpr_at_fpr_010": _tpr_at_fpr(0.10),
    }
