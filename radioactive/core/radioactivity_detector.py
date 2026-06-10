"""
放射性检测器 (Radioactivity Detector)
=====================================

对标 BitMark / HMark / Meintz-Dubinski ICML 2026 的统一统计检测框架。

指标体系 (与主流论文完全一致):
  1. p-value (Welch t-test)            — Sablayrolles ICML 2020, Meintz ICML 2026
  2. AUC (per-image ROC)               — BitMark, HMark
  3. TPR@FPR=1% / TPR@FPR=5%          — BitMark Table 1, HMark Table 2
  4. Bit Accuracy (multi-user)         — BitMark §4.3
  5. t-statistic                       — 效果量

核心: Welch two-sample t-test
  H₀: μ_B ≤ μ_C  (下游模型未训练于水印数据)
  H₁: μ_B > μ_C
  t = (ℓ̄_B - ℓ̄_C) / √(s²_B/n_B + s²_C/n_C)

参考文献:
  [1] Meintz, Dubinski et al. "Radioactive Watermarks." ICML 2026.
  [2] Sablayrolles et al. "Radioactive data." ICML 2020.
  [3] BitMark: Model-level watermark for diffusion models.
  [4] HMark: h-space semantic watermark.
  [5] Welch. Biometrika 1947.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats as sp_stats

from .payload_codec import PayloadCodec, PayloadDecoding, PayloadRegistry


@dataclass
class DetectionMetrics:
    """完整检测指标 — 对标 BitMark / HMark 的报告格式。"""
    p_value: float
    t_statistic: float
    is_radioactive: bool
    auc: float
    tpr_at_fpr_001: float
    tpr_at_fpr_005: float
    tpr_at_fpr_010: float
    mean_suspicious: float
    mean_clean: float
    std_suspicious: float
    std_clean: float
    n_suspicious: int
    n_clean: int
    alpha: float = 0.01

    def summary(self) -> str:
        status = "RADIOACTIVE" if self.is_radioactive else "CLEAN"
        return (
            f"[{status}] p={self.p_value:.2e}, t={self.t_statistic:.2f}, "
            f"AUC={self.auc:.4f}, "
            f"TPR@1%={self.tpr_at_fpr_001:.2%}, TPR@5%={self.tpr_at_fpr_005:.2%}"
        )

    def table_row(self) -> str:
        return (
            f"p={self.p_value:.2e} | t={self.t_statistic:.2f} | "
            f"AUC={self.auc:.4f} | TPR@1%={self.tpr_at_fpr_001:.2%} | "
            f"TPR@5%={self.tpr_at_fpr_005:.2%}"
        )

    def to_dict(self) -> dict:
        return {
            "p_value": self.p_value,
            "t_statistic": self.t_statistic,
            "is_radioactive": self.is_radioactive,
            "auc": self.auc,
            "tpr_at_fpr_001": self.tpr_at_fpr_001,
            "tpr_at_fpr_005": self.tpr_at_fpr_005,
            "tpr_at_fpr_010": self.tpr_at_fpr_010,
            "mean_suspicious": self.mean_suspicious,
            "mean_clean": self.mean_clean,
            "n_suspicious": self.n_suspicious,
            "n_clean": self.n_clean,
        }


def compute_auc_and_tpr(
    scores_pos: np.ndarray,
    scores_neg: np.ndarray,
) -> Dict[str, float]:
    """
    从正样本/负样本的水印分数计算 AUC 和 TPR@FPR 指标。
    对标 BitMark Table 1 / HMark Table 2 的计算方式。

    正样本 = 可疑模型生成的图像 (应该有更高的分数)
    负样本 = 干净模型生成的图像

    Returns:
        dict with auc, tpr_at_fpr_001, tpr_at_fpr_005, tpr_at_fpr_010
    """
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

    tp = 0
    fp = 0
    tpr_list = [0.0]
    fpr_list = [0.0]

    for i in range(len(sorted_labels)):
        if sorted_labels[i] == 1:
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

    def _tpr_at_fpr(target_fpr):
        idx = np.searchsorted(fpr_arr, target_fpr, side="right") - 1
        idx = max(0, min(idx, len(tpr_arr) - 1))
        return float(tpr_arr[idx])

    return {
        "auc": auc,
        "tpr_at_fpr_001": _tpr_at_fpr(0.01),
        "tpr_at_fpr_005": _tpr_at_fpr(0.05),
        "tpr_at_fpr_010": _tpr_at_fpr(0.10),
    }


def compute_watermark_scores(
    vae: Any,
    images: List[Any],
    carrier: np.ndarray,
    mu_clean: Optional[np.ndarray] = None,
    device: str = "cuda",
    batch_size: int = 16,
    sigma_clean: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute T(x) = <E(x) - mu_clean, v_w>.

    If ``sigma_clean`` (per-dimension stddev of clean latents) is provided,
    apply diagonal Mahalanobis whitening:

        s = sum_j ((z_j - mu_j) / sigma_j) * (v_j / sigma_j)

    This is the first-principles fix for the anisotropic clean-latent
    covariance that inflates the 1% FPR threshold; whitening flattens the
    null distribution's upper tail, which directly improves TPR@1% / TPR@5%
    without changing the watermark or the trained model.
    """
    import torch
    from PIL import Image as PILImage

    carrier_f = np.asarray(carrier, dtype=np.float64).flatten()
    all_latents = []
    N = len(images)

    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        batch_imgs = images[start:end]

        tensors = []
        for img in batch_imgs:
            if isinstance(img, PILImage.Image):
                arr = np.array(img.convert("RGB")).astype(np.float32) / 255.0
            else:
                arr = np.asarray(img).astype(np.float32)
                if arr.max() > 1.5:
                    arr = arr / 255.0
            tensors.append(torch.from_numpy(arr).permute(2, 0, 1))

        batch_t = torch.stack(tensors).to(device=device, dtype=vae.dtype) * 2.0 - 1.0

        with torch.no_grad():
            z = vae.encode(batch_t).latent_dist.mean
            z = z * vae.config.scaling_factor

        all_latents.append(z.cpu().float().numpy().reshape(len(batch_imgs), -1))

    latents = np.concatenate(all_latents, axis=0).astype(np.float64)

    if mu_clean is not None:
        latents = latents - mu_clean[np.newaxis, :]

    if sigma_clean is not None:
        sig = np.asarray(sigma_clean, dtype=np.float64).flatten()
        sig = np.maximum(sig, 1e-6)
        latents_w = latents / sig[np.newaxis, :]
        carrier_w = carrier_f / sig
        scores = latents_w @ carrier_w
    else:
        scores = latents @ carrier_f
    return scores


def welch_t_test(
    scores_suspicious: np.ndarray,
    scores_clean: np.ndarray,
    alpha: float = 0.01,
) -> Tuple[float, float, bool, float]:
    """
    Welch two-sample t-test (one-sided).
    Returns: (p_value, t_statistic, is_radioactive, df)
    """
    s_B = np.asarray(scores_suspicious, dtype=np.float64)
    s_C = np.asarray(scores_clean, dtype=np.float64)

    n_B, n_C = len(s_B), len(s_C)
    mean_B, mean_C = float(s_B.mean()), float(s_C.mean())
    var_B = float(s_B.var(ddof=1)) if n_B > 1 else 1.0
    var_C = float(s_C.var(ddof=1)) if n_C > 1 else 1.0

    se = np.sqrt(var_B / n_B + var_C / n_C)
    t_stat = (mean_B - mean_C) / (se + 1e-12)

    df_num = (var_B / n_B + var_C / n_C) ** 2
    df_den = ((var_B / n_B) ** 2 / max(n_B - 1, 1) +
              (var_C / n_C) ** 2 / max(n_C - 1, 1))
    df = max(df_num / (df_den + 1e-12), 1.0)

    p_value = float(1.0 - sp_stats.t.cdf(t_stat, df))
    return p_value, float(t_stat), (p_value < alpha), df


def full_detection(
    vae: Any,
    suspicious_images: List[Any],
    clean_images: List[Any],
    carrier: np.ndarray,
    mu_clean: Optional[np.ndarray] = None,
    alpha: float = 0.01,
    device: str = "cuda",
) -> DetectionMetrics:
    """
    完整放射性检测 — 包含 p-value + AUC + TPR@FPR。
    对标 BitMark / HMark / Meintz 的统一检测协议。
    """
    scores_B = compute_watermark_scores(vae, suspicious_images, carrier, mu_clean, device)
    scores_C = compute_watermark_scores(vae, clean_images, carrier, mu_clean, device)

    p_value, t_stat, is_radio, _ = welch_t_test(scores_B, scores_C, alpha)
    roc = compute_auc_and_tpr(scores_B, scores_C)

    return DetectionMetrics(
        p_value=p_value,
        t_statistic=t_stat,
        is_radioactive=is_radio,
        auc=roc["auc"],
        tpr_at_fpr_001=roc["tpr_at_fpr_001"],
        tpr_at_fpr_005=roc["tpr_at_fpr_005"],
        tpr_at_fpr_010=roc["tpr_at_fpr_010"],
        mean_suspicious=float(scores_B.mean()),
        mean_clean=float(scores_C.mean()),
        std_suspicious=float(scores_B.std()),
        std_clean=float(scores_C.std()),
        n_suspicious=len(scores_B),
        n_clean=len(scores_C),
        alpha=alpha,
    )


def extract_bits(
    vae: Any,
    images: List[Any],
    carriers: List[np.ndarray],
    mu_clean: Optional[np.ndarray] = None,
    device: str = "cuda",
) -> Dict[str, Any]:
    """
    Multi-bit watermark extraction.

    For K orthogonal carriers, extracts K bits from generated images:
      bit_k = 1  if mean(⟨z - μ, v_k⟩) > 0  else 0

    Theoretical basis: orthogonal carriers produce independent projections
    (Vershynin 2018, §3), so each bit is decoded independently.

    Returns:
        dict with decoded_bits, per_bit_scores, per_bit_confidence
    """
    decoded_bits = []
    scores_per_bit = []
    confidence_per_bit = []

    for k, carrier in enumerate(carriers):
        scores = compute_watermark_scores(vae, images, carrier, mu_clean, device)
        mean_score = float(scores.mean())
        std_score = float(scores.std()) if len(scores) > 1 else 1.0
        bit = 1 if mean_score > 0 else 0
        conf = abs(mean_score) / (std_score / np.sqrt(len(scores)) + 1e-12)
        decoded_bits.append(bit)
        scores_per_bit.append(mean_score)
        confidence_per_bit.append(conf)

    return {
        "decoded_bits": decoded_bits,
        "scores": scores_per_bit,
        "confidence": confidence_per_bit,
        "n_bits": len(carriers),
        "n_images": len(images),
    }


def extract_soft_bits(
    vae: Any,
    images: List[Any],
    carriers: List[np.ndarray],
    mu_clean: Optional[np.ndarray] = None,
    device: str = "cuda",
) -> Dict[str, Any]:
    """
    Multi-bit extraction with soft reliability outputs.

    For each carrier v_k:
        y_{i,k} = <z_i - mu, v_k>
        mean_k  = average_i y_{i,k}
        llr_k   = mean_k / (std_k / sqrt(n) + eps)
    """
    decoded_bits = []
    scores_per_bit = []
    std_per_bit = []
    llr_per_bit = []
    confidence_per_bit = []
    n_images = len(images)

    for carrier in carriers:
        scores = compute_watermark_scores(vae, images, carrier, mu_clean, device)
        mean_score = float(scores.mean())
        std_score = float(scores.std()) if len(scores) > 1 else 1.0
        llr = mean_score / (std_score / np.sqrt(max(n_images, 1)) + 1e-12)
        bit = 1 if mean_score > 0 else 0
        decoded_bits.append(bit)
        scores_per_bit.append(mean_score)
        std_per_bit.append(std_score)
        llr_per_bit.append(float(llr))
        confidence_per_bit.append(abs(float(llr)))

    return {
        "decoded_bits": decoded_bits,
        "scores": scores_per_bit,
        "std": std_per_bit,
        "llr": llr_per_bit,
        "confidence": confidence_per_bit,
        "n_bits": len(carriers),
        "n_images": n_images,
    }


def compute_bit_accuracy(
    decoded_bits: List[int],
    ground_truth_bits: List[int],
) -> Dict[str, float]:
    """
    Compute bit accuracy between decoded and ground truth payloads.
    Matches BitMark §4.3 / HMark bit-level recovery metric.
    """
    K = len(ground_truth_bits)
    assert len(decoded_bits) == K
    correct = sum(1 for d, g in zip(decoded_bits, ground_truth_bits) if d == g)
    return {
        "bit_accuracy": correct / K,
        "bit_error_rate": 1.0 - (correct / K if K > 0 else 0.0),
        "n_correct": correct,
        "n_total": K,
        "per_bit_correct": [int(d == g) for d, g in zip(decoded_bits, ground_truth_bits)],
    }


def summarize_bitwise_channel(
    decoded_bits: List[int],
    ground_truth_bits: List[int],
    llr: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """
    Summarize a multibit decode channel with BER and LLR diagnostics.
    """
    acc = compute_bit_accuracy(decoded_bits, ground_truth_bits)
    llr_vals = [float(v) for v in (llr or [])]
    abs_llr = [abs(v) for v in llr_vals]
    wrong_idx = [i for i, ok in enumerate(acc["per_bit_correct"]) if not ok]
    wrong_abs_llr = [abs_llr[i] for i in wrong_idx if i < len(abs_llr)]
    return {
        **acc,
        "mean_abs_llr": float(np.mean(abs_llr)) if abs_llr else None,
        "min_abs_llr": float(np.min(abs_llr)) if abs_llr else None,
        "worst_bit_index": int(np.argmin(abs_llr)) if abs_llr else None,
        "wrong_bit_indices": wrong_idx,
        "mean_wrong_abs_llr": float(np.mean(wrong_abs_llr)) if wrong_abs_llr else None,
    }


def decode_payload_from_images(
    vae: Any,
    images: List[Any],
    carriers: List[np.ndarray],
    payload_codec: PayloadCodec,
    mu_clean: Optional[np.ndarray] = None,
    device: str = "cuda",
    registry: Optional[PayloadRegistry] = None,
    payload_type: str = "registry",
    payload_bit_len: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Primary model-level black-box multibit decode.

    Returns hard bits, LLRs, and parsed payload.
    """
    soft = extract_soft_bits(vae, images, carriers, mu_clean, device)
    logical = payload_codec.decode_bits(llr=soft["llr"])
    logical_bits = list(logical["logical_bits"])

    if payload_type == "registry":
        payload = payload_codec.decode_registry_payload(
            llr=soft["llr"],
            registry=registry,
        )
    elif payload_type == "raw":
        if payload_bit_len is None:
            raise ValueError("payload_bit_len required for raw payload decode")
        payload = payload_codec.decode_raw_payload(
            payload_bit_len=payload_bit_len,
            llr=soft["llr"],
        )
    elif payload_type == "text":
        if payload_bit_len is None:
            raise ValueError("payload_bit_len required for text payload decode")
        payload = payload_codec.decode_text_payload(
            payload_bit_len=payload_bit_len,
            llr=soft["llr"],
        )
    else:
        raise ValueError(f"Unknown payload_type: {payload_type}")

    return {
        "soft_bits": soft,
        "logical_bits": logical_bits,
        "logical_scores": logical["scores"],
        "logical_confidence": logical["confidence"],
        "payload": payload,
    }


def extract_grouped_bits_single_image(
    vae: Any,
    image: Any,
    grouped_carriers: List[List[np.ndarray]],
    mu_clean: Optional[np.ndarray] = None,
    device: str = "cuda",
) -> Dict[str, Any]:
    """
    Secondary witness decoder for a single image.

    Each logical bit is represented by a group of orthogonal carriers.
    Voting/aggregation happens within the group.
    """
    logical_bits = []
    logical_scores = []
    logical_confidence = []
    subcarrier_scores: List[List[float]] = []

    for group in grouped_carriers:
        group_vals = []
        for carrier in group:
            score = compute_watermark_scores(vae, [image], carrier, mu_clean, device)[0]
            group_vals.append(float(score))
        agg = float(np.mean(group_vals))
        bit = 1 if agg > 0 else 0
        conf = abs(agg) / (float(np.std(group_vals)) + 1e-12) if len(group_vals) > 1 else abs(agg)
        logical_bits.append(bit)
        logical_scores.append(agg)
        logical_confidence.append(float(conf))
        subcarrier_scores.append(group_vals)

    return {
        "decoded_bits": logical_bits,
        "scores": logical_scores,
        "confidence": logical_confidence,
        "subcarrier_scores": subcarrier_scores,
        "n_bits": len(grouped_carriers),
        "group_size": len(grouped_carriers[0]) if grouped_carriers else 0,
        "n_images": 1,
    }


def decode_payload_single_image_witness(
    vae: Any,
    image: Any,
    grouped_carriers: List[List[np.ndarray]],
    payload_codec: PayloadCodec,
    mu_clean: Optional[np.ndarray] = None,
    device: str = "cuda",
    registry: Optional[PayloadRegistry] = None,
    payload_type: str = "registry",
    payload_bit_len: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Secondary single-image witness decode.
    """
    grouped = extract_grouped_bits_single_image(
        vae=vae,
        image=image,
        grouped_carriers=grouped_carriers,
        mu_clean=mu_clean,
        device=device,
    )
    logical_bits = grouped["decoded_bits"]
    if payload_type == "registry":
        payload = payload_codec.decode_registry_payload(
            hard_bits=logical_bits,
            registry=registry,
            repeat=1,
        )
    elif payload_type == "raw":
        if payload_bit_len is None:
            raise ValueError("payload_bit_len required for raw payload decode")
        payload = payload_codec.decode_raw_payload(
            payload_bit_len=payload_bit_len,
            hard_bits=logical_bits,
            repeat=1,
        )
    elif payload_type == "text":
        if payload_bit_len is None:
            raise ValueError("payload_bit_len required for text payload decode")
        payload = payload_codec.decode_text_payload(
            payload_bit_len=payload_bit_len,
            hard_bits=logical_bits,
            repeat=1,
        )
    else:
        raise ValueError(f"Unknown payload_type: {payload_type}")

    return {
        "grouped_bits": grouped,
        "payload": payload,
    }


def summarize_payload_decode(
    payload: PayloadDecoding,
    logical_scores: Optional[List[float]] = None,
    logical_confidence: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """
    Flatten the most important payload decode fields for JSON reporting.
    """
    scores = [float(v) for v in (logical_scores or [])]
    conf = [float(v) for v in (logical_confidence or [])]
    return {
        "payload_type": payload.payload_type,
        "fields": payload.fields,
        "crc_valid": bool(payload.crc_valid),
        "payload_recovered": bool(payload.payload_recovered),
        "resolved_text": payload.resolved_text,
        "resolved_text_match": payload.resolved_text_match,
        "ecc_repeat": int(payload.ecc_repeat),
        "decode_mode": payload.decode_mode,
        "logical_bit_count": len(payload.logical_bits),
        "mean_logical_score": float(np.mean(scores)) if scores else None,
        "mean_logical_confidence": float(np.mean(conf)) if conf else None,
    }


def ownership_attribution(
    vae: Any,
    suspicious_images: List[Any],
    clean_images: List[Any],
    carriers: Dict[int, np.ndarray],
    mu_clean: Optional[np.ndarray] = None,
    alpha: float = 0.01,
    device: str = "cuda",
) -> Dict[str, Any]:
    """
    多用户所有权归属 — 对标 BitMark §4.3 bit accuracy。

    对每个用户的载波 v_w[u] 做 t-test，归属给 t-stat 最大的用户。

    Returns:
        dict with:
          per_user: {user_id: DetectionMetrics}
          attributed_user: int (argmax t-stat)
          bit_accuracy: float (1.0 if correct, 0.0 otherwise — 单模型场景)
    """
    scores_clean_cache = {}
    per_user = {}

    for uid, carrier in carriers.items():
        scores_B = compute_watermark_scores(vae, suspicious_images, carrier, mu_clean, device)

        if uid not in scores_clean_cache:
            scores_C = compute_watermark_scores(vae, clean_images, carrier, mu_clean, device)
            scores_clean_cache[uid] = scores_C
        else:
            scores_C = scores_clean_cache[uid]

        p_value, t_stat, is_radio, _ = welch_t_test(scores_B, scores_C, alpha)
        roc = compute_auc_and_tpr(scores_B, scores_C)

        per_user[uid] = DetectionMetrics(
            p_value=p_value, t_statistic=t_stat, is_radioactive=is_radio,
            auc=roc["auc"],
            tpr_at_fpr_001=roc["tpr_at_fpr_001"],
            tpr_at_fpr_005=roc["tpr_at_fpr_005"],
            tpr_at_fpr_010=roc["tpr_at_fpr_010"],
            mean_suspicious=float(scores_B.mean()),
            mean_clean=float(scores_C.mean()),
            std_suspicious=float(scores_B.std()),
            std_clean=float(scores_C.std()),
            n_suspicious=len(scores_B), n_clean=len(scores_C),
            alpha=alpha,
        )

    if per_user:
        attributed = max(per_user.keys(), key=lambda u: per_user[u].t_statistic)
    else:
        attributed = -1

    return {
        "per_user": per_user,
        "attributed_user": attributed,
    }


def multi_carrier_detection(
    vae: Any,
    suspicious_images: List[Any],
    clean_images: List[Any],
    carriers: np.ndarray,
    mu_clean: Optional[np.ndarray] = None,
    alpha: float = 0.01,
    device: str = "cuda",
) -> Dict[str, Any]:
    """
    Multi-carrier Fisher combination test.

    Given K orthogonal carriers, run per-carrier Welch t-test and
    combine via Fisher's method (Fisher 1932):

      chi2 = -2 * sum_k log(p_k)

    Under H_0, chi2 ~ chi-squared(2K) because each p_k ~ Uniform[0,1]
    and the carriers are orthogonal so the test statistics are
    approximately independent (for Gaussian latents, projections onto
    orthogonal directions are independent -- a classical result).

    Returns:
        dict with per-carrier results and combined p-value
    """
    if carriers.ndim == 1:
        carriers = carriers.reshape(1, -1)
    K = carriers.shape[0]

    per_carrier = []
    p_values = []

    for k in range(K):
        r = full_detection(vae, suspicious_images, clean_images,
                           carriers[k], mu_clean, alpha, device)
        per_carrier.append(r)
        p_values.append(max(r.p_value, 1e-300))

    if K == 1:
        combined_p = p_values[0]
    else:
        chi2_stat = -2.0 * sum(np.log(p) for p in p_values)
        combined_p = float(1.0 - sp_stats.chi2.cdf(chi2_stat, 2 * K))

    best = max(range(K), key=lambda k: per_carrier[k].t_statistic)

    return {
        "combined_p_value": combined_p,
        "is_radioactive": combined_p < alpha,
        "per_carrier": [r.to_dict() for r in per_carrier],
        "best_carrier_idx": best,
        "best_metrics": per_carrier[best],
        "n_carriers": K,
    }
