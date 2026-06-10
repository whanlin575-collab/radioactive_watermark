"""
Model Lineage Tracking via Orthogonal Cumulative Carriers
==========================================================

Tracks the ownership chain of a diffusion model through multiple
fine-tuning stages.  Each entity in the supply chain adds its own
carrier via cumulative MNT, and all previous carriers remain detectable.

Theoretical basis:
  - Johnson–Lindenstrauss lemma (carriers are near-orthogonal in R^d)
  - Cumulative MNT: target = ε − δ·Σ v_k (previous + current carriers)
  - Additive bias is linear → orthogonal carriers don't interfere

Usage:
    tracker = LineageTracker(key_seed=42, n_entities=3, delta=5.0)
    carriers = tracker.get_carriers()
    carrier_flat, eff_delta = tracker.build_cumulative_carrier(depth=2)
    results = tracker.detect_all(vae, gen_images, clean_images, mu_clean)
    lineage = tracker.reconstruct_lineage(results)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats as sp_stats


@dataclass
class LineageDetection:
    """Detection result for a single carrier in a lineage chain."""
    entity_id: int
    carrier_index: int
    auc: float
    p_value: float
    t_statistic: float
    is_detected: bool
    mean_suspicious: float
    mean_clean: float


@dataclass
class LineageResult:
    """Full lineage reconstruction result."""
    detections: List[LineageDetection]
    detected_entities: List[int]
    lineage_depth: int
    lineage_chain: str


class LineageTracker:
    """
    Manages orthogonal carriers for multi-entity lineage tracking.

    Each entity k in the chain gets a unique carrier v_k.  At training
    depth d, the cumulative MNT target is:
        ε_target = ε − δ · (v_1 + v_2 + ... + v_d)

    Because v_i ⊥ v_j, detection of v_k in generated images uses a
    simple projection test: T_k = ⟨z_gen − μ_clean, v_k⟩
    """

    def __init__(
        self,
        key_seed: int = 42,
        n_entities: int = 3,
        latent_dim: int = 16384,
        delta: float = 5.0,
    ):
        self.key_seed = key_seed
        self.n_entities = n_entities
        self.latent_dim = latent_dim
        self.delta = delta

        self._carriers = self._generate_orthogonal_carriers()
        self._verify_orthogonality()

    def _generate_orthogonal_carriers(self) -> List[np.ndarray]:
        """
        Generate n_entities orthogonal unit carriers in R^d using
        seeded random generation + Gram-Schmidt orthogonalization.

        For d = 16384 and n ≤ 100, random vectors are already
        near-orthogonal (|cos| ≈ 1/√d ≈ 0.008).  Gram-Schmidt
        makes them exactly orthogonal.
        """
        rng = np.random.RandomState(self.key_seed)
        carriers = []
        for i in range(self.n_entities):
            v = rng.randn(self.latent_dim).astype(np.float64)
            for prev in carriers:
                v -= np.dot(v, prev) * prev
            norm = np.linalg.norm(v)
            if norm < 1e-10:
                raise ValueError(
                    f"Carrier {i} became degenerate during orthogonalization. "
                    f"Reduce n_entities or increase latent_dim."
                )
            v /= norm
            carriers.append(v)
        return carriers

    def _verify_orthogonality(self, tol: float = 1e-10):
        """Verify pairwise orthogonality of carriers."""
        for i in range(len(self._carriers)):
            for j in range(i + 1, len(self._carriers)):
                cos = abs(float(self._carriers[i] @ self._carriers[j]))
                if cos > tol:
                    raise ValueError(
                        f"Carriers {i} and {j} not orthogonal: "
                        f"|cos| = {cos:.2e} > {tol:.2e}"
                    )

    def get_carrier(self, entity_id: int) -> np.ndarray:
        """Get the unit carrier for entity_id (0-indexed)."""
        if entity_id < 0 or entity_id >= self.n_entities:
            raise IndexError(
                f"entity_id {entity_id} out of range [0, {self.n_entities})"
            )
        return self._carriers[entity_id].copy()

    def get_carriers(self) -> List[np.ndarray]:
        """Get all carriers."""
        return [c.copy() for c in self._carriers]

    def get_grouped_carriers(
        self,
        n_bits: int,
        group_size: int = 1,
        offset: int = 0,
    ) -> List[List[np.ndarray]]:
        """
        Return grouped orthogonal carriers for witness-mode decoding.

        Example:
            n_bits=8, group_size=4 => 32 carriers arranged as 8 groups.
        """
        if n_bits <= 0:
            raise ValueError("n_bits must be positive")
        if group_size <= 0:
            raise ValueError("group_size must be positive")

        needed = n_bits * group_size
        begin = int(offset)
        end = begin + needed
        if end > self.n_entities:
            raise ValueError(
                f"Not enough carriers: need {needed} from offset {begin}, "
                f"but tracker only has {self.n_entities}"
            )

        groups: List[List[np.ndarray]] = []
        idx = begin
        for _ in range(n_bits):
            groups.append([self.get_carrier(idx + j) for j in range(group_size)])
            idx += group_size
        return groups

    def plan_payload_layout(
        self,
        logical_bits: int,
        ecc_repeat: int = 1,
        witness_group_size: int = 1,
        payload_offset: int = 0,
    ) -> Dict[str, int]:
        logical_bits = int(logical_bits)
        ecc_repeat = max(1, int(ecc_repeat))
        witness_group_size = max(1, int(witness_group_size))
        payload_offset = int(payload_offset)

        codeword_bits = logical_bits * ecc_repeat
        witness_offset = payload_offset + codeword_bits
        witness_carriers = logical_bits * witness_group_size
        total_needed = codeword_bits + witness_carriers
        end = payload_offset + total_needed
        if end > self.n_entities:
            raise ValueError(
                f"Need {total_needed} carriers from offset {payload_offset}, "
                f"but tracker only has {self.n_entities}"
            )
        return {
            "logical_bits": logical_bits,
            "ecc_repeat": ecc_repeat,
            "codeword_bits": codeword_bits,
            "payload_offset": payload_offset,
            "payload_end": payload_offset + codeword_bits,
            "witness_group_size": witness_group_size,
            "witness_offset": witness_offset,
            "witness_carriers": witness_carriers,
            "total_needed": total_needed,
        }

    def required_carriers_for_layout(
        self,
        codeword_bits: int,
        witness_logical_bits: int = 0,
        witness_group_size: int = 0,
    ) -> int:
        """
        Report the total carrier count needed for a payload layout.

        Layout convention:
          - [0 : codeword_bits) reserved for model-level codeword carriers
          - [codeword_bits : codeword_bits + witness_logical_bits*group_size)
            reserved for single-image witness grouped carriers
        """
        codeword_bits = max(0, int(codeword_bits))
        witness_logical_bits = max(0, int(witness_logical_bits))
        witness_group_size = max(0, int(witness_group_size))
        return codeword_bits + witness_logical_bits * witness_group_size

    def payload_layout(
        self,
        codeword_bits: int,
        witness_logical_bits: int = 0,
        witness_group_size: int = 0,
    ) -> Dict[str, Any]:
        """
        Describe the carrier allocation for a multibit experiment.
        """
        total_needed = self.required_carriers_for_layout(
            codeword_bits=codeword_bits,
            witness_logical_bits=witness_logical_bits,
            witness_group_size=witness_group_size,
        )
        if total_needed > self.n_entities:
            raise ValueError(
                f"Payload layout needs {total_needed} carriers, "
                f"but tracker only has {self.n_entities}"
            )

        witness_offset = int(codeword_bits)
        witness_total = int(witness_logical_bits) * int(max(witness_group_size, 0))
        return {
            "codeword_offset": 0,
            "codeword_bits": int(codeword_bits),
            "witness_offset": witness_offset,
            "witness_logical_bits": int(witness_logical_bits),
            "witness_group_size": int(witness_group_size),
            "witness_total_carriers": witness_total,
            "total_carriers_needed": total_needed,
            "unused_carriers": int(self.n_entities - total_needed),
        }

    def build_payload_carrier(
        self,
        codeword_bits: List[int],
        alpha: Optional[List[float]] = None,
        normalize: bool = True,
        preserve_per_bit_delta: bool = True,
        offset: int = 0,
    ) -> Tuple[np.ndarray, float, Dict[str, Any]]:
        """
        Build a composite multibit carrier from a binary codeword.

        codeword_bits are mapped as:
            0 -> -1, 1 -> +1

        composite = sum_k alpha_k * sign_k * v_k
        v_payload = composite / ||composite||

        Returns:
            carrier_flat, delta_scale, metadata
        where delta_scale is the multiplicative factor to apply to base delta.
        """
        K = len(codeword_bits)
        if K <= 0:
            raise ValueError("codeword_bits must be non-empty")

        if alpha is None:
            alpha = [1.0] * K
        if len(alpha) != K:
            raise ValueError("alpha length must match codeword_bits length")

        begin = int(offset)
        end = begin + K
        if end > self.n_entities:
            raise ValueError(
                f"Need {K} carriers from offset {begin}, but tracker only has {self.n_entities}"
            )

        combined = np.zeros(self.latent_dim, dtype=np.float64)
        signs = []
        for k, bit in enumerate(codeword_bits):
            sign = 1.0 if int(bit) == 1 else -1.0
            signs.append(sign)
            combined += float(alpha[k]) * sign * self._carriers[begin + k]

        norm = float(np.linalg.norm(combined))
        if norm < 1e-12:
            raise ValueError("Composite payload carrier became degenerate")

        carrier_flat = combined / norm if normalize else combined
        if preserve_per_bit_delta:
            alpha_energy = float(np.sqrt(sum(float(a) ** 2 for a in alpha)))
            delta_scale = norm / max(alpha_energy, 1e-12)
        else:
            delta_scale = norm

        meta = {
            "n_bits": K,
            "offset": begin,
            "alpha": [float(a) for a in alpha],
            "signs": signs,
            "norm": norm,
            "delta_scale": float(delta_scale),
            "normalized": bool(normalize),
            "preserve_per_bit_delta": bool(preserve_per_bit_delta),
        }
        return carrier_flat.astype(np.float32), float(delta_scale), meta

    def build_cumulative_carrier(
        self,
        depth: int,
    ) -> Tuple[np.ndarray, float]:
        """
        Build the cumulative carrier for training at lineage depth.

        At depth d, the MNT target includes carriers 0..d-1:
            target = ε − δ_eff · v_cumul

        where:
            v_cumul = (v_0 + v_1 + ... + v_{d-1}) / ‖...‖     (unit norm)
            δ_eff   = δ · ‖v_0 + ... + v_{d-1}‖                (scaled)

        This ensures each individual carrier has effective strength δ
        in the noise target.

        Returns (carrier_flat, effective_delta).
        """
        if depth < 1 or depth > self.n_entities:
            raise ValueError(
                f"depth {depth} out of range [1, {self.n_entities}]"
            )

        combined = np.zeros(self.latent_dim, dtype=np.float64)
        for i in range(depth):
            combined += self._carriers[i]

        norm = np.linalg.norm(combined)
        carrier_flat = combined / (norm + 1e-12)
        effective_delta = self.delta * norm

        return carrier_flat.astype(np.float32), float(effective_delta)

    def detect_single_carrier(
        self,
        entity_id: int,
        scores_suspicious: np.ndarray,
        scores_clean: np.ndarray,
        alpha: float = 0.01,
    ) -> LineageDetection:
        """
        Detect a single carrier in the generated images using Welch t-test.
        Scores should be pre-computed projections onto the carrier.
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

        all_scores = np.concatenate([s_B, s_C])
        labels = np.concatenate([np.ones(n_B), np.zeros(n_C)])
        thresholds = np.sort(np.unique(all_scores))
        if len(thresholds) < 2:
            auc = 0.5
        else:
            fpr_arr, tpr_arr = [], []
            for th in thresholds:
                pred_pos = all_scores >= th
                tp = float(np.sum(pred_pos & (labels == 1)))
                fp = float(np.sum(pred_pos & (labels == 0)))
                fpr_arr.append(fp / max(n_C, 1))
                tpr_arr.append(tp / max(n_B, 1))
            fpr_arr = np.array(fpr_arr)
            tpr_arr = np.array(tpr_arr)
            order = np.argsort(fpr_arr)
            if hasattr(np, "trapezoid"):
                auc = float(np.trapezoid(tpr_arr[order], fpr_arr[order]))
            else:
                auc = float(np.trapz(tpr_arr[order], fpr_arr[order]))

        return LineageDetection(
            entity_id=entity_id,
            carrier_index=entity_id,
            auc=auc,
            p_value=p_value,
            t_statistic=float(t_stat),
            is_detected=(p_value < alpha),
            mean_suspicious=mean_B,
            mean_clean=mean_C,
        )

    def detect_all(
        self,
        vae: Any,
        suspicious_images: list,
        clean_images: list,
        mu_clean: Optional[np.ndarray] = None,
        device: str = "cuda",
        alpha: float = 0.01,
    ) -> List[LineageDetection]:
        """
        Detect all carriers in a set of images.
        Returns a LineageDetection for each entity.
        """
        from .radioactivity_detector import compute_watermark_scores

        detections = []
        for entity_id in range(self.n_entities):
            carrier = self._carriers[entity_id]
            scores_sus = compute_watermark_scores(
                vae, suspicious_images, carrier, mu_clean, device
            )
            scores_cln = compute_watermark_scores(
                vae, clean_images, carrier, mu_clean, device
            )
            det = self.detect_single_carrier(
                entity_id, scores_sus, scores_cln, alpha
            )
            detections.append(det)

        return detections

    def reconstruct_lineage(
        self,
        detections: List[LineageDetection],
    ) -> LineageResult:
        """
        Reconstruct the model's lineage from detection results.
        The lineage depth = max entity_id where carrier is detected + 1.
        """
        detected_ids = sorted([d.entity_id for d in detections if d.is_detected])
        depth = len(detected_ids)

        entity_names = [f"E{i}" for i in range(self.n_entities)]
        if depth == 0:
            chain = "No watermark detected (clean model)"
        else:
            chain = " → ".join(entity_names[i] for i in detected_ids)

        return LineageResult(
            detections=detections,
            detected_entities=detected_ids,
            lineage_depth=depth,
            lineage_chain=chain,
        )

    def generate_lineage_table(
        self,
        all_results: Dict[str, List[LineageDetection]],
    ) -> str:
        """
        Generate a formatted lineage detection matrix.

        all_results: {model_name: [LineageDetection, ...]}
        """
        lines = []
        lines.append("=" * 70)
        lines.append("  Model Lineage Detection Matrix")
        lines.append("=" * 70)

        entity_labels = [f"v_{i}" for i in range(self.n_entities)]
        header = f"  {'Model':<20}"
        for lbl in entity_labels:
            header += f" | {lbl:>8}"
        header += " | Lineage"
        lines.append(header)

        sep = f"  {'-'*20}"
        for _ in entity_labels:
            sep += f"-+-{'-'*8}"
        sep += "-+-" + "-" * 15
        lines.append(sep)

        for model_name, detections in all_results.items():
            lineage = self.reconstruct_lineage(detections)
            row = f"  {model_name:<20}"
            for det in detections:
                if det.is_detected:
                    row += f" | {'✓ '+f'{det.auc:.2f}':>8}"
                else:
                    row += f" | {'—':>8}"
            row += f" | {lineage.lineage_chain}"
            lines.append(row)

        lines.append("=" * 70)
        return "\n".join(lines)

    def orthogonality_report(self) -> Dict[str, Any]:
        """Report on carrier orthogonality (verifies J-L lemma)."""
        cos_vals = []
        for i in range(self.n_entities):
            for j in range(i + 1, self.n_entities):
                cos = abs(float(self._carriers[i] @ self._carriers[j]))
                cos_vals.append(cos)

        max_cos = max(cos_vals) if cos_vals else 0.0
        expected_cos_std = 1.0 / np.sqrt(self.latent_dim)

        return {
            "n_entities": self.n_entities,
            "latent_dim": self.latent_dim,
            "max_cos": max_cos,
            "mean_cos": float(np.mean(cos_vals)) if cos_vals else 0.0,
            "expected_cos_std": expected_cos_std,
            "exact_orthogonal": max_cos < 1e-10,
            "jl_capacity": f"exp({self.latent_dim * 0.01 / 4:.0f}) users at τ=0.1",
        }
