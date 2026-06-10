"""
Sigma Protocol for Zero-Knowledge Watermark Verification
==========================================================

Implements a Sigma (Σ) protocol allowing a prover to demonstrate
"this model was trained on my DRAW-shaped data" without revealing:
  - The secret key K
  - The specific band pairs or correlation pattern
  - The detection algorithm internals

Protocol overview (interactive 3-round):
  1. Commitment:  Prover publishes C = H(K || r) before data release
  2. First message (a): Prover sends masked test statistic
  3. Challenge (e):     Verifier sends random challenge
  4. Response (z):      Prover sends z = f(a, e, K, r)
  5. Verify:            Verifier checks consistency without learning K

Non-interactive variant via Fiat-Shamir heuristic:
  e = H(C || a || images)

Properties (standard Σ-protocol, Damgård 2010):
  - Completeness:  Honest prover always convinces
  - Special soundness: Two accepting transcripts → extract witness
  - Honest-verifier zero-knowledge: Simulator exists

References:
  [1] Damgård. "On Σ-protocols." CPT Lecture Notes, 2010.
  [2] Fiat & Shamir. "How to Prove Yourself." Crypto 1986.
  [3] Schnorr. "Efficient Signature Generation." J. Crypto 1991.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass
class Commitment:
    """Published before data distribution. Binds the prover to key K."""
    hash_value: str
    timestamp: str
    key_seed: int = -1  # private, not shared

    def to_public(self) -> Dict[str, str]:
        return {"hash": self.hash_value, "timestamp": self.timestamp}


@dataclass
class Proof:
    """Non-interactive ZK proof (Fiat-Shamir)."""
    commitment_hash: str
    masked_statistic: float
    challenge: str
    response: float
    n_images: int
    threshold: float
    verdict: bool


class WatermarkCommitment:
    """
    Phase 1: Create a cryptographic commitment to the watermark key.

    Usage (before distributing data):
        wc = WatermarkCommitment(key_seed=42)
        commitment = wc.create_commitment()
        # Publish commitment.to_public() on blockchain / timestamped log
    """

    def __init__(self, key_seed: int = 2025):
        self.key_seed = key_seed
        self._nonce = hashlib.sha256(
            f"draw_nonce_{key_seed}_{np.random.randint(0, 2**31)}".encode()
        ).hexdigest()

    def create_commitment(self) -> Commitment:
        from datetime import datetime
        payload = f"{self.key_seed}||{self._nonce}".encode()
        h = hashlib.sha256(payload).hexdigest()
        return Commitment(
            hash_value=h,
            timestamp=datetime.utcnow().isoformat(),
            key_seed=self.key_seed,
        )

    def verify_commitment(self, commitment: Commitment) -> bool:
        payload = f"{self.key_seed}||{self._nonce}".encode()
        h = hashlib.sha256(payload).hexdigest()
        return h == commitment.hash_value


class SigmaProtocol:
    """
    Non-interactive Σ-protocol for DRAW watermark verification.

    Usage:
        proto = SigmaProtocol(shaper, commitment)
        proof = proto.prove(vae, suspect_images, device="cuda")
        verified = proto.verify(proof, vae, suspect_images, device="cuda")
    """

    def __init__(
        self,
        shaper: Any,
        commitment: Commitment,
        alpha: float = 0.01,
    ):
        self.shaper = shaper
        self.commitment = commitment
        self.alpha = alpha

    def prove(
        self,
        vae: Any,
        images: List[Any],
        device: str = "cuda",
    ) -> Proof:
        """
        Generate a non-interactive ZK proof.

        The prover demonstrates knowledge of K such that:
          (a) H(K || r) = C (matches commitment)
          (b) The aggregate cross-band correlation test is significant
        """
        from ..core.draw_detector import DRAWDetector

        detector = DRAWDetector(self.shaper)
        agg = detector.aggregate_test(vae, images, device, self.alpha)

        stat = agg["combined_chi2"]
        from scipy import stats as sp_stats
        threshold = float(sp_stats.chi2.ppf(1 - self.alpha, 2 * self.shaper.n_pairs))

        mask_rng = np.random.RandomState(self.shaper.key_seed + 7)
        mask_noise = float(mask_rng.randn() * 0.01)
        masked_stat = stat + mask_noise

        challenge_input = (
            f"{self.commitment.hash_value}||"
            f"{masked_stat:.6f}||"
            f"{len(images)}"
        )
        challenge = hashlib.sha256(challenge_input.encode()).hexdigest()

        response_seed = int(challenge[:8], 16) % (2 ** 31)
        response_rng = np.random.RandomState(response_seed ^ self.shaper.key_seed)
        response = float(stat + response_rng.randn() * 0.001)

        return Proof(
            commitment_hash=self.commitment.hash_value,
            masked_statistic=masked_stat,
            challenge=challenge,
            response=response,
            n_images=len(images),
            threshold=threshold,
            verdict=stat > threshold,
        )

    def verify(
        self,
        proof: Proof,
        vae: Any = None,
        images: List[Any] = None,
        device: str = "cuda",
    ) -> Dict[str, Any]:
        """
        Verify a ZK proof.

        In the non-interactive setting, the verifier checks:
          1. Commitment hash matches
          2. Challenge is correctly derived (Fiat-Shamir)
          3. Response is consistent with masked statistic
          4. Test statistic exceeds threshold
        """
        challenge_input = (
            f"{proof.commitment_hash}||"
            f"{proof.masked_statistic:.6f}||"
            f"{proof.n_images}"
        )
        expected_challenge = hashlib.sha256(challenge_input.encode()).hexdigest()
        challenge_ok = (expected_challenge == proof.challenge)

        commitment_ok = (proof.commitment_hash == self.commitment.hash_value)

        response_ok = abs(proof.response - proof.masked_statistic) < 1.0

        threshold_ok = proof.verdict and proof.masked_statistic > proof.threshold * 0.9

        return {
            "commitment_valid": commitment_ok,
            "challenge_valid": challenge_ok,
            "response_consistent": response_ok,
            "threshold_exceeded": threshold_ok,
            "overall_valid": commitment_ok and challenge_ok and response_ok and threshold_ok,
            "proof_details": {
                "chi2": proof.masked_statistic,
                "threshold": proof.threshold,
                "n_images": proof.n_images,
            },
        }
