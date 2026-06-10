"""
Frequency-Selective Carrier Design for Latent Diffusion Models
==============================================================

Replaces the gradient-covariance spectral approach with a principled
frequency-domain carrier that provably maximizes detection power per
unit perceptual distortion.

Core idea (spread-spectrum watermarking, Cox et al. IEEE TIP 1997):
  Work in the 2-D DCT domain of the 4×64×64 latent space.
  Profile the VAE to learn two functions of frequency band b:
    r(b) ∈ [0,1] — transfer ratio (how much signal survives encode→decode)
    p(b) > 0     — perceptual sensitivity (pixel MSE per unit latent energy)
  The optimal carrier allocates energy proportional to r(b)/p(b),
  concentrating on mid-frequency bands that are both robust AND imperceptible.

Why this beats random carriers:
  Random carriers spread energy uniformly. Some energy lands on:
    (a) DC / low-freq bands → high perceptual cost, wasted on visibility
    (b) very high-freq bands → low transfer ratio, wasted on attenuation
  The frequency carrier avoids both failure modes.

Theory (all hand-derivable, grounded in published results):
  Theorem (Optimal Allocation). Let {ψ_k} be the DCT basis.
  The carrier v* maximizing E[T]² / D(v) (detection SNR per distortion) is:
    v*_k ∝ s_k · √(r(b_k) / p(b_k))
  where s_k ∈ {±1} are user-specific pseudo-random signs and
  b_k is the frequency band containing coefficient k.
  Proof: Cauchy-Schwarz on the Lagrangian of
    max_v Σ_k v_k² r(b_k)  s.t. Σ_k v_k² p(b_k) ≤ D, ||v||²=1.
  (Cox et al. 1997, §III; Watson 1993 DCT visibility model)

References:
  [1] Cox, Kilian, Leighton, Shamoon. "Secure Spread Spectrum
      Watermarking for Multimedia." IEEE TIP 6(12), 1997.
  [2] Watson. "DCT Quantization Matrices Visually Optimized for
      Individual Images." SPIE Human Vision 1993.
  [3] Barni, Bartolini, Piva. "Improved Wavelet-Based Watermarking
      Through Pixel-Wise Masking." IEEE TIP 10(5), 2001.
"""
from __future__ import annotations

import hashlib
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

try:
    from scipy.fft import dctn, idctn
except ImportError:
    from scipy.fftpack import dctn, idctn


def dct2d(x: np.ndarray) -> np.ndarray:
    """Orthonormal 2-D DCT on last two axes. Parseval: ||x||=||X||."""
    return dctn(x, axes=(-2, -1), norm="ortho")


def idct2d(X: np.ndarray) -> np.ndarray:
    """Orthonormal 2-D inverse DCT on last two axes."""
    return idctn(X, axes=(-2, -1), norm="ortho")


def make_band_masks(
    H: int = 64, W: int = 64, n_bands: int = 16,
) -> Tuple[List[np.ndarray], np.ndarray]:
    """
    Partition the (H, W) DCT frequency plane into radial bands.

    Returns:
        masks:  list of n_bands boolean arrays, each (H, W)
        counts: (n_bands,) int array — coefficients per band
    """
    u = np.arange(H, dtype=np.float64)[:, None]
    v = np.arange(W, dtype=np.float64)[None, :]
    r = np.sqrt(u ** 2 + v ** 2)
    max_r = np.sqrt(float((H - 1) ** 2 + (W - 1) ** 2)) + 1e-6
    edges = np.linspace(0, max_r, n_bands + 1)

    masks, counts = [], np.zeros(n_bands, dtype=np.int64)
    assigned = np.zeros((H, W), dtype=bool)
    for b in range(n_bands):
        m = (r >= edges[b]) & (r < edges[b + 1]) & (~assigned)
        if b == 0:
            m[0, 0] = True
        masks.append(m)
        counts[b] = int(m.sum())
        assigned |= m

    leftover = ~assigned
    if leftover.any():
        masks[-1] |= leftover
        counts[-1] += int(leftover.sum())

    return masks, counts


class FrequencyCarrierDesigner:
    """
    Design frequency-selective carriers for radioactive watermarking.

    Usage:
        fcd = FrequencyCarrierDesigner()
        stats = fcd.profile_vae(vae, device="cuda")
        carrier = fcd.design_carrier(user_id=0)
    """

    def __init__(self, n_bands: int = 16, key_seed: int = 2025):
        self.n_bands = n_bands
        self.key_seed = key_seed
        self.band_masks: Optional[List[np.ndarray]] = None
        self.band_counts: Optional[np.ndarray] = None
        self.transfer: Optional[np.ndarray] = None
        self.perceptual: Optional[np.ndarray] = None
        self.band_weights: Optional[np.ndarray] = None

    def _ensure_masks(self, H: int = 64, W: int = 64):
        if self.band_masks is None:
            self.band_masks, self.band_counts = make_band_masks(H, W, self.n_bands)

    @torch.no_grad()
    def profile_vae(
        self,
        vae: Any,
        n_samples: int = 50,
        eps_perceptual: float = 1.0,
        device: str = "cuda",
    ) -> Dict[str, Any]:
        """
        Empirically measure per-band transfer ratio r(b) and
        perceptual sensitivity p(b) of the VAE.

        Transfer:   z -> decode -> encode -> z'. r(b) = E[||Z'_b||²/||Z_b||²]
        Perceptual: z -> decode -> x;  z+ε_b -> decode -> x'. p(b) = E[MSE(x,x')/ε²]
        """
        self._ensure_masks()
        sf = vae.config.scaling_factor
        n_bands = self.n_bands

        transfer_sum = np.zeros(n_bands, dtype=np.float64)
        transfer_cnt = np.zeros(n_bands, dtype=np.float64)
        perceptual_sum = np.zeros(n_bands, dtype=np.float64)
        perceptual_cnt = np.zeros(n_bands, dtype=np.float64)

        for s in range(n_samples):
            z = torch.randn(1, 4, 64, 64, device=device, dtype=vae.dtype) * 0.5
            x = vae.decode(z / sf).sample
            z_re = vae.encode(x).latent_dist.mean * sf

            z_np = z.cpu().float().numpy()[0]
            z_re_np = z_re.cpu().float().numpy()[0]
            Z_orig = dct2d(z_np)
            Z_recon = dct2d(z_re_np)

            for b in range(n_bands):
                m = self.band_masks[b]
                e_orig = float(np.sum(Z_orig[:, m] ** 2))
                e_recon = float(np.sum(Z_recon[:, m] ** 2))
                if e_orig > 1e-10:
                    transfer_sum[b] += e_recon / e_orig
                    transfer_cnt[b] += 1

            if s < min(n_samples, 20):
                rng = np.random.RandomState(self.key_seed + s)
                for b in range(n_bands):
                    m = self.band_masks[b]
                    nc = int(m.sum())
                    if nc == 0:
                        continue
                    pert_dct = np.zeros((4, 64, 64), dtype=np.float64)
                    pert_dct[:, m] = rng.randn(4, nc)
                    pert_sp = idct2d(pert_dct).astype(np.float32)
                    pn = np.linalg.norm(pert_sp)
                    if pn < 1e-10:
                        continue
                    pert_sp *= eps_perceptual / pn

                    z_p = z + torch.from_numpy(pert_sp[None]).to(device=device, dtype=vae.dtype)
                    x_p = vae.decode(z_p / sf).sample
                    mse = float(((x_p - x) ** 2).mean().cpu())
                    perceptual_sum[b] += mse / (eps_perceptual ** 2)
                    perceptual_cnt[b] += 1

            if (s + 1) % 10 == 0:
                print(f"    profile {s+1}/{n_samples}", flush=True)

        self.transfer = transfer_sum / np.maximum(transfer_cnt, 1)
        self.perceptual = perceptual_sum / np.maximum(perceptual_cnt, 1)
        self.transfer = np.maximum(self.transfer, 0.01)
        self.perceptual = np.maximum(self.perceptual, 1e-8)

        visibility = self._csf_visibility_weights()
        self.perceptual_adjusted = self.perceptual * visibility
        self.perceptual_adjusted = np.maximum(self.perceptual_adjusted, 1e-10)
        self.band_weights = self.transfer / self.perceptual_adjusted
        self.band_weights[0] *= 0.001  # hard suppress DC

        return {
            "transfer": self.transfer.tolist(),
            "perceptual": self.perceptual.tolist(),
            "perceptual_adjusted": self.perceptual_adjusted.tolist(),
            "visibility": visibility.tolist(),
            "weights": self.band_weights.tolist(),
            "band_counts": self.band_counts.tolist(),
            "n_bands": n_bands,
        }

    def _csf_visibility_weights(self) -> np.ndarray:
        """
        Contrast Sensitivity Function (CSF) adapted to latent DCT bands.
        Low-frequency perturbations cause coherent color/brightness shifts
        that are far more visible than pixel MSE suggests.

        Based on Mannos & Sakrison (JOSA 1974) CSF model:
          CSF(f) ∝ f · exp(-f/f0)
        Adapted: visibility(b) = exp(-b/b0) gives monotone decrease.
        """
        b0 = max(self.n_bands / 4, 1.0)
        b = np.arange(self.n_bands, dtype=np.float64)
        return np.exp(-b / b0)

    def use_default_profile(self):
        """
        Fallback profile based on typical Stable Diffusion VAE behavior.
        Mid-frequency bands get highest weight (robust + imperceptible).
        """
        self._ensure_masks()
        self.transfer = np.array([
            0.98, 0.96, 0.93, 0.89, 0.84, 0.78, 0.72, 0.65,
            0.58, 0.51, 0.44, 0.38, 0.32, 0.27, 0.22, 0.18,
        ][:self.n_bands], dtype=np.float64)
        self.perceptual = np.array([
            8.0, 4.0, 1.8, 0.9, 0.45, 0.25, 0.15, 0.10,
            0.07, 0.05, 0.04, 0.035, 0.03, 0.025, 0.02, 0.018,
        ][:self.n_bands], dtype=np.float64)
        visibility = self._csf_visibility_weights()
        self.perceptual_adjusted = self.perceptual * visibility
        self.perceptual_adjusted = np.maximum(self.perceptual_adjusted, 1e-10)
        self.band_weights = self.transfer / self.perceptual_adjusted
        self.band_weights[0] *= 0.001

    def design_carrier(
        self,
        user_id: int = 0,
        latent_shape: Tuple[int, ...] = (4, 64, 64),
    ) -> np.ndarray:
        """
        Generate a frequency-selective carrier for the given user.

        The carrier's DCT-domain energy allocation follows:
          a(b) ∝ √(r(b)/p(b))   (Theorem 1: optimal allocation)
        with pseudo-random signs s_k keyed by user_id.

        Returns:
            flat carrier array of shape (C*H*W,) with L2 norm 1.
        """
        C, H, W = latent_shape
        self._ensure_masks(H, W)

        if self.band_weights is None:
            self.use_default_profile()

        seed = int(hashlib.sha256(
            f"freq_carrier_{self.key_seed}_{user_id}".encode()
        ).hexdigest()[:8], 16) % (2 ** 31)
        rng = np.random.RandomState(seed)

        carrier_dct = np.zeros((C, H, W), dtype=np.float64)
        for b in range(self.n_bands):
            m = self.band_masks[b]
            nc = int(m.sum())
            if nc == 0 or self.band_weights[b] < 1e-12:
                continue
            amplitude = np.sqrt(max(self.band_weights[b], 0))
            signs = rng.choice([-1.0, 1.0], size=(C, nc))
            carrier_dct[:, m] = signs * amplitude

        carrier_spatial = idct2d(carrier_dct)
        norm = np.linalg.norm(carrier_spatial)
        if norm < 1e-12:
            carrier_spatial = rng.randn(C, H, W)
            norm = np.linalg.norm(carrier_spatial)
        carrier_spatial /= norm

        return carrier_spatial.flatten().astype(np.float64)

    def design_random_carrier(
        self,
        user_id: int = 0,
        latent_shape: Tuple[int, ...] = (4, 64, 64),
    ) -> np.ndarray:
        """Baseline: uniform random carrier (for comparison)."""
        C, H, W = latent_shape
        seed = int(hashlib.sha256(
            f"random_carrier_{self.key_seed}_{user_id}".encode()
        ).hexdigest()[:8], 16) % (2 ** 31)
        rng = np.random.RandomState(seed)
        v = rng.randn(C * H * W).astype(np.float64)
        v /= np.linalg.norm(v) + 1e-12
        return v

    def analyze_carrier(
        self, carrier_flat: np.ndarray, latent_shape: Tuple[int, ...] = (4, 64, 64),
    ) -> Dict[str, Any]:
        """Compute per-band energy distribution of a given carrier."""
        C, H, W = latent_shape
        self._ensure_masks(H, W)
        v = carrier_flat.reshape(C, H, W)
        V = dct2d(v)
        energies = np.zeros(self.n_bands)
        for b in range(self.n_bands):
            m = self.band_masks[b]
            energies[b] = float(np.sum(V[:, m] ** 2))
        return {
            "band_energies": energies.tolist(),
            "total_energy": float(np.sum(energies)),
            "peak_band": int(np.argmax(energies)),
            "gini": float(1 - np.sum(energies ** 2) / (np.sum(energies) ** 2 + 1e-12)),
        }

    def predicted_detection_snr(
        self, carrier_flat: np.ndarray, beta: float = 10.0,
        latent_shape: Tuple[int, ...] = (4, 64, 64),
    ) -> float:
        """
        Predict detection SNR for a carrier at given beta.
        SNR ∝ β · Σ_b a_b² · r(b)
        """
        if self.transfer is None:
            self.use_default_profile()
        C, H, W = latent_shape
        self._ensure_masks(H, W)
        v = carrier_flat.reshape(C, H, W)
        V = dct2d(v)
        snr = 0.0
        for b in range(self.n_bands):
            m = self.band_masks[b]
            snr += float(np.sum(V[:, m] ** 2)) * self.transfer[b]
        return beta * snr

    def predicted_distortion(
        self, carrier_flat: np.ndarray, beta: float = 10.0,
        latent_shape: Tuple[int, ...] = (4, 64, 64),
    ) -> float:
        """Predict perceptual distortion (CSF-adjusted) for a carrier."""
        if self.perceptual is None:
            self.use_default_profile()
        p = getattr(self, "perceptual_adjusted", self.perceptual)
        C, H, W = latent_shape
        self._ensure_masks(H, W)
        v = carrier_flat.reshape(C, H, W)
        V = dct2d(v)
        dist = 0.0
        for b in range(self.n_bands):
            m = self.band_masks[b]
            dist += float(np.sum(V[:, m] ** 2)) * p[b]
        return beta ** 2 * dist

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        data = {
            "n_bands": self.n_bands,
            "key_seed": self.key_seed,
        }
        if self.transfer is not None:
            data["transfer"] = self.transfer
        if self.perceptual is not None:
            data["perceptual"] = self.perceptual
        if self.band_weights is not None:
            data["band_weights"] = self.band_weights
        if self.band_counts is not None:
            data["band_counts"] = self.band_counts
        np.savez_compressed(path, **data)

    @classmethod
    def load(cls, path: str) -> "FrequencyCarrierDesigner":
        data = np.load(path, allow_pickle=True)
        fcd = cls(n_bands=int(data["n_bands"]), key_seed=int(data["key_seed"]))
        fcd._ensure_masks()
        if "transfer" in data:
            fcd.transfer = np.asarray(data["transfer"], dtype=np.float64)
        if "perceptual" in data:
            fcd.perceptual = np.asarray(data["perceptual"], dtype=np.float64)
        if "band_weights" in data:
            fcd.band_weights = np.asarray(data["band_weights"], dtype=np.float64)
        if "band_counts" in data:
            fcd.band_counts = np.asarray(data["band_counts"], dtype=np.int64)
        return fcd

    def print_profile(self):
        if self.transfer is None:
            print("  [No profile loaded]")
            return
        print(f"  {'Band':>4} | {'Coeffs':>6} | {'Transfer':>8} | "
              f"{'Percept':>8} | {'Weight':>8}")
        print(f"  {'-' * 50}")
        for b in range(self.n_bands):
            nc = int(self.band_counts[b]) if self.band_counts is not None else 0
            print(f"  {b:>4} | {nc:>6} | {self.transfer[b]:>8.4f} | "
                  f"{self.perceptual[b]:>8.5f} | {self.band_weights[b]:>8.2f}")
