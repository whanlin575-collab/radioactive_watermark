"""
Distribution-Entangled Radioactive Watermarking (DRAW) — Core Shaper
=====================================================================

Paradigm shift: watermark IS the learned distribution, not an additive signal.

Instead of adding a carrier to individual images (removable), DRAW creates
key-dependent cross-band frequency correlations in the training set.  The
diffusion model must learn these correlations to minimize its training loss
(score matching), so the watermark becomes intrinsic to the model.

Algorithm — Distribution Shaping
---------------------------------
For a secret key K, generate M band pairs {(s_m, t_m)} and directions {d_m}.
For each training image x:
  1. z = VAE.encode(x) · sf        (scaled latent)
  2. Z = DCT2D(z)                   (frequency domain)
  3. For each pair m:
       f_m = ⟨Z[:, mask_{s_m}], c_{src,m}⟩     (source feature)
       Z[:, mask_{t_m}] += ρ · d_m · sign(f_m) · c_{tgt,m}
  4. x' = VAE.decode(IDCT2D(Z) / sf)

This creates conditional correlations:
  corr(sign(f_m), g_m) > 0  across the dataset
where g_m = ⟨Z[:, mask_{t_m}], c_{tgt,m}⟩.

The model learns these correlations as part of p_data.  Removing them
requires changing the learned distribution, which degrades FID.

Why source bands are low-frequency, target bands are high-frequency:
  - Source features f_m are robust (low-freq = high energy, stable)
  - Target injections are imperceptible (high-freq = low perceptual cost)

References:
  [1] Song & Ermon. "Generative Modeling by Estimating Gradients of the
      Data Distribution." NeurIPS 2019. (Score matching learns p_data)
  [2] Cox et al. "Secure Spread Spectrum Watermarking." IEEE TIP 1997.
  [3] Sablayrolles et al. "Radioactive data." ICML 2020.
"""
from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

try:
    from scipy.fft import dctn, idctn
except ImportError:
    from scipy.fftpack import dctn, idctn


def _dct2d(x: np.ndarray) -> np.ndarray:
    return dctn(x, axes=(-2, -1), norm="ortho")


def _idct2d(X: np.ndarray) -> np.ndarray:
    return idctn(X, axes=(-2, -1), norm="ortho")


def _make_band_masks(
    H: int = 64, W: int = 64, n_bands: int = 16,
) -> Tuple[List[np.ndarray], np.ndarray]:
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


class DistributionShaper:
    """
    DRAW core: key-dependent cross-band correlation injection.

    Usage:
        shaper = DistributionShaper(key_seed=42, rho=0.1)
        shaped_imgs, stats = shaper.shape_images(vae, clean_images)
        # ... fine-tune model on shaped_imgs ...
        features = shaper.compute_features(vae, generated_images)
    """

    def __init__(
        self,
        key_seed: int = 2025,
        n_bands: int = 16,
        n_pairs: int = 6,
        rho: float = 0.10,
        latent_hw: Tuple[int, int] = (64, 64),
    ):
        self.key_seed = key_seed
        self.n_bands = n_bands
        self.n_pairs = n_pairs
        self.rho = rho
        self.H, self.W = latent_hw

        self.band_masks, self.band_counts = _make_band_masks(
            self.H, self.W, n_bands
        )

        self.pairs: List[Tuple[int, int]] = []
        self.directions: List[int] = []
        self.source_carriers: List[np.ndarray] = []
        self.target_carriers: List[np.ndarray] = []

        self._generate_pattern()
        self._generate_carriers()

    # ------------------------------------------------------------------
    #  Pattern generation (deterministic from key)
    # ------------------------------------------------------------------

    def _generate_pattern(self):
        rng = np.random.RandomState(self.key_seed)

        lo_bands = list(range(2, 2 + self.n_bands // 2 - 1))
        hi_bands = list(range(self.n_bands // 2 + 1, self.n_bands - 1))

        rng.shuffle(lo_bands)
        rng.shuffle(hi_bands)

        M = min(self.n_pairs, len(lo_bands), len(hi_bands))
        self.pairs = [(lo_bands[i], hi_bands[i]) for i in range(M)]
        self.directions = [int(rng.choice([-1, 1])) for _ in range(M)]
        self.n_pairs = M

    def _generate_carriers(self):
        self.source_carriers = []
        self.target_carriers = []

        for idx, (s_band, t_band) in enumerate(self.pairs):
            seed_s = int(hashlib.sha256(
                f"draw_src_{self.key_seed}_{idx}_{s_band}".encode()
            ).hexdigest()[:8], 16) % (2 ** 31)
            rng_s = np.random.RandomState(seed_s)
            nc_s = int(self.band_counts[s_band])
            c_s = rng_s.randn(4, nc_s).astype(np.float64)
            c_s /= np.linalg.norm(c_s) + 1e-12
            self.source_carriers.append(c_s)

            seed_t = int(hashlib.sha256(
                f"draw_tgt_{self.key_seed}_{idx}_{t_band}".encode()
            ).hexdigest()[:8], 16) % (2 ** 31)
            rng_t = np.random.RandomState(seed_t)
            nc_t = int(self.band_counts[t_band])
            c_t = rng_t.randn(4, nc_t).astype(np.float64)
            c_t /= np.linalg.norm(c_t) + 1e-12
            self.target_carriers.append(c_t)

    # ------------------------------------------------------------------
    #  Distribution shaping (applied to training images)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def shape_images(
        self,
        vae: Any,
        images: List[Any],
        device: str = "cuda",
        batch_size: int = 16,
    ) -> Tuple[List[Any], Dict[str, Any]]:
        """
        Apply DRAW shaping to a list of PIL images.

        Returns:
            (shaped_images, stats_dict)
        """
        from PIL import Image as PILImage

        sf = vae.config.scaling_factor
        shaped_images: List[Any] = []
        psnr_values: List[float] = []
        N = len(images)

        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            batch = images[start:end]

            tensors = []
            for img in batch:
                if isinstance(img, PILImage.Image):
                    arr = np.array(img.convert("RGB")).astype(np.float32) / 255.0
                else:
                    arr = np.asarray(img, dtype=np.float32)
                    if arr.max() > 1.5:
                        arr = arr / 255.0
                tensors.append(torch.from_numpy(arr).permute(2, 0, 1))

            x = torch.stack(tensors).to(device=device, dtype=vae.dtype) * 2.0 - 1.0
            z_scaled = vae.encode(x).latent_dist.mean * sf

            for k in range(z_scaled.shape[0]):
                z_np = z_scaled[k].cpu().float().numpy()
                Z = _dct2d(z_np)

                for m in range(self.n_pairs):
                    s_band, t_band = self.pairs[m]
                    mask_s = self.band_masks[s_band]
                    mask_t = self.band_masks[t_band]

                    src_coeffs = Z[:, mask_s]
                    feature = float(np.sum(src_coeffs * self.source_carriers[m]))
                    sign_f = 1.0 if feature >= 0 else -1.0

                    Z[:, mask_t] += (
                        self.rho * self.directions[m] * sign_f
                        * self.target_carriers[m]
                    )

                z_shaped = _idct2d(Z)
                z_tensor = torch.from_numpy(
                    z_shaped[None].astype(np.float32)
                ).to(device=device, dtype=vae.dtype)

                x_shaped = vae.decode(z_tensor / sf).sample.clamp(-1, 1)

                mse_val = float(((x_shaped - x[k : k + 1]) ** 2).mean().cpu())
                psnr = 10.0 * np.log10(4.0 / max(mse_val, 1e-10))
                psnr_values.append(psnr)

                arr_out = (
                    x_shaped[0].permute(1, 2, 0).cpu().float().numpy() + 1
                ) / 2 * 255
                shaped_images.append(
                    PILImage.fromarray(arr_out.clip(0, 255).astype(np.uint8))
                )

            if end % 50 == 0 or end == N:
                print(f"  [DRAW shape] {end}/{N} images", flush=True)

        mean_psnr = float(np.mean(psnr_values)) if psnr_values else 0.0
        print(
            f"[DRAW] Shaped {len(shaped_images)} images | "
            f"PSNR={mean_psnr:.1f} dB (min={min(psnr_values):.1f}, "
            f"max={max(psnr_values):.1f})"
        )
        return shaped_images, {
            "n_images": len(shaped_images),
            "mean_psnr": mean_psnr,
            "min_psnr": float(min(psnr_values)) if psnr_values else 0.0,
            "max_psnr": float(max(psnr_values)) if psnr_values else 0.0,
            "rho": self.rho,
            "n_pairs": self.n_pairs,
        }

    # ------------------------------------------------------------------
    #  Feature extraction (for detection)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def compute_features(
        self,
        vae: Any,
        images: List[Any],
        device: str = "cuda",
        batch_size: int = 16,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute (source_features, target_features) for each image and pair.

        Returns:
            src_features: (N, M) array  — f_m per image
            tgt_features: (N, M) array  — g_m per image
        """
        from PIL import Image as PILImage

        sf = vae.config.scaling_factor
        N = len(images)
        M = self.n_pairs
        src_feats = np.zeros((N, M), dtype=np.float64)
        tgt_feats = np.zeros((N, M), dtype=np.float64)
        idx = 0

        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            batch = images[start:end]

            tensors = []
            for img in batch:
                if isinstance(img, PILImage.Image):
                    arr = np.array(img.convert("RGB")).astype(np.float32) / 255.0
                else:
                    arr = np.asarray(img, dtype=np.float32)
                    if arr.max() > 1.5:
                        arr = arr / 255.0
                tensors.append(torch.from_numpy(arr).permute(2, 0, 1))

            x = torch.stack(tensors).to(device=device, dtype=vae.dtype) * 2.0 - 1.0
            z_scaled = vae.encode(x).latent_dist.mean * sf

            for k in range(z_scaled.shape[0]):
                z_np = z_scaled[k].cpu().float().numpy()
                Z = _dct2d(z_np)

                for m in range(M):
                    s_band, t_band = self.pairs[m]
                    mask_s = self.band_masks[s_band]
                    mask_t = self.band_masks[t_band]

                    src_feats[idx, m] = float(
                        np.sum(Z[:, mask_s] * self.source_carriers[m])
                    )
                    tgt_feats[idx, m] = float(
                        np.sum(Z[:, mask_t] * self.target_carriers[m])
                    )
                idx += 1

        return src_feats, tgt_feats

    # ------------------------------------------------------------------
    #  Utility
    # ------------------------------------------------------------------

    def get_pattern_info(self) -> Dict[str, Any]:
        return {
            "key_seed": self.key_seed,
            "n_bands": self.n_bands,
            "n_pairs": self.n_pairs,
            "rho": self.rho,
            "pairs": self.pairs,
            "directions": self.directions,
            "band_counts": self.band_counts.tolist(),
        }

    def save(self, path: str):
        import os, json
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        info = self.get_pattern_info()
        info["band_counts"] = [int(c) for c in info["band_counts"]]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(info, f, indent=2)

    @classmethod
    def load(cls, path: str) -> "DistributionShaper":
        import json
        with open(path, "r", encoding="utf-8") as f:
            info = json.load(f)
        return cls(
            key_seed=info["key_seed"],
            n_bands=info["n_bands"],
            n_pairs=info["n_pairs"],
            rho=info["rho"],
        )
