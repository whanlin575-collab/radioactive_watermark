"""
潜空间载波管理器 (Latent Carrier Manager)
==========================================

管理 VAE 潜空间中的载波方向和基线统计量。

核心功能:
  1. 校准干净基线: μ_clean = E[VAE.encode(x_clean)]
  2. 校准水印感知载波: w_model = normalize(μ_wm - μ_clean)
  3. 编码图像到 latent → 计算水印分数
  4. 保存/加载载波数据

理论基础:
  - VAE encoder 是 Lipschitz 连续的 (Kingma & Welling 2014)
  - 因此 x₀ 中的方向性偏置在 z₀ = E(x₀) 中保留
  - 载波方向 w_model 对齐注入偏置方向

参考文献:
  [1] Sablayrolles et al. "Radioactive data." ICML 2020.
  [2] Kingma & Welling. "Auto-Encoding Variational Bayes." ICLR 2014.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch


def encode_images_batch(
    vae: Any,
    images: List[Any],
    device: str = "cuda",
    batch_size: int = 16,
    verbose: bool = True,
) -> np.ndarray:
    """批量 VAE encode → (N, D) latent matrix."""
    from PIL import Image as PILImage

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

        if verbose and (end % 50 == 0 or end == N):
            print(f"    latent encode {end}/{N}", flush=True)

    return np.concatenate(all_latents, axis=0)


class LatentCarrierManager:
    """
    VAE 潜空间载波管理器。

    用法:
        lcm = LatentCarrierManager()
        lcm.calibrate_clean(clean_latents)
        lcm.calibrate_watermark_aware(wm_latents)
        scores = lcm.compute_scores(test_latents)
    """

    def __init__(self):
        self.mu_clean: Optional[np.ndarray] = None
        self.w_model: Optional[np.ndarray] = None
        self.latent_dim: int = 0
        self.snr_model: float = 0.0

    def calibrate_clean(
        self,
        clean_latents: np.ndarray,
        verbose: bool = True,
    ) -> Dict[str, float]:
        Z = np.asarray(clean_latents, dtype=np.float64)
        self.mu_clean = Z.mean(axis=0)
        self.latent_dim = Z.shape[1]
        if verbose:
            print(f"[LatentCarrier] Clean calibrated: N={Z.shape[0]}, D={self.latent_dim}")
        return {"n_clean": Z.shape[0], "latent_dim": self.latent_dim}

    def calibrate_watermark_aware(
        self,
        wm_latents: np.ndarray,
        verbose: bool = True,
    ) -> Dict[str, float]:
        """
        计算潜空间载波方向:
          w_model = normalize(μ_wm - μ_clean)

        这直接对齐注入偏置方向 β·v_w，因为:
          μ_wm - μ_clean ∝ β · E[v_w 在 latent 中的投影]
        """
        if self.mu_clean is None:
            raise RuntimeError("Must call calibrate_clean() first")

        Z_wm = np.asarray(wm_latents, dtype=np.float64)
        mu_wm = Z_wm.mean(axis=0)
        delta = mu_wm - self.mu_clean

        delta_norm = np.linalg.norm(delta)
        if delta_norm < 1e-10:
            if verbose:
                print("[LatentCarrier] WARNING: ‖Δ_latent‖ ≈ 0")
            self.w_model = np.zeros_like(self.mu_clean)
            return {"delta_norm": 0.0, "snr": 0.0}

        self.w_model = delta / delta_norm

        proj_wm = (Z_wm - self.mu_clean) @ self.w_model
        signal = float(proj_wm.mean())
        noise = float(proj_wm.std())
        self.snr_model = signal / (noise + 1e-12)

        stats = {
            "delta_norm": float(delta_norm),
            "signal": signal,
            "noise": noise,
            "snr": self.snr_model,
        }

        if verbose:
            print(f"[LatentCarrier] Watermark-aware calibration:")
            print(f"  ‖Δ_latent‖:  {delta_norm:.4f}")
            print(f"  Signal:       {signal:.4f}")
            print(f"  Noise (std):  {noise:.4f}")
            print(f"  SNR (latent): {self.snr_model:.4f}")

        return stats

    def compute_scores(
        self,
        latent_vecs: np.ndarray,
    ) -> np.ndarray:
        if self.w_model is None or self.mu_clean is None:
            raise RuntimeError("Not calibrated")
        Z = np.asarray(latent_vecs, dtype=np.float64)
        return (Z - self.mu_clean) @ self.w_model

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        data = {
            "mu_clean": self.mu_clean,
            "w_model": self.w_model,
            "latent_dim": self.latent_dim,
            "snr_model": self.snr_model,
        }
        np.savez_compressed(path, **{k: v for k, v in data.items() if v is not None})

    @classmethod
    def load(cls, path: str) -> "LatentCarrierManager":
        data = np.load(path, allow_pickle=True)
        mgr = cls()
        if "mu_clean" in data:
            mgr.mu_clean = data["mu_clean"]
        if "w_model" in data:
            mgr.w_model = data["w_model"]
        mgr.latent_dim = int(data.get("latent_dim", 0))
        mgr.snr_model = float(data.get("snr_model", 0))
        return mgr
