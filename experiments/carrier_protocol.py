"""Carrier construction for the final provenance protocol."""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def normalize(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64).reshape(-1)
    return (arr / (np.linalg.norm(arr) + 1e-12)).astype(np.float32)


def make_texture_mask(images: List[Any], floor: float = 0.15, gamma: float = 1.5) -> np.ndarray:
    """Build a latent-space mask that favors textured/high-frequency regions."""
    masks = []
    for img in images:
        gray = np.asarray(img.convert("L").resize((512, 512))).astype(np.float32) / 255.0
        t = torch.from_numpy(gray)[None, None]
        kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)[None, None]
        ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)[None, None]
        edge = torch.sqrt(F.conv2d(t, kx, padding=1) ** 2 + F.conv2d(t, ky, padding=1) ** 2)
        mean = F.avg_pool2d(t, kernel_size=9, stride=1, padding=4)
        var = (F.avg_pool2d(t * t, kernel_size=9, stride=1, padding=4) - mean * mean).clamp_min(0).sqrt()
        score = F.avg_pool2d(edge + 2.0 * var, kernel_size=8, stride=8).squeeze().numpy()
        score = (score - score.min()) / (score.max() - score.min() + 1e-8)
        masks.append(score)
    mask = np.mean(np.stack(masks, axis=0), axis=0)
    mask = floor + (1.0 - floor) * (mask ** gamma)
    return np.repeat(mask[None, :, :], 4, axis=0)[None, :, :, :].astype(np.float32)


def build_protocol_carrier(
    pipe: Any,
    prompts: List[str],
    source_images: List[Any],
    device: str,
    carrier_type: str = "residual_multi_masked_sum",
    n_carriers: int = 4,
    seed: int = 2025,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Return the effective unit carrier for the final protocol."""
    from radioactive.core.spectral_carrier import SpectralCarrierOptimizer

    n_carriers = max(1, int(n_carriers))
    optimizer = SpectralCarrierOptimizer(n_power_iter=30, n_samples=80, seed=seed, t_low=20, t_high=500)
    carriers, stats = optimizer.compute_optimal_carrier(pipe, prompts, device=device, n_carriers=n_carriers)
    use_multi = "multi" in carrier_type and len(carriers) > 1
    base = np.sum([normalize(c) for c in carriers[:n_carriers]], axis=0) if use_multi else normalize(carriers[0])
    base = normalize(base)
    use_mask = "masked" in carrier_type
    mask_stats: Dict[str, Any] = {}
    if use_mask:
        mask = make_texture_mask(source_images[: min(80, len(source_images))])
        shaped = base.reshape(1, 4, 64, 64) * mask
        base = normalize(shaped)
        mask_stats = {
            "mask_floor": float(mask.min()),
            "mask_mean": float(mask.mean()),
            "mask_max": float(mask.max()),
        }
    stats = dict(stats or {})
    stats.update({
        "carrier_type": carrier_type,
        "effective_n_carriers": int(n_carriers if use_multi else 1),
        "masked": bool(use_mask),
        **mask_stats,
    })
    return base.astype(np.float32), stats
