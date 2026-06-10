"""
P0-A1: VAE Lipschitz check.

Audit context (V4 / A1):
    Theorem assumes: ‖VAE.dec(VAE.enc(x + epsilon * v)) - VAE.dec(VAE.enc(x))‖
    is bounded ≈ epsilon * Lipschitz_const, with the v-direction component preserved.

What this script does:
    1. Load 30 clean images and the spectral carrier v (private key).
    2. For each epsilon in {0, 0.5, 1, 2, 4, 8}, compute:
         z = VAE.encode(x).mean
         z_w = z + (epsilon / scaling_factor) * v
         x_w = VAE.decode(z_w)
         x_clean = VAE.decode(z)
         delta_pixel = ||x_w - x_clean||  (per-image)
         delta_latent = ||VAE.encode(x_w) - VAE.encode(x_clean)||
         component along v: <VAE.encode(x_w) - VAE.encode(x_clean), v>
    3. Check:
         (a) delta_pixel / epsilon: should be bounded constant -> Lipschitz holds
         (b) component along v / epsilon: should ≈ 1 (signal preserved through encode-decode-encode)
         (c) (delta_latent - epsilon) / epsilon: relative reconstruction noise

Pre-registered thresholds:
    - Lipschitz CV across epsilons < 30%   -> Lipschitz HOLDS
    - <v-projection>/epsilon ratio in [0.7, 1.3] for all epsilons -> signal preservation HOLDS
    - <perpendicular noise>/epsilon < 0.5 -> noise small relative to signal

Run-time: ~5 min, single GPU.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--carrier", required=True)
    ap.add_argument("--clean-eval-dir", required=True)
    ap.add_argument("--n-images", type=int, default=30)
    ap.add_argument("--epsilons", nargs="+", type=float,
                    default=[0.5, 1.0, 2.0, 4.0, 8.0])
    ap.add_argument("--base-model",
                    default="/root/autodl-tmp/watermark2/model/stable-diffusion-v1-5-main")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    carrier = np.load(args.carrier)["v"].astype(np.float32).reshape(-1)
    carrier = carrier / (np.linalg.norm(carrier) + 1e-12)
    v_torch = torch.from_numpy(carrier.reshape(1, 4, 64, 64).copy())

    from diffusers import StableDiffusionPipeline
    pipe = StableDiffusionPipeline.from_pretrained(
        args.base_model, torch_dtype=torch.float16, safety_checker=None,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    vae = pipe.vae
    sf = vae.config.scaling_factor
    v_dev = v_torch.to(device=device, dtype=vae.dtype)

    paths = sorted(Path(args.clean_eval_dir).glob("*.png"))[: args.n_images]
    images = [Image.open(p).convert("RGB").resize((512, 512), Image.LANCZOS) for p in paths]

    # Encode clean once
    tensors = []
    for img in images:
        arr = np.asarray(img, dtype=np.float32) / 255.0
        tensors.append(torch.from_numpy(arr).permute(2, 0, 1))
    x = torch.stack(tensors).to(device=device, dtype=vae.dtype) * 2.0 - 1.0

    with torch.no_grad():
        z_clean = vae.encode(x).latent_dist.mean
        # NOTE: scale by sf for canonical "scaled latent space"
        z_clean_scaled = z_clean * sf
        x_clean_dec = vae.decode(z_clean).sample.clamp(-1, 1)

    results = []
    for epsilon in args.epsilons:
        with torch.no_grad():
            # Inject in scaled latent space: z_w_scaled = z_clean_scaled + epsilon * v
            # In raw VAE space: z_w_raw = z_clean + (epsilon / sf) * v
            z_w_raw = z_clean + (epsilon / sf) * v_dev
            x_w_dec = vae.decode(z_w_raw).sample.clamp(-1, 1)

            # Pixel-space delta
            pixel_delta = (x_w_dec - x_clean_dec)
            delta_pixel_norm = float(pixel_delta.flatten(1).norm(dim=1).mean())

            # Re-encode after pixel round trip
            z_w_reenc = vae.encode(x_w_dec).latent_dist.mean
            z_clean_reenc = vae.encode(x_clean_dec).latent_dist.mean
            z_w_reenc_scaled = z_w_reenc * sf
            z_clean_reenc_scaled = z_clean_reenc * sf

            # Latent delta after round-trip
            latent_delta = z_w_reenc_scaled - z_clean_reenc_scaled
            v_flat = v_dev.flatten()
            delta_flat = latent_delta.flatten(1)  # [N, D]
            v_component = (delta_flat @ v_flat).mean().item()  # avg over images
            full_norm = delta_flat.norm(dim=1).mean().item()
            perp_norm_sq = (full_norm ** 2) - (v_component ** 2)
            perp_norm = float(max(perp_norm_sq, 0) ** 0.5)

        results.append({
            "epsilon": epsilon,
            "delta_pixel_norm": delta_pixel_norm,
            "lipschitz_pixel": delta_pixel_norm / epsilon,
            "v_component_after_roundtrip": v_component,
            "v_component_per_epsilon": v_component / epsilon,  # should be ~1.0
            "perpendicular_noise": perp_norm,
            "perp_noise_per_epsilon": perp_norm / epsilon,
            "full_latent_delta_norm": full_norm,
        })
        print(f"epsilon={epsilon}: lip_pix={delta_pixel_norm/epsilon:.4f} "
              f"<delta,v>/eps={v_component/epsilon:.4f} perp/eps={perp_norm/epsilon:.4f}",
              flush=True)

    lip_pixel_vals = np.array([r["lipschitz_pixel"] for r in results])
    cv_pixel = float(lip_pixel_vals.std() / max(abs(lip_pixel_vals.mean()), 1e-9))
    v_ratios = np.array([r["v_component_per_epsilon"] for r in results])
    perp_ratios = np.array([r["perp_noise_per_epsilon"] for r in results])

    print(f"\n=== VAE Lipschitz summary ===")
    print(f"  pixel-space lipschitz CV across epsilons: {cv_pixel:.3f}")
    print(f"  v-component/eps min={v_ratios.min():.3f} max={v_ratios.max():.3f}")
    print(f"  perp_noise/eps min={perp_ratios.min():.3f} max={perp_ratios.max():.3f}")

    # Verdicts
    lipschitz_holds = cv_pixel < 0.30
    signal_preserved = (v_ratios.min() >= 0.7) and (v_ratios.max() <= 1.3)
    noise_small = perp_ratios.max() < 0.5

    print(f"\n  Lipschitz HOLDS:        {lipschitz_holds}  (CV<0.30 threshold)")
    print(f"  signal preserved:       {signal_preserved}  (v ratio in [0.7,1.3])")
    print(f"  noise small:            {noise_small}  (perp/eps < 0.5)")

    overall = "HOLDS" if (lipschitz_holds and signal_preserved) else "VIOLATED"
    print(f"\n  *** VERDICT: A1 (VAE Lipschitz + signal preservation): {overall} ***")

    out = {
        "epsilons_tested": args.epsilons,
        "n_images": len(images),
        "results": results,
        "summary": {
            "pixel_lipschitz_cv": float(cv_pixel),
            "v_component_ratio_min": float(v_ratios.min()),
            "v_component_ratio_max": float(v_ratios.max()),
            "perp_noise_ratio_max": float(perp_ratios.max()),
        },
        "verdicts": {
            "lipschitz_holds": bool(lipschitz_holds),
            "signal_preserved": bool(signal_preserved),
            "noise_small": bool(noise_small),
            "overall": str(overall),
        },
        "thresholds": {
            "lipschitz_CV_max": 0.30,
            "v_component_ratio_min": 0.7,
            "v_component_ratio_max": 1.3,
            "perp_per_eps_max": 0.5,
        },
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2))
    print(f"\n[VAE-Lipschitz] saved to {args.output}")


if __name__ == "__main__":
    main()
