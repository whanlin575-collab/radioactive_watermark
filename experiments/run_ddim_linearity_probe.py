"""DDIM-linearity probe (adjudication for theorem debate Round 5).

Question: is mean_pos = C_DDIM * alpha truly linear in alpha (with C_DDIM
constant)?  This pure-base-model test bypasses any LoRA Jacobian effect.

For alpha in {0.5, 1, 2, 4}:
    inject b_w = alpha * v into ε_pred at every DDIM step of the *base*
    model (no fine-tuning, no LoRA),
    generate n_audit images,
    measure mean_pos = <z_gen - mu_clean, v> averaged over images.

If mean_pos / alpha is constant -> DDIM is linear in eps with constant
C_DDIM_base; the alpha-dependence we observed earlier must come from
the fine-tuned LoRA's modified Jacobian.

If mean_pos / alpha varies -> DDIM itself is non-linear in eps; deeper
hole in the theory.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from radioactive.config import RadioactiveConfig
from radioactive.train.finetune import LoRAFineTuner


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--carrier", required=True)
    ap.add_argument("--lcm", required=True)
    ap.add_argument("--clean-eval-dir", required=True)
    ap.add_argument("--prompts-file", required=True)
    ap.add_argument("--alphas", nargs="+", type=float, default=[0.5, 1.0, 2.0, 4.0, 8.0])
    ap.add_argument("--n-audit", type=int, default=30)
    ap.add_argument("--base-model", default="/root/autodl-tmp/watermark2/model/stable-diffusion-v1-5-main")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    carrier = np.load(args.carrier)["v"].astype(np.float32).reshape(-1)
    carrier = carrier / (np.linalg.norm(carrier) + 1e-12)
    lcm = np.load(args.lcm, allow_pickle=True)
    mu_clean = lcm["mu_clean"].astype(np.float64)

    prompts = json.loads(Path(args.prompts_file).read_text())
    if isinstance(prompts, dict):
        prompts = list(prompts.values())[0] if isinstance(list(prompts.values())[0], list) \
                  else list(prompts.keys())[: args.n_audit]
    prompts = list(prompts)[: max(args.n_audit, 60)]

    from diffusers import DDIMScheduler, StableDiffusionPipeline
    pipe = StableDiffusionPipeline.from_pretrained(args.base_model, torch_dtype=torch.float16,
                                                   safety_checker=None).to(device)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)

    cfg = RadioactiveConfig()
    cfg.lora_batch_size = 8
    cfg.num_inference_steps = 50
    cfg.guidance_scale = 7.5
    base_ft = LoRAFineTuner(cfg)

    from radioactive.core.latent_carrier import encode_images_batch
    clean_eval = sorted(Path(args.clean_eval_dir).glob("*.png"))[: args.n_audit]
    clean_eval_imgs = [Image.open(p).convert("RGB") for p in clean_eval]
    z_neg = encode_images_batch(pipe.vae, clean_eval_imgs, device=device,
                                batch_size=8, verbose=False).astype(np.float64)
    s_neg = (z_neg - mu_clean[None, :]) @ carrier
    sigma_null = float(np.std(s_neg, ddof=1))

    v_torch = torch.from_numpy(carrier.reshape(1, 4, 64, 64).copy()).float()

    results = []
    for alpha in args.alphas:
        print(f"\n=== alpha = {alpha} ===", flush=True)
        b_w = (alpha * v_torch).clone()
        pipe._wm_bias = b_w
        try:
            imgs = base_ft.generate(pipe, prompts, n_images=args.n_audit)
        finally:
            del pipe._wm_bias
        z_gen = encode_images_batch(pipe.vae, imgs, device=device, batch_size=8,
                                    verbose=False).astype(np.float64)
        scores = (z_gen - mu_clean[None, :]) @ carrier
        mean_pos = float(scores.mean())
        std_pos = float(scores.std(ddof=1))
        c_ddim = mean_pos / alpha if alpha != 0 else 0.0
        snr = (mean_pos - float(s_neg.mean())) / (sigma_null + 1e-12)
        results.append({
            "alpha": alpha,
            "mean_pos": mean_pos,
            "std_pos": std_pos,
            "C_DDIM_base": c_ddim,
            "SNR": snr,
        })
        print(json.dumps(results[-1], indent=2))

    print(f"\n=== DDIM linearity check ===")
    cs = [r["C_DDIM_base"] for r in results]
    print(f"  C_DDIM_base values: {cs}")
    print(f"  mean = {np.mean(cs):.4f}, std = {np.std(cs):.4f}")
    print(f"  CV (std/mean) = {np.std(cs)/abs(np.mean(cs)):.3f}")
    print(f"  --> if CV < 0.10, DDIM is linear in alpha; rho-dependence must be from LoRA Jacobian")
    print(f"  --> if CV >= 0.10, DDIM itself is non-linear; deeper theoretical issue")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps({
        "results": results,
        "C_DDIM_mean": float(np.mean(cs)),
        "C_DDIM_std": float(np.std(cs)),
        "C_DDIM_cv": float(np.std(cs) / abs(np.mean(cs))) if np.mean(cs) else 0.0,
        "verdict": "linear" if np.std(cs) / abs(np.mean(cs)) < 0.10 else "nonlinear",
        "sigma_null_neg": sigma_null,
    }, indent=2))


if __name__ == "__main__":
    main()
