"""
P0-A5 / V4: LoRA residual v-projection check.

Audit context:
    Lemma 1.1 step L2 assumes "LoRA fully absorbs input-dependent residual
    so pred_i ≈ ε_i". This is a logical leap.

What this script does:
    Take a trained LoRA (Pokemon n_ft=500, ρ=1.0). For each watermark training
    sample x_w, compute:
       pred = unet_lora(noisy(z(x_w)), t)   - the trained UNet's noise prediction
       eps = the actual noise added during training reproduction
       residual = pred - eps
       v_projection = <residual, v> / sqrt(D)   per sample
    Aggregate over many (sample, t) pairs.

Decision (pre-registered):
    - mean(|<residual, v>|) / mean(|residual|) << 1  -> v-projection is small
        => Lemma 1.1 assumption (LoRA leaks negligible v-direction component)
    - if mean(|v_proj|/|res|) > 0.3 -> assumption fails, must rephrase
    - between 0.05-0.30 -> moderate
    - < 0.05 -> assumption holds

Run-time: ~10-15 min, single GPU.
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
    ap.add_argument("--lora-dir", required=True)
    ap.add_argument("--carrier", required=True)
    ap.add_argument("--clean-eval-dir", required=True,
                    help="Pokemon training images (used to recreate watermarked inputs)")
    ap.add_argument("--n-samples", type=int, default=64)
    ap.add_argument("--beta-inj", type=float, default=5.0)
    ap.add_argument("--base-model",
                    default="/root/autodl-tmp/watermark2/model/stable-diffusion-v1-5-main")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    carrier = np.load(args.carrier)["v"].astype(np.float32).reshape(-1)
    carrier = carrier / (np.linalg.norm(carrier) + 1e-12)
    v_torch = torch.from_numpy(carrier.reshape(1, 4, 64, 64).copy()).float().to(device)
    D = int(v_torch.numel())
    sqrtD = float(D) ** 0.5

    from diffusers import DDIMScheduler, StableDiffusionPipeline
    pipe = StableDiffusionPipeline.from_pretrained(
        args.base_model, torch_dtype=torch.float16, safety_checker=None,
    ).to(device)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)

    # Load LoRA
    from peft import PeftModel
    pipe.unet = PeftModel.from_pretrained(pipe.unet, args.lora_dir).to(device)
    bias_path = Path(args.lora_dir) / "wm_bias.pt"
    b_w = torch.load(bias_path, map_location=device).float() if bias_path.is_file() else None
    if b_w is not None:
        b_w_dev = b_w.to(device=device, dtype=v_torch.dtype)

    # ----- Load source images and watermark them -----
    img_paths = sorted(Path(args.clean_eval_dir).glob("*.png"))[: args.n_samples]
    images = [Image.open(p).convert("RGB").resize((512, 512), Image.LANCZOS) for p in img_paths]
    tensors = []
    for im in images:
        arr = np.asarray(im, dtype=np.float32) / 255.0
        tensors.append(torch.from_numpy(arr).permute(2, 0, 1))
    x = torch.stack(tensors).to(device=device, dtype=pipe.vae.dtype) * 2.0 - 1.0

    sf = pipe.vae.config.scaling_factor
    with torch.no_grad():
        z_clean = pipe.vae.encode(x).latent_dist.mean
        z_w_raw = z_clean + (args.beta_inj / sf) * v_torch.to(pipe.vae.dtype)
        z_w_scaled = z_w_raw * sf  # in scaled latent space

    # ----- Use a fixed text prompt (matching training) -----
    # For simplicity, use a generic prompt
    tok = pipe.tokenizer
    te = pipe.text_encoder
    prompts = ["a high quality photograph"] * args.n_samples
    enc_results = []
    for i in range(args.n_samples):
        toks = tok([prompts[i]], padding="max_length",
                   max_length=tok.model_max_length, truncation=True, return_tensors="pt")
        with torch.no_grad():
            enc_h = te(toks.input_ids.to(device))[0]
        enc_results.append(enc_h)
    encoder_hidden = torch.cat(enc_results, dim=0).to(pipe.unet.dtype)

    # ----- For each sample, sample a timestep, add noise, run UNet, compute residual -----
    rng = torch.Generator(device="cpu").manual_seed(2026)
    pipe.unet.eval()
    pipe.unet.requires_grad_(False)

    n_train_steps = pipe.scheduler.config.num_train_timesteps  # 1000
    timesteps = torch.randint(0, n_train_steps, (args.n_samples,),
                              generator=rng).to(device).long()
    eps = torch.randn(args.n_samples, 4, 64, 64, generator=rng,
                      dtype=torch.float32).to(device)

    z_w_dev = z_w_scaled.to(device=device, dtype=pipe.unet.dtype)
    noisy = pipe.scheduler.add_noise(z_w_dev, eps.to(z_w_dev.dtype), timesteps)

    with torch.no_grad():
        pred = pipe.unet(noisy, timesteps, encoder_hidden_states=encoder_hidden).sample.float()

    eps_f = eps.float()
    residual = pred - eps_f  # what LoRA "added" beyond clean noise prediction
    if b_w is not None:
        # NOTE: in WBI training the loss penalizes (pred + b_w - target)^2,
        # so the LoRA-only residual is (pred - eps + delta * v * m). For a wm sample (m=1),
        # we'd expect: pred - eps ≈ -delta * v - b_w.  Here we just measure raw residual.
        pass

    # Compute v-projection per sample
    v_flat = v_torch.flatten().float()
    res_flat = residual.flatten(1)  # [N, D]
    v_proj = (res_flat @ v_flat) / sqrtD  # scalar per sample
    res_norm = res_flat.norm(dim=1) / sqrtD  # per-sample magnitude
    v_proj_abs = v_proj.abs()
    ratio = (v_proj_abs / (res_norm + 1e-9)).cpu().numpy()
    v_proj_np = v_proj.cpu().numpy()

    # Aggregate
    print(f"\n=== LoRA residual v-projection ({args.n_samples} samples) ===")
    print(f"  <residual, v>/sqrt(D)         mean={v_proj_np.mean():.5f}  abs_mean={np.abs(v_proj_np).mean():.5f}  std={v_proj_np.std():.5f}")
    print(f"  ‖residual‖/sqrt(D)            mean={res_norm.mean().item():.5f}  std={res_norm.std().item():.5f}")
    print(f"  ratio |<r,v>|/‖r‖             mean={ratio.mean():.5f}  median={np.median(ratio):.5f}  p95={np.quantile(ratio, 0.95):.5f}")

    avg_ratio = float(ratio.mean())
    if avg_ratio < 0.05:
        verdict = "L2_ASSUMPTION_HOLDS"
    elif avg_ratio < 0.30:
        verdict = "MODERATE_LEAKAGE"
    else:
        verdict = "L2_ASSUMPTION_FAILS"
    msg = {
        "L2_ASSUMPTION_HOLDS": "LoRA residual is essentially orthogonal to v; Lemma 1.1 L2 step holds.",
        "MODERATE_LEAKAGE": "LoRA leaks some v-direction signal; Lemma 1.1 L2 partially valid.",
        "L2_ASSUMPTION_FAILS": "LoRA significantly leaks v; Lemma 1.1 L2 step compromised.",
    }[verdict]

    print(f"\n  *** VERDICT: {verdict} ***")
    print(f"  {msg}")

    out = {
        "n_samples": args.n_samples,
        "beta_inj": args.beta_inj,
        "lora_dir": args.lora_dir,
        "v_projection_mean": float(v_proj_np.mean()),
        "v_projection_abs_mean": float(np.abs(v_proj_np).mean()),
        "v_projection_std": float(v_proj_np.std()),
        "residual_norm_mean": float(res_norm.mean().item()),
        "residual_norm_std": float(res_norm.std().item()),
        "ratio_v_to_res_mean": float(ratio.mean()),
        "ratio_v_to_res_median": float(np.median(ratio)),
        "ratio_v_to_res_p95": float(np.quantile(ratio, 0.95)),
        "verdict": verdict,
        "thresholds": {
            "holds_if_ratio_lt": 0.05,
            "moderate_if_ratio_lt": 0.30,
        },
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2))
    print(f"\n[lora-residual-v] saved to {args.output}")


if __name__ == "__main__":
    main()
