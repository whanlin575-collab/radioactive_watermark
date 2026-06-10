"""
P0-S5: Sampler swap test — does WBI detection generalize beyond DDIM?

Audit context (V6 / S5):
    Theorem 1 derivation assumes DDIM linear-in-eps step. PLMS, DPM++, EulerA
    use different ODE/SDE solvers. Does b_w still propagate to z_gen mean?

What this script does:
    Take a trained LoRA + b_w (Pokemon n_ft=500, ρ=1.0).  Generate 50 images
    using each of {DDIM, PLMS / PNDM, DPM++, EulerA}.  Compute SNR, AUC, TPR.

Decision (pre-registered):
    - All samplers maintain AUC > 0.95 -> sampler-agnostic
    - DDIM AUC - other AUC < 0.05 across all -> robust
    - any sampler drops AUC below 0.7 -> sampler-specific dependency

Run-time: ~5-10 min single GPU.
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora-dir", required=True)
    ap.add_argument("--carrier", required=True)
    ap.add_argument("--lcm", required=True)
    ap.add_argument("--clean-eval-dir", required=True)
    ap.add_argument("--prompts-file", required=True)
    ap.add_argument("--n-audit", type=int, default=50)
    ap.add_argument("--base-model",
                    default="/root/autodl-tmp/watermark2/model/stable-diffusion-v1-5-main")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    carrier = np.load(args.carrier)["v"].astype(np.float32).reshape(-1)
    carrier = carrier / (np.linalg.norm(carrier) + 1e-12)
    mu_clean = np.load(args.lcm, allow_pickle=True)["mu_clean"].astype(np.float64)

    prompts = json.loads(Path(args.prompts_file).read_text())
    if isinstance(prompts, dict):
        prompts = list(prompts.values())[0]
    prompts = list(prompts)[: args.n_audit]

    from diffusers import (DDIMScheduler, PNDMScheduler, EulerAncestralDiscreteScheduler,
                           DPMSolverMultistepScheduler, StableDiffusionPipeline)
    pipe = StableDiffusionPipeline.from_pretrained(
        args.base_model, torch_dtype=torch.float16, safety_checker=None,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)

    # Load LoRA + b_w
    from peft import PeftModel
    pipe.unet = PeftModel.from_pretrained(pipe.unet, args.lora_dir).to(device)
    bias_path = Path(args.lora_dir) / "wm_bias.pt"
    b_w = torch.load(bias_path, map_location=device).float() if bias_path.is_file() else None
    if b_w is not None:
        pipe._wm_bias = b_w

    # Clean-eval images for negative scores
    clean_paths = sorted(Path(args.clean_eval_dir).glob("*.png"))[: args.n_audit]
    clean_imgs = [Image.open(p).convert("RGB") for p in clean_paths]

    from radioactive.train.finetune import LoRAFineTuner
    from radioactive.config import RadioactiveConfig
    from radioactive.core.latent_carrier import encode_images_batch
    from radioactive.core.radioactivity_detector import compute_auc_and_tpr, welch_t_test

    cfg = RadioactiveConfig()
    cfg.lora_batch_size = 8
    cfg.num_inference_steps = 50
    cfg.guidance_scale = 7.5

    samplers = {
        "DDIM (baseline)": DDIMScheduler.from_config(pipe.scheduler.config),
        "PNDM (=PLMS)":    PNDMScheduler.from_config(pipe.scheduler.config),
        "DPM++ 2M":         DPMSolverMultistepScheduler.from_config(pipe.scheduler.config),
        "Euler-Ancestral": EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config),
    }

    # Encode clean once
    z_neg = encode_images_batch(pipe.vae, clean_imgs, device=device,
                                batch_size=8, verbose=False).astype(np.float64)
    s_neg = (z_neg - mu_clean[None, :]) @ carrier
    sigma_null = float(s_neg.std(ddof=1))

    results = {}
    for name, scheduler in samplers.items():
        print(f"\n=== Sampler: {name} ===", flush=True)
        pipe.scheduler = scheduler
        if b_w is not None:
            pipe._wm_bias = b_w
        try:
            sus_imgs = LoRAFineTuner(cfg).generate(pipe, prompts, n_images=args.n_audit)
        except Exception as e:
            print(f"  ERROR: {e}", flush=True)
            results[name] = {"error": str(e)}
            continue
        z_pos = encode_images_batch(pipe.vae, sus_imgs, device=device,
                                    batch_size=8, verbose=False).astype(np.float64)
        s_pos = (z_pos - mu_clean[None, :]) @ carrier
        roc = compute_auc_and_tpr(s_pos, s_neg)
        p, t, _, _ = welch_t_test(s_pos, s_neg, alpha=0.01)
        snr = (float(s_pos.mean()) - float(s_neg.mean())) / max(sigma_null, 1e-12)
        results[name] = {
            "auc": roc["auc"],
            "tpr_at_fpr_001": roc["tpr_at_fpr_001"],
            "tpr_at_fpr_005": roc["tpr_at_fpr_005"],
            "p_value": p, "t_statistic": t, "snr": snr,
            "mean_pos": float(s_pos.mean()), "mean_neg": float(s_neg.mean()),
        }
        print(f"  AUC={roc['auc']:.4f}  TPR@1%={roc['tpr_at_fpr_001']:.2%}  "
              f"SNR={snr:.3f}  mean_pos={s_pos.mean():.3f}", flush=True)

    valid = {k: r for k, r in results.items() if "error" not in r}
    if not valid:
        print("[ERROR] No samplers succeeded", file=sys.stderr)
        sys.exit(1)

    aucs = np.array([r["auc"] for r in valid.values()])
    auc_baseline = valid.get("DDIM (baseline)", {}).get("auc", aucs.max())
    auc_min = float(aucs.min())
    drop = float(auc_baseline - auc_min)

    print(f"\n=== Sampler Swap Summary ===")
    print(f"  DDIM baseline AUC: {auc_baseline:.4f}")
    print(f"  worst sampler AUC: {auc_min:.4f}")
    print(f"  max drop:          {drop:.4f}")

    if auc_min > 0.95:
        verdict = "SAMPLER_AGNOSTIC"
    elif drop < 0.05:
        verdict = "ROBUST"
    elif auc_min < 0.7:
        verdict = "SAMPLER_SPECIFIC"
    else:
        verdict = "MODERATE_DEPENDENCY"
    print(f"  *** VERDICT: {verdict} ***")

    out = {
        "n_audit": args.n_audit, "results": results,
        "auc_baseline_DDIM": float(auc_baseline),
        "auc_worst": auc_min, "max_auc_drop": drop,
        "verdict": verdict,
        "thresholds": {
            "agnostic_if_min_gt": 0.95,
            "robust_if_drop_lt": 0.05,
            "specific_if_min_lt": 0.7,
        },
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2))
    print(f"\n[sampler-swap] saved to {args.output}")


if __name__ == "__main__":
    main()
