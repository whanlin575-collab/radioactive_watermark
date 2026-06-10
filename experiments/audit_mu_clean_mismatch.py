"""
P0-A8 / S9: μ_clean mismatch test.

Audit context (V6 / A8 / H3):
    Detection assumes auditor has access to base model M_0 and computes
    μ_clean = E[VAE.encode(M_0(prompts))] from a sample of clean generations.
    What if the auditor's μ_clean estimate is BIASED (different prompts,
    different seeds, different sample size)?

What this script does:
    Take an existing trained LoRA (Pokemon n_ft=500, ρ=1.0). Use it for
    detection, but with FOUR different μ_clean estimates:

    (i)   μ_clean_canon: 100 clean images from the canonical clean_eval/
    (ii)  μ_clean_seed_shift: 50 NEW clean generations with different seed
    (iii) μ_clean_small: 20 clean images (small sample bias)
    (iv)  μ_clean_zero: μ_clean := 0 (no estimate at all)

For each, compute SNR / AUC / TPR@1% and observe degradation.

Decision (pre-registered):
    - AUC drop < 0.05 across all 4 conditions  -> auditor robust to μ_clean misestimation
    - AUC drop 0.05-0.20  -> moderate sensitivity
    - AUC drop > 0.20      -> auditor REQUIRES accurate μ_clean (closes V6 honestly)

Run-time: ~20-30 min (only the seed-shift case needs new generations).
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
    ap.add_argument("--lcm-canonical", required=True,
                    help="canonical latent_carrier.npz (mu_clean_canon)")
    ap.add_argument("--clean-eval-dir", required=True)
    ap.add_argument("--prompts-file", required=True)
    ap.add_argument("--base-model",
                    default="/root/autodl-tmp/watermark2/model/stable-diffusion-v1-5-main")
    ap.add_argument("--n-audit", type=int, default=50)
    ap.add_argument("--seed-shift", type=int, default=99999,
                    help="seed offset for the seed-shifted clean_eval generation")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    carrier = np.load(args.carrier)["v"].astype(np.float32).reshape(-1)
    carrier = carrier / (np.linalg.norm(carrier) + 1e-12)

    canonical_data = np.load(args.lcm_canonical, allow_pickle=True)
    mu_canon = canonical_data["mu_clean"].astype(np.float64)

    prompts = json.loads(Path(args.prompts_file).read_text())
    if isinstance(prompts, dict):
        prompts = list(prompts.values())[0] if prompts else []
    prompts = list(prompts)

    from diffusers import DDIMScheduler, StableDiffusionPipeline
    pipe = StableDiffusionPipeline.from_pretrained(
        args.base_model, torch_dtype=torch.float16, safety_checker=None,
    ).to(device)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)

    # Load LoRA + b_w
    from peft import PeftModel
    pipe.unet = PeftModel.from_pretrained(pipe.unet, args.lora_dir).to(device)
    bias_path = Path(args.lora_dir) / "wm_bias.pt"
    b_w = torch.load(bias_path, map_location=device).float() if bias_path.is_file() else None

    # ----- Generate suspect images (n_audit) using LoRA + b_w -----
    from radioactive.train.finetune import LoRAFineTuner
    from radioactive.config import RadioactiveConfig
    cfg = RadioactiveConfig()
    cfg.lora_batch_size = 8
    cfg.num_inference_steps = 50
    cfg.guidance_scale = 7.5
    if b_w is not None:
        pipe._wm_bias = b_w
    print("\n[mu_mismatch] Generating suspect images with LoRA+b_w ...", flush=True)
    sus_imgs = LoRAFineTuner(cfg).generate(pipe, prompts[:args.n_audit],
                                           n_images=args.n_audit)

    # ----- Encode latents for suspect & canonical clean -----
    from radioactive.core.latent_carrier import encode_images_batch
    z_sus = encode_images_batch(pipe.vae, sus_imgs, device=device,
                                batch_size=8, verbose=False).astype(np.float64)

    canon_clean = sorted(Path(args.clean_eval_dir).glob("*.png"))[:100]
    canon_imgs = [Image.open(p).convert("RGB") for p in canon_clean]
    z_canon = encode_images_batch(pipe.vae, canon_imgs, device=device,
                                  batch_size=8, verbose=False).astype(np.float64)

    # ----- Generate seed-shifted clean (different prompts/seed) -----
    print("\n[mu_mismatch] Generating SEED-SHIFTED clean for mu_clean_seed estimate ...",
          flush=True)
    if hasattr(pipe, "_wm_bias"):
        del pipe._wm_bias  # use base for "clean" generations
    pipe.unet = pipe.unet.get_base_model() if hasattr(pipe.unet, "get_base_model") else pipe.unet
    # NOTE: shift seed by args.seed_shift
    shift_prompts = prompts[100:150] if len(prompts) >= 150 else prompts[:50]  # different prompts
    shift_imgs = []
    for s in range(0, 50, 8):
        e = min(s + 8, 50)
        ps = [shift_prompts[i % len(shift_prompts)] for i in range(s, e)]
        gens = [torch.Generator("cpu").manual_seed(args.seed_shift + i) for i in range(s, e)]
        out = pipe(ps, num_inference_steps=50, guidance_scale=7.5, generator=gens)
        shift_imgs.extend(out.images)
    z_shift = encode_images_batch(pipe.vae, shift_imgs, device=device,
                                  batch_size=8, verbose=False).astype(np.float64)

    # ----- Build the four mu_clean estimates -----
    mu_estimates = {
        "(i) canonical (n=100)":  mu_canon,
        "(ii) seed_shift (n=50)": z_shift.mean(axis=0),
        "(iii) small (n=20)":     z_canon[:20].mean(axis=0),
        "(iv) zero (degenerate)": np.zeros_like(mu_canon),
    }

    # ----- Detect under each mu_clean -----
    from radioactive.core.radioactivity_detector import compute_auc_and_tpr, welch_t_test
    results = {}
    for label, mu in mu_estimates.items():
        s_pos = (z_sus - mu[None, :]) @ carrier
        s_neg = (z_canon - mu[None, :]) @ carrier
        roc = compute_auc_and_tpr(s_pos, s_neg)
        p, t, _, _ = welch_t_test(s_pos, s_neg, alpha=0.01)
        sigma_neg = float(s_neg.std(ddof=1))
        snr = (float(s_pos.mean()) - float(s_neg.mean())) / max(sigma_neg, 1e-12)
        results[label] = {
            "auc": roc["auc"],
            "tpr_at_fpr_001": roc["tpr_at_fpr_001"],
            "tpr_at_fpr_005": roc["tpr_at_fpr_005"],
            "p_value": p, "t_statistic": t, "snr": snr,
            "mean_pos": float(s_pos.mean()), "mean_neg": float(s_neg.mean()),
            "std_neg": sigma_neg,
        }
        print(f"  {label}: AUC={roc['auc']:.4f}  TPR@1%={roc['tpr_at_fpr_001']:.2%}  "
              f"SNR={snr:.3f}  p={p:.2e}",
              flush=True)

    # ----- Decision -----
    aucs = [r["auc"] for r in results.values()]
    auc_canon = results["(i) canonical (n=100)"]["auc"]
    max_drop = float(auc_canon - min(aucs))
    if max_drop < 0.05:
        verdict = "ROBUST"
    elif max_drop < 0.20:
        verdict = "MODERATE_SENSITIVITY"
    else:
        verdict = "REQUIRES_ACCURATE_MU_CLEAN"

    print(f"\n=== μ_clean Mismatch Test ===")
    print(f"  canonical AUC: {auc_canon:.4f}")
    print(f"  worst AUC: {min(aucs):.4f}")
    print(f"  max drop:   {max_drop:.4f}")
    print(f"  *** VERDICT: {verdict} ***")
    if verdict == "REQUIRES_ACCURATE_MU_CLEAN":
        print("  >>> H3/A8 confirmed: paper §Limitations must require accurate base model")
    elif verdict == "MODERATE_SENSITIVITY":
        print("  >>> Auditor needs reasonable mu_clean; ~50 clean samples sufficient")
    else:
        print("  >>> Auditor robust to mu_clean misestimation; H3 NOT a critical limitation")

    out = {
        "n_audit": args.n_audit,
        "results": results,
        "max_auc_drop": max_drop,
        "verdict": verdict,
        "thresholds": {
            "robust_if_drop_lt": 0.05,
            "moderate_if_drop_lt": 0.20,
        },
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2))
    print(f"\n[mu_mismatch] saved to {args.output}")


if __name__ == "__main__":
    main()
