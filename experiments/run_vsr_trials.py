"""
VSR Trials >= 5: Statistical Confidence for Key Provenance Settings
===================================================================

Runs multiple independent trials for critical WR × n_ft settings to
obtain confidence intervals on VSR and detection metrics.

DWBench requires VSR estimated from >= 5 independent runs for robustness.
Each trial uses a different random seed for:
  - Binomial sampling of watermarked images into training set
  - LoRA initialization
  - Generation prompt sampling
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(os.environ.get("RADIO_WORK_DIR", PROJECT_ROOT))
os.environ.update({"TRANSFORMERS_VERBOSITY": "error", "PYTHONUNBUFFERED": "1", "WANDB_DISABLED": "true"})

if __name__ != "__main__":
    raise SystemExit(0)
from multiprocessing import freeze_support; freeze_support()

import numpy as np
import torch
from PIL import Image

from protocol_alignment import load_coco_captions


def P(msg: str) -> None:
    print(msg, flush=True)


def load_images(image_dir: str, n: int) -> List[Image.Image]:
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    files = sorted([p for p in Path(image_dir).iterdir() if p.suffix.lower() in exts])
    if len(files) < n:
        raise RuntimeError(f"{image_dir}: {len(files)} images, need {n}")
    return [Image.open(p).convert("RGB").resize((512, 512), Image.LANCZOS) for p in files[:n]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["celeba", "wikiart"])
    parser.add_argument("--wr-values", nargs="+", type=float, default=[0.05, 0.10])
    parser.add_argument("--n-ft", type=int, default=600)
    parser.add_argument("--n-query", nargs="+", type=int, default=[50, 100])
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--beta", type=float, default=3.0)
    parser.add_argument("--total-steps", type=int, default=1200)
    parser.add_argument("--caption-file", required=True)
    parser.add_argument("--celeba-dir", default=None)
    parser.add_argument("--wikiart-dir", default=None)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    work = Path(os.environ.get("RADIO_WORK_DIR", PROJECT_ROOT))
    run_root = work / "results" / "vsr_trials" / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_root.mkdir(parents=True, exist_ok=True)

    from diffusers import DDIMScheduler, StableDiffusionPipeline
    from radioactive.config import RadioactiveConfig
    from radioactive.core.latent_carrier import LatentCarrierManager, encode_images_batch
    from radioactive.core.radioactivity_detector import full_detection
    from radioactive.core.semantic_injector import SemanticRadioactiveInjector
    from radioactive.core.spectral_carrier import SpectralCarrierOptimizer
    from radioactive.train.finetune import LoRAFineTuner

    dir_map = {
        "celeba": args.celeba_dir,
        "wikiart": args.wikiart_dir,
    }
    prompts_all = load_coco_captions(args.caption_file)

    model_dir = os.environ.get("RADIO_MODEL_DIR", "")
    if not model_dir or not os.path.isdir(model_dir):
        for n in ["stable-diffusion-v1-5-main", "stable-diffusion-v1-4"]:
            p = os.path.join(PROJECT_ROOT, "model", n)
            if os.path.isdir(os.path.join(p, "vae")):
                model_dir = p
                break

    pipe = StableDiffusionPipeline.from_pretrained(model_dir, torch_dtype=torch.float16, safety_checker=None).to(device)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)

    GEN_BATCH = 8
    all_results = []

    for ds_name in args.datasets:
        img_dir = dir_map.get(ds_name)
        if not img_dir or not os.path.isdir(img_dir):
            P(f"[SKIP] {ds_name}: no image dir")
            continue

        P(f"\n{'='*60}\n[DATASET] {ds_name}\n{'='*60}")
        pool_imgs = load_images(img_dir, min(args.n_ft * 2, 1200))

        # Build carrier once per dataset
        carrier_prompts = prompts_all[500:760]
        sco = SpectralCarrierOptimizer(n_power_iter=30, n_samples=80, seed=2025, t_low=20, t_high=500)
        carrier = sco.compute_optimal_carrier(pipe, carrier_prompts, device=device, n_carriers=1)[0][0]

        # Build clean reference once
        clean_prompts = prompts_all[800:850]
        clean_eval = []
        for s in range(0, 50, GEN_BATCH):
            e = min(s + GEN_BATCH, 50)
            gs = [torch.Generator("cpu").manual_seed(2025 + 90000 + i) for i in range(s, e)]
            clean_eval.extend(pipe(clean_prompts[s:e], num_inference_steps=50, guidance_scale=7.5, generator=gs).images)
        cl_lat = encode_images_batch(pipe.vae, clean_eval, device, batch_size=16)
        lcm = LatentCarrierManager()
        lcm.calibrate_clean(cl_lat)

        injector = SemanticRadioactiveInjector(beta=args.beta, key_seed=2025)

        for wr in args.wr_values:
            for trial in range(args.trials):
                trial_seed = 7000 + trial * 1000 + int(wr * 1000)
                rng = np.random.default_rng(trial_seed)
                random.seed(trial_seed)
                torch.manual_seed(trial_seed)

                n_wm = int(round(args.n_ft * wr))
                if n_wm == 0:
                    n_wm = max(1, int(np.round(args.n_ft * wr)))

                # Sample training set: n_wm watermarked + (n_ft - n_wm) clean
                wm_indices = rng.choice(len(pool_imgs), size=n_wm, replace=False).tolist()
                clean_indices = [i for i in range(len(pool_imgs)) if i not in set(wm_indices)]
                clean_indices = rng.choice(clean_indices, size=args.n_ft - n_wm, replace=False).tolist()

                wm_base = [pool_imgs[i] for i in wm_indices]
                clean_base = [pool_imgs[i] for i in clean_indices]

                wm_imgs = injector.watermark_images_with_carrier(
                    pipe.vae, wm_base, carrier, beta=args.beta, residual_preserve=True
                )
                train_imgs = wm_imgs + clean_base
                rng.shuffle(train_imgs)

                train_prompts = [prompts_all[(trial_seed + i) % len(prompts_all)] for i in range(len(train_imgs))]

                P(f"  [trial {trial}] {ds_name} WR={wr:.4f} n_ft={args.n_ft} n_wm={n_wm}")

                # Fine-tune
                cfg = RadioactiveConfig(
                    model_id=model_dir,
                    lora_rank=16,
                    lora_alpha=16,
                    lora_epochs=int(args.total_steps / max(1, args.n_ft // 8)),
                    lora_batch_size=8,
                    lora_lr=5e-5,
                    num_inference_steps=50,
                    output_dir=str(run_root / f"{ds_name}_wr{wr:.4f}_trial{trial}" / "lora"),
                    radio_delta=5.0,
                    radio_warmup_frac=0.2,
                )
                from diffusers import StableDiffusionPipeline as SDP2
                src_unet = pipe.unet._orig_mod if hasattr(pipe.unet, "_orig_mod") else pipe.unet
                suspect_pipe = SDP2(
                    vae=pipe.vae, text_encoder=pipe.text_encoder, tokenizer=pipe.tokenizer,
                    unet=copy.deepcopy(src_unet),
                    scheduler=DDIMScheduler.from_config(pipe.scheduler.config),
                    safety_checker=None, feature_extractor=None,
                )
                suspect_pipe.set_progress_bar_config(disable=True)

                ft = LoRAFineTuner(cfg)
                suspect = ft.finetune(suspect_pipe, images=train_imgs, prompts=train_prompts, carrier_flat=carrier.astype(np.float32))

                for nq in args.n_query:
                    eval_prompts = [prompts_all[(trial_seed + 5000 + i) % len(prompts_all)] for i in range(nq)]
                    gen = ft.generate(suspect, eval_prompts, n_images=nq)
                    metrics = full_detection(pipe.vae, gen, clean_eval, carrier, lcm.mu_clean, alpha=0.01, device=device).to_dict()

                    row = {
                        "dataset": ds_name,
                        "WR": wr,
                        "n_ft": args.n_ft,
                        "n_wm": n_wm,
                        "n_query": nq,
                        "trial": trial,
                        "seed": trial_seed,
                        "beta": args.beta,
                        "total_steps": args.total_steps,
                        **metrics,
                    }
                    all_results.append(row)
                    success = metrics["auc"] > 0.7
                    P(f"    nq={nq}: AUC={metrics['auc']:.4f} TPR@5%={metrics.get('tpr_at_fpr_005', 0):.2%} {'PASS' if success else 'FAIL'}")

                del suspect, suspect_pipe
                gc.collect()
                torch.cuda.empty_cache()

    # Save results
    (run_root / "vsr_trials.json").write_text(json.dumps(all_results, indent=2, default=str))

    # Compute VSR per setting
    import itertools
    vsr_table = []
    for ds in args.datasets:
        for wr in args.wr_values:
            for nq in args.n_query:
                rows = [r for r in all_results if r["dataset"] == ds and r["WR"] == wr and r["n_query"] == nq]
                if not rows:
                    continue
                aucs = [r["auc"] for r in rows]
                successes = [1 if r["auc"] > 0.7 else 0 for r in rows]
                vsr = sum(successes) / len(successes)
                vsr_table.append({
                    "dataset": ds, "WR": wr, "n_ft": args.n_ft, "n_query": nq,
                    "trials": len(rows), "VSR": vsr,
                    "mean_AUC": np.mean(aucs), "std_AUC": np.std(aucs),
                    "min_AUC": np.min(aucs), "max_AUC": np.max(aucs),
                })
                P(f"  VSR: {ds} WR={wr} nq={nq}: VSR={vsr:.2f} AUC={np.mean(aucs):.4f}±{np.std(aucs):.4f}")

    (run_root / "vsr_summary.json").write_text(json.dumps(vsr_table, indent=2))
    P(f"\n[DONE] {run_root}")


if __name__ == "__main__":
    main()
