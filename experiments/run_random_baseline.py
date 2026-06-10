"""Random Gaussian carrier baseline.

Replaces the spectral / residual_multi_masked_sum carrier with a pure
Gaussian random unit vector and runs:
  (a) main DWBench audit on one dataset (n_ft=200, WR=1.0, T=1500)
  (b) one low-WR sample (n_ft=500, WR=0.05) to assess frontier loss
This establishes the "carrier engineering matters" lower bound: if random
carriers also reach high TPR, the spectral pipeline contributes nothing.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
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
os.environ.update({"TRANSFORMERS_VERBOSITY": "error", "PYTHONUNBUFFERED": "1",
                   "WANDB_DISABLED": "true"})

if __name__ != "__main__":
    raise SystemExit(0)
from multiprocessing import freeze_support; freeze_support()

import numpy as np
import torch
from PIL import Image

from protocol_alignment import load_coco_captions

GEN_BATCH = 8
INFER_STEPS = 50
GUIDANCE = 7.5
LORA_RANK = 16
LORA_LR = 5e-5
LORA_BATCH = 8


def find_model() -> str:
    env_val = os.environ.get("RADIO_MODEL_DIR")
    if env_val and os.path.isdir(env_val) and os.path.isdir(os.path.join(env_val, "vae")):
        return os.path.abspath(env_val)
    for n in ["stable-diffusion-v1-5-main", "stable-diffusion-v1-4", "stable-diffusion-2-1-base"]:
        p = os.path.join(PROJECT_ROOT, "model", n)
        if os.path.isdir(os.path.join(p, "vae")):
            return p
    return "runwayml/stable-diffusion-v1-5"


def load_images(image_dir: str, n: int) -> List[Image.Image]:
    files = sorted([p for p in Path(image_dir).iterdir()
                    if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}])
    if len(files) == 0:
        raise RuntimeError(f"{image_dir} empty")
    return [Image.open(files[i % len(files)]).convert("RGB").resize((512, 512), Image.LANCZOS)
            for i in range(n)]


def random_carrier(seed: int, dim: int = 4 * 64 * 64) -> np.ndarray:
    rng = np.random.RandomState(seed)
    v = rng.randn(dim).astype(np.float64)
    v /= np.linalg.norm(v) + 1e-12
    return v


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--caption-file", required=True)
    parser.add_argument("--n-ft", type=int, default=200)
    parser.add_argument("--wr", type=float, default=1.0)
    parser.add_argument("--total-steps", type=int, default=1500)
    parser.add_argument("--n-eval", type=int, default=100)
    parser.add_argument("--n-clean-eval", type=int, default=100)
    parser.add_argument("--beta", type=float, default=5.0)
    parser.add_argument("--radio-delta", type=float, default=6.0)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--carrier-seed", type=int, default=2025)
    parser.add_argument("--mnt-weighting", default="sqrt_inverse_wr")
    parser.add_argument("--clean-leak-lambda", type=float, default=0.05)
    parser.add_argument("--low-wr", action="store_true",
                        help="Also run an additional low-WR cell (n_ft=500, WR=0.05).")
    args = parser.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    work = Path(os.environ.get("RADIO_WORK_DIR", PROJECT_ROOT))
    run = work / "results" / "random_baseline" / args.dataset_name / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run.mkdir(parents=True, exist_ok=True)
    ckpt_path = run / "checkpoint.json"
    ckpt: Dict[str, Any] = {"phases": {}, "results": {}, "params": vars(args)}

    def save(phase: str, payload: Dict[str, Any]) -> None:
        ckpt["phases"][phase] = datetime.now().isoformat()
        ckpt["results"][phase] = payload
        ckpt_path.write_text(json.dumps(ckpt, indent=2, default=str))

    from diffusers import DDIMScheduler, StableDiffusionPipeline
    from radioactive.config import RadioactiveConfig
    from radioactive.core.latent_carrier import LatentCarrierManager, encode_images_batch
    from radioactive.core.radioactivity_detector import full_detection, compute_watermark_scores
    from radioactive.core.semantic_injector import SemanticRadioactiveInjector
    from radioactive.train.finetune import LoRAFineTuner
    from experiments.finetune_masked import MaskedLoRAFineTuner
    from experiments.detector_ensemble import ensemble_metrics

    model_dir = find_model()
    pipe = StableDiffusionPipeline.from_pretrained(model_dir, torch_dtype=torch.float16,
                                                    safety_checker=None).to(device)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)

    prompts_all = load_coco_captions(args.caption_file)
    rng_p = random.Random(args.seed)
    rng_p.shuffle(prompts_all)
    pool = [prompts_all[i % len(prompts_all)] for i in range(2000)]
    train_prompts = pool[:args.n_ft]
    clean_prompts = pool[1000:1000 + args.n_clean_eval]
    eval_prompts = pool[1500:1500 + args.n_eval]

    base_imgs = load_images(args.image_dir, max(args.n_ft, 500))
    clean_eval = []
    for s in range(0, args.n_clean_eval, GEN_BATCH):
        e = min(s + GEN_BATCH, args.n_clean_eval)
        gs = [torch.Generator("cpu").manual_seed(args.seed + 70000 + i) for i in range(s, e)]
        clean_eval.extend(pipe(clean_prompts[s:e], num_inference_steps=INFER_STEPS,
                                guidance_scale=GUIDANCE, generator=gs).images)

    carrier = random_carrier(args.carrier_seed).astype(np.float32)
    np.savez_compressed(run / "spectral_carrier.npz", v=carrier, carrier_type="random_gaussian")
    cl_lat = encode_images_batch(pipe.vae, clean_eval, device, batch_size=16)
    lcm = LatentCarrierManager()
    lcm.calibrate_clean(cl_lat)
    injector = SemanticRadioactiveInjector(beta=args.beta, key_seed=args.carrier_seed)

    def clone_pipe():
        src = pipe.unet._orig_mod if hasattr(pipe.unet, "_orig_mod") else pipe.unet
        p = StableDiffusionPipeline(
            vae=pipe.vae, text_encoder=pipe.text_encoder, tokenizer=pipe.tokenizer,
            unet=copy.deepcopy(src),
            scheduler=DDIMScheduler.from_config(pipe.scheduler.config),
            safety_checker=None, feature_extractor=None,
        )
        p.set_progress_bar_config(disable=True)
        return p

    def evaluate(label: str, n_ft: int, wr: float):
        n_wm = max(0, int(round(n_ft * wr)))
        seed_t = args.seed + 7 * n_ft + int(wr * 10000)
        rng = np.random.RandomState(seed_t)
        idx = rng.permutation(n_ft)[:n_wm]
        mask = np.zeros(n_ft, dtype=np.float32)
        mask[idx] = 1.0
        wm_imgs = list(base_imgs[:n_ft])
        wm_idx = np.where(mask > 0.5)[0].tolist()
        if wm_idx:
            wm_subset = [base_imgs[i] for i in wm_idx]
            wm_marked = injector.watermark_images_with_carrier(
                pipe.vae, wm_subset, carrier, beta=args.beta, residual_preserve=True,
            )
            for j, im in zip(wm_idx, wm_marked):
                wm_imgs[j] = im

        bs = max(1, min(8, n_ft))
        steps_per_epoch = max(1, n_ft // bs)
        epochs = max(1, int(math.ceil(args.total_steps / steps_per_epoch)))
        cfg = RadioactiveConfig(
            model_id=model_dir, lora_rank=LORA_RANK, lora_alpha=LORA_RANK,
            lora_epochs=epochs, lora_batch_size=bs, lora_lr=LORA_LR,
            num_inference_steps=INFER_STEPS, output_dir=str(run / f"lora_{label}"),
            radio_delta=args.radio_delta, radio_warmup_frac=0.2,
        )
        ft = MaskedLoRAFineTuner(cfg)
        sample_weights = np.ones_like(mask, dtype=np.float32)
        if args.mnt_weighting == "sqrt_inverse_wr" and wr > 0:
            wm_w = min(20.0, 1.0 / max(math.sqrt(wr), 1e-6))
            sample_weights[mask > 0.5] = wm_w
        suspect = ft.finetune(
            clone_pipe(), images=wm_imgs,
            prompts=train_prompts[:n_ft],
            carrier_flat=carrier, sample_mask=mask,
            sample_weights=sample_weights,
            clean_leak_lambda=float(args.clean_leak_lambda),
        )
        gen = ft.generate(suspect, eval_prompts, n_images=args.n_eval)
        del suspect
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        metrics = full_detection(pipe.vae, gen, clean_eval, carrier, lcm.mu_clean,
                                  alpha=0.01, device=device).to_dict()
        pos = compute_watermark_scores(pipe.vae, gen, carrier, lcm.mu_clean, device=device)
        neg = compute_watermark_scores(pipe.vae, clean_eval, carrier, lcm.mu_clean, device=device)
        np.save(run / f"scores_{label}_pos.npy", np.asarray(pos, dtype=np.float32))
        np.save(run / f"scores_{label}_neg.npy", np.asarray(neg, dtype=np.float32))
        metrics["detectors"] = ensemble_metrics(pos, neg)
        metrics["pos_scores_file"] = f"scores_{label}_pos.npy"
        metrics["neg_scores_file"] = f"scores_{label}_neg.npy"
        metrics["n_ft"] = n_ft
        metrics["wr_target"] = wr
        metrics["n_wm"] = n_wm
        save(label, metrics)
        print(f"[random] {label}: AUC={metrics['auc']:.4f} TPR1={metrics['tpr_at_fpr_001']:.3f} "
              f"TPR5={metrics['tpr_at_fpr_005']:.3f}", flush=True)

    evaluate("main_audit_n200_wr1.0", args.n_ft, args.wr)
    if args.low_wr:
        evaluate("low_wr_n500_wr0.05", 500, 0.05)
    print("[DONE] random baseline")


if __name__ == "__main__":
    main()
