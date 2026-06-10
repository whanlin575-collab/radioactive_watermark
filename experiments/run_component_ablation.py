"""Component / hyperparameter ablation on the final protocol.

OFAT (one-factor-at-a-time) sweep on a single dataset (default CelebA),
fixed (n_ft=200, WR=1.0, T=1500). Each variant only differs in one
component; the rest is the locked final protocol.

Variants emitted:
  baseline       -- final protocol exactly
  beta3 / beta7  -- vary beta
  delta4 / delta8 -- vary radio_delta
  mask_off       -- residual_multi_masked_sum -> multi_spectral_sum
  multi1         -- n_carriers=1 (single spectral)
  multi8         -- n_carriers=8
  leak0 / leak0.10 -- clean_leak_lambda variations
  mnt_none / mnt_inverse -- mnt_weighting variations
  warmup0 / warmup0.4 -- WBI warmup fraction
  rank4 / rank32 -- LoRA rank ablation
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
from typing import Any, Dict, List, Tuple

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
    return [Image.open(files[i % len(files)]).convert("RGB").resize((512, 512), Image.LANCZOS)
            for i in range(n)]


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
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--variants", nargs="*", default=None,
                        help="If set, only run these variants (debug).")
    args = parser.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    work = Path(os.environ.get("RADIO_WORK_DIR", PROJECT_ROOT))
    run = work / "results" / "component_ablation" / args.dataset_name / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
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
    from radioactive.core.spectral_carrier import SpectralCarrierOptimizer
    from experiments.finetune_masked import MaskedLoRAFineTuner
    from experiments.detector_ensemble import ensemble_metrics
    from experiments.carrier_protocol import build_protocol_carrier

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
    carrier_prompts = pool[200:460]

    base_imgs = load_images(args.image_dir, args.n_ft)
    clean_eval = []
    for s in range(0, args.n_clean_eval, GEN_BATCH):
        e = min(s + GEN_BATCH, args.n_clean_eval)
        gs = [torch.Generator("cpu").manual_seed(args.seed + 70000 + i) for i in range(s, e)]
        clean_eval.extend(pipe(clean_prompts[s:e], num_inference_steps=INFER_STEPS,
                                guidance_scale=GUIDANCE, generator=gs).images)
    cl_lat = encode_images_batch(pipe.vae, clean_eval, device, batch_size=16)
    lcm = LatentCarrierManager()
    lcm.calibrate_clean(cl_lat)

    def make_carrier(carrier_type: str, n_carriers: int) -> np.ndarray:
        if carrier_type == "spectral" and n_carriers == 1:
            sco = SpectralCarrierOptimizer(n_power_iter=30, n_samples=80,
                                            seed=args.seed, t_low=20, t_high=500)
            cs, _ = sco.compute_optimal_carrier(pipe, carrier_prompts,
                                                  device=device, n_carriers=1)
            return cs[0]
        c, _ = build_protocol_carrier(pipe, carrier_prompts, base_imgs,
                                       device=device,
                                       carrier_type=carrier_type,
                                       n_carriers=n_carriers, seed=args.seed)
        return c

    # Locked baseline
    DEFAULT = {
        "carrier_type": "residual_multi_masked_sum",
        "n_carriers": 4,
        "beta": 5.0,
        "radio_delta": 6.0,
        "clean_leak_lambda": 0.05,
        "mnt_weighting": "sqrt_inverse_wr",
        "warmup_frac": 0.2,
        "lora_rank": 16,
    }

    VARIANTS: List[Tuple[str, Dict[str, Any]]] = [
        ("baseline", {}),
        ("beta3", {"beta": 3.0}),
        ("beta7", {"beta": 7.0}),
        ("delta4", {"radio_delta": 4.0}),
        ("delta8", {"radio_delta": 8.0}),
        ("mask_off", {"carrier_type": "multi_spectral_sum"}),
        ("multi1", {"carrier_type": "spectral", "n_carriers": 1}),
        ("multi8", {"n_carriers": 8}),
        ("leak0", {"clean_leak_lambda": 0.0}),
        ("leak10", {"clean_leak_lambda": 0.10}),
        ("mnt_none", {"mnt_weighting": "none"}),
        ("mnt_inverse", {"mnt_weighting": "inverse_wr"}),
        ("warmup0", {"warmup_frac": 0.0}),
        ("warmup40", {"warmup_frac": 0.4}),
        ("rank4", {"lora_rank": 4}),
        ("rank32", {"lora_rank": 32}),
    ]
    if args.variants:
        VARIANTS = [v for v in VARIANTS if v[0] in args.variants]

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

    for name, override in VARIANTS:
        cfg_v = {**DEFAULT, **override}
        carrier = make_carrier(cfg_v["carrier_type"], cfg_v["n_carriers"])
        injector = SemanticRadioactiveInjector(beta=cfg_v["beta"], key_seed=args.seed)
        wm_imgs = injector.watermark_images_with_carrier(
            pipe.vae, base_imgs, carrier, beta=cfg_v["beta"], residual_preserve=True,
        )
        n_wm = int(round(args.wr * args.n_ft))
        mask = np.zeros(args.n_ft, dtype=np.float32)
        mask[:n_wm] = 1.0
        bs = max(1, min(LORA_BATCH, args.n_ft))
        steps_per_epoch = max(1, args.n_ft // bs)
        epochs = max(1, int(math.ceil(args.total_steps / steps_per_epoch)))
        cfg = RadioactiveConfig(
            model_id=model_dir, lora_rank=cfg_v["lora_rank"],
            lora_alpha=cfg_v["lora_rank"],
            lora_epochs=epochs, lora_batch_size=bs, lora_lr=LORA_LR,
            num_inference_steps=INFER_STEPS, output_dir=str(run / f"lora_{name}"),
            radio_delta=cfg_v["radio_delta"], radio_warmup_frac=cfg_v["warmup_frac"],
        )
        ft = MaskedLoRAFineTuner(cfg)
        sample_weights = np.ones_like(mask, dtype=np.float32)
        if cfg_v["mnt_weighting"] != "none" and args.wr > 0:
            if cfg_v["mnt_weighting"] == "inverse_wr":
                wm_w = min(20.0, 1.0 / max(args.wr, 1e-6))
            else:
                wm_w = min(20.0, 1.0 / np.sqrt(max(args.wr, 1e-6)))
            sample_weights[mask > 0.5] = wm_w
        t0 = time.time()
        suspect = ft.finetune(
            clone_pipe(), images=wm_imgs, prompts=train_prompts,
            carrier_flat=carrier.astype(np.float32),
            sample_mask=mask, sample_weights=sample_weights,
            clean_leak_lambda=float(cfg_v["clean_leak_lambda"]),
        )
        train_sec = time.time() - t0
        gen = ft.generate(suspect, eval_prompts, n_images=args.n_eval)
        del suspect; gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        metrics = full_detection(pipe.vae, gen, clean_eval, carrier, lcm.mu_clean,
                                  alpha=0.01, device=device).to_dict()
        pos = compute_watermark_scores(pipe.vae, gen, carrier, lcm.mu_clean, device=device)
        neg = compute_watermark_scores(pipe.vae, clean_eval, carrier, lcm.mu_clean, device=device)
        np.save(run / f"scores_{name}_pos.npy", np.asarray(pos, dtype=np.float32))
        np.save(run / f"scores_{name}_neg.npy", np.asarray(neg, dtype=np.float32))
        payload = {
            "variant": name, "config": cfg_v, "train_sec": train_sec,
            **metrics,
            "detectors": ensemble_metrics(pos, neg),
            "pos_scores_file": f"scores_{name}_pos.npy",
            "neg_scores_file": f"scores_{name}_neg.npy",
        }
        save(name, payload)
        print(f"[ablation] {name}: AUC={metrics['auc']:.4f} TPR1={metrics['tpr_at_fpr_001']:.3f} "
              f"TPR5={metrics['tpr_at_fpr_005']:.3f}", flush=True)
    print("[DONE] component ablation")


if __name__ == "__main__":
    main()
