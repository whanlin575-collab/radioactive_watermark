"""Train a small set of UNRELATED LoRAs (no watermark, random subsets)
to be used as open-world false-positive negative sources.

Each unrelated LoRA simulates "another user fine-tunes SD on their own
clean dataset, never touched our carrier". The auditor's detector should
report FPR ≈ alpha on these. If FPR > alpha, the carrier signal is
contaminating innocent users.

Outputs (under RADIO_WORK_DIR/results/unrelated_loras/<dataset>_<id>/):
  lora_weights/                 PEFT-saved LoRA
  gens/0000.png .. (--n-gen images)
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import random
import sys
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


def find_model() -> str:
    env_val = os.environ.get("RADIO_MODEL_DIR")
    if env_val and os.path.isdir(env_val) and os.path.isdir(os.path.join(env_val, "vae")):
        return os.path.abspath(env_val)
    for n in ["stable-diffusion-v1-5-main", "stable-diffusion-v1-4", "stable-diffusion-2-1-base"]:
        p = os.path.join(PROJECT_ROOT, "model", n)
        if os.path.isdir(os.path.join(p, "vae")):
            return p
    return "runwayml/stable-diffusion-v1-5"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--caption-file", required=True)
    parser.add_argument("--n-loras", type=int, default=5)
    parser.add_argument("--n-train", type=int, default=100)
    parser.add_argument("--lora-epochs", type=int, default=20)
    parser.add_argument("--n-gen", type=int, default=100)
    parser.add_argument("--seed-base", type=int, default=2025)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    work = Path(os.environ.get("RADIO_WORK_DIR", PROJECT_ROOT))

    from diffusers import DDIMScheduler, StableDiffusionPipeline
    from radioactive.config import RadioactiveConfig
    from radioactive.train.finetune import LoRAFineTuner
    from PIL import Image as PILImage

    model_dir = find_model()
    pipe = StableDiffusionPipeline.from_pretrained(
        model_dir, torch_dtype=torch.float16, safety_checker=None,
    ).to(device)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)

    files = sorted([p for p in Path(args.image_dir).iterdir()
                    if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}])
    if not files:
        raise RuntimeError(f"no images in {args.image_dir}")

    prompts_all = load_coco_captions(args.caption_file)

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

    for k in range(args.n_loras):
        seed = args.seed_base + 4000 + k * 17
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        run_dir = (work / "results" / "unrelated_loras"
                    / f"{args.dataset_name}_lora{k:02d}_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}")
        run_dir.mkdir(parents=True, exist_ok=True)
        print(f"[unrelated] {args.dataset_name} lora{k:02d} seed={seed} -> {run_dir}", flush=True)

        idx = np.random.permutation(len(files))[:args.n_train]
        train_imgs = [PILImage.open(files[i]).convert("RGB").resize((512, 512), PILImage.LANCZOS)
                       for i in idx]
        rng_p = random.Random(seed + 1)
        rng_p.shuffle(prompts_all)
        train_prompts = [prompts_all[i % len(prompts_all)] for i in range(args.n_train)]
        gen_prompts = [prompts_all[(args.n_train + i) % len(prompts_all)] for i in range(args.n_gen)]

        cfg = RadioactiveConfig(
            model_id=model_dir, lora_rank=16, lora_alpha=16,
            lora_epochs=args.lora_epochs, lora_batch_size=8, lora_lr=5e-5,
            num_inference_steps=INFER_STEPS, output_dir=str(run_dir / "lora"),
            radio_delta=0.0, radio_warmup_frac=0.0,
        )
        ft = LoRAFineTuner(cfg)
        suspect = ft.finetune(clone_pipe(), images=train_imgs, prompts=train_prompts,
                                carrier_flat=None)
        gens = ft.generate(suspect, gen_prompts, n_images=args.n_gen)
        gens_dir = run_dir / "gens"
        gens_dir.mkdir(parents=True, exist_ok=True)
        for i, img in enumerate(gens):
            img.save(gens_dir / f"{i:04d}.png")
        del suspect
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        manifest = {
            "dataset": args.dataset_name,
            "k": k,
            "seed": seed,
            "n_train": args.n_train,
            "lora_epochs": args.lora_epochs,
            "n_gen": args.n_gen,
            "model_dir": model_dir,
        }
        (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print("[DONE] unrelated_loras", flush=True)


if __name__ == "__main__":
    main()
