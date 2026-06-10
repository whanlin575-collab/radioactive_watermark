"""LoRA rank ablation: does b_w decoupling hold as attacker rank grows?

For r in {8, 16, 32, 64}, retrain a LoRA on the same wm dataset (n_ft=200,
ρ=1.0 — full watermark, isolating the rank effect from dilution), and
report:
    - final b_w norm (should stabilize near δ=6.0 if decoupling holds)
    - alignment <b_w / |b_w|, -v>  (should stay near +1)
    - detection AUC on n_audit=50 generations
If decoupling fails at large r, AUC will drop while LoRA absorbs the carrier.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from radioactive.config import RadioactiveConfig
from radioactive.core.radioactivity_detector import full_detection
from experiments.finetune_masked import MaskedLoRAFineTuner


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora-source-run", required=True,
                    help="An existing run_dwbench_wr_sweep result dir; we steal its prepared assets.")
    ap.add_argument("--ranks", nargs="+", type=int, default=[8, 16, 32, 64])
    ap.add_argument("--n-ft", type=int, default=200)
    ap.add_argument("--total-steps", type=int, default=1500)
    ap.add_argument("--n-audit", type=int, default=50)
    ap.add_argument("--output", required=True)
    ap.add_argument("--seed", type=int, default=2025)
    args = ap.parse_args()

    src = Path(args.lora_source_run)
    assert (src / "spectral_carrier.npz").exists(), f"missing carrier in {src}"
    carrier = np.load(src / "spectral_carrier.npz")["v"].astype(np.float32).reshape(-1)
    carrier = carrier / (np.linalg.norm(carrier) + 1e-12)

    lcm_data = np.load(src / "latent_carrier.npz", allow_pickle=True)
    mu_clean = lcm_data["mu_clean"].astype(np.float64)

    # Use the wr=1.0 watermarked images from a finished trial0 sub-folder if it exists,
    # else fall back to the first lora_n* dir's assumption (we recreate them here).
    # For an ablation we only need n_ft images watermarked by the same carrier.
    from radioactive.core.semantic_injector import SemanticRadioactiveInjector
    from diffusers import DDIMScheduler, StableDiffusionPipeline

    device = "cuda" if torch.cuda.is_available() else "cpu"
    base_dir = "/root/autodl-tmp/watermark2/model/stable-diffusion-v1-5-main"
    pipe = StableDiffusionPipeline.from_pretrained(base_dir, torch_dtype=torch.float16,
                                                   safety_checker=None).to(device)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)

    image_dir = Path("/root/autodl-tmp/runs/dwbench_data/pokemon/images")
    files = sorted([p for p in image_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}])
    src_imgs = [Image.open(files[i % len(files)]).convert("RGB").resize((512, 512), Image.LANCZOS)
                for i in range(args.n_ft)]
    injector = SemanticRadioactiveInjector(beta=5.0, key_seed=args.seed)
    wm_imgs = injector.watermark_images_with_carrier(pipe.vae, src_imgs, carrier,
                                                     beta=5.0, residual_preserve=True)

    clean_eval_dir = src / "clean_eval"
    clean_eval = [Image.open(p).convert("RGB") for p in sorted(clean_eval_dir.glob("*.png"))[:100]]
    sys.path.insert(0, "/root/autodl-tmp/watermark2")
    from protocol_alignment import load_coco_captions
    prompts = load_coco_captions("/root/autodl-tmp/watermark2/annotations/captions_train2017.json")
    prompts = prompts[: args.n_ft]
    eval_prompts = prompts[: args.n_audit]

    results = {}
    for rank in args.ranks:
        print(f"\n=== LoRA rank {rank} ===", flush=True)
        cfg = RadioactiveConfig(
            model_id=base_dir, lora_rank=rank, lora_alpha=rank,
            lora_epochs=max(1, args.total_steps // (args.n_ft // 8)),
            lora_batch_size=8, lora_lr=5e-5, num_inference_steps=50,
            output_dir=str(src / f"rank_ablation_r{rank}"),
            radio_delta=6.0, radio_warmup_frac=0.2,
        )
        ft = MaskedLoRAFineTuner(cfg)
        # Clone pipe so each rank trains a fresh UNet
        clone = StableDiffusionPipeline(
            vae=pipe.vae, text_encoder=pipe.text_encoder, tokenizer=pipe.tokenizer,
            unet=copy.deepcopy(pipe.unet._orig_mod if hasattr(pipe.unet, "_orig_mod") else pipe.unet),
            scheduler=DDIMScheduler.from_config(pipe.scheduler.config),
            safety_checker=None, feature_extractor=None,
        )
        clone.set_progress_bar_config(disable=True)

        t0 = time.time()
        suspect = ft.finetune(
            clone, images=wm_imgs, prompts=prompts,
            carrier_flat=carrier.astype(np.float32),
            sample_mask=np.ones(args.n_ft, dtype=np.float32),
            sample_weights=np.ones(args.n_ft, dtype=np.float32),
            clean_leak_lambda=0.0,
        )
        train_sec = time.time() - t0

        b_w = getattr(suspect, "_wm_bias", None)
        if b_w is not None:
            b_w_flat = b_w.detach().float().cpu().numpy().reshape(-1)
            b_w_norm = float(np.linalg.norm(b_w_flat))
            alignment = float(-(b_w_flat @ carrier) / (b_w_norm + 1e-12))
        else:
            b_w_norm, alignment = 0.0, 0.0

        gen = ft.generate(suspect, eval_prompts, n_images=args.n_audit)
        metrics = full_detection(pipe.vae, gen, clean_eval, carrier, mu_clean,
                                 alpha=0.01, device=device).to_dict()

        results[f"r{rank}"] = {
            "rank": rank,
            "train_sec": train_sec,
            "b_w_norm": b_w_norm,
            "b_w_alignment_with_minus_v": alignment,
            "metrics": metrics,
        }
        print(json.dumps(results[f"r{rank}"], indent=2, default=str), flush=True)

        del suspect, clone
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(results, indent=2, default=str))
    print(f"\n[DONE] LoRA rank ablation: {args.output}", flush=True)


if __name__ == "__main__":
    main()
