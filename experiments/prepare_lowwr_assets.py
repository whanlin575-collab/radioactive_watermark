"""One-shot asset preparation for the low-WR frontier experiment.

Generates and caches per-dataset assets that all subsequent low-WR sweeps
share, so the spectral carrier and clean reference pool are computed exactly
ONCE per dataset (not per (n_ft, WR, trial) cell). This is the cheapest part
of the pipeline but the most reused; centralising it removes a major source
of variance and saves ~30% of GPU wall-clock.

Outputs (under ``RADIO_WORK_DIR/assets/<dataset>/``):
  spectral_carrier.npz   v (D,)            time-weighted spectral carrier
  latent_carrier.npz     mu_clean, sigma   per-dim clean stats from clean_pool
  clean_pool/0000.png .. clean_pool/N-1.png
  clean_pool_scores.npy   scores against carrier (for downstream null pool)
  carrier_stats.json      metadata (carrier_type, n_carriers, eigenvalues, ...)
  manifest.json           full args, seeds, hashes
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import List

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(os.environ.get("RADIO_WORK_DIR", PROJECT_ROOT))
os.environ.update({"TRANSFORMERS_VERBOSITY": "error", "PYTHONUNBUFFERED": "1",
                   "WANDB_DISABLED": "true"})

import numpy as np
import torch
from PIL import Image

from protocol_alignment import load_coco_captions


GEN_BATCH = 8
INFER_STEPS = 50
GUIDANCE = 7.5


def P(msg: str) -> None:
    print(msg, flush=True)


def find_model() -> str:
    env_val = os.environ.get("RADIO_MODEL_DIR")
    if env_val and os.path.isdir(env_val) and os.path.isdir(os.path.join(env_val, "vae")):
        return os.path.abspath(env_val)
    for n in ["stable-diffusion-v1-5-main", "stable-diffusion-v1-4", "stable-diffusion-2-1-base"]:
        p = os.path.join(PROJECT_ROOT, "model", n)
        if os.path.isdir(os.path.join(p, "vae")):
            return p
    return "runwayml/stable-diffusion-v1-5"


def load_source_images(image_dir: str, n: int) -> List[Image.Image]:
    files = sorted([p for p in Path(image_dir).iterdir()
                    if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}])
    if len(files) < n:
        raise RuntimeError(f"{image_dir} only has {len(files)} images, need {n}")
    return [Image.open(p).convert("RGB").resize((512, 512), Image.LANCZOS) for p in files[:n]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--caption-file", required=True)
    parser.add_argument("--n-clean", type=int, default=500)
    parser.add_argument("--n-source", type=int, default=300,
                        help="Number of original-source images to cache for "
                             "downstream watermark injection (must be >= max n_ft).")
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--carrier-type", default="residual_multi_masked_sum")
    parser.add_argument("--n-carriers", type=int, default=4)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    work = Path(os.environ.get("RADIO_WORK_DIR", PROJECT_ROOT))
    asset_dir = work / "assets" / args.dataset_name
    asset_dir.mkdir(parents=True, exist_ok=True)
    clean_dir = asset_dir / "clean_pool"
    clean_dir.mkdir(exist_ok=True)
    src_dir = asset_dir / "source_images"
    src_dir.mkdir(exist_ok=True)

    manifest_path = asset_dir / "manifest.json"

    P(f"[asset] dataset={args.dataset_name} -> {asset_dir}")

    from diffusers import DDIMScheduler, StableDiffusionPipeline
    from radioactive.core.spectral_carrier import SpectralCarrierOptimizer
    from radioactive.core.latent_carrier import encode_images_batch
    from experiments.carrier_protocol import build_protocol_carrier
    from experiments.provenance_metrics import roc_auc_tpr

    model_dir = find_model()
    pipe = StableDiffusionPipeline.from_pretrained(
        model_dir, torch_dtype=torch.float16, safety_checker=None,
    ).to(device)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)

    prompts_all = load_coco_captions(args.caption_file)
    rng = random.Random(args.seed)
    rng.shuffle(prompts_all)
    if len(prompts_all) < args.n_clean + 600:
        prompts_all = (prompts_all * ((args.n_clean + 600) // len(prompts_all) + 1))
    carrier_prompts = prompts_all[:256]
    clean_prompts = prompts_all[300:300 + args.n_clean]
    suspect_prompts = prompts_all[300 + args.n_clean: 300 + 2 * args.n_clean]
    train_prompts = prompts_all[300 + 2 * args.n_clean: 300 + 2 * args.n_clean + args.n_source]

    # Source images (original dataset crops, used for watermark injection)
    source_imgs = load_source_images(args.image_dir, args.n_source)
    # Save the index list so downstream sweeps load the same N source images.
    for i, img in enumerate(source_imgs):
        out = src_dir / f"{i:04d}.png"
        if not out.exists():
            img.save(out)
    P(f"[asset] cached {len(source_imgs)} source images -> {src_dir}")

    # Build carrier (final protocol)
    carrier_path = asset_dir / "spectral_carrier.npz"
    stats_path = asset_dir / "carrier_stats.json"
    if carrier_path.exists() and stats_path.exists():
        carrier = np.load(carrier_path)["v"]
        carrier_stats = json.loads(stats_path.read_text())
        P(f"[asset] reused carrier {carrier_path}")
    else:
        if args.carrier_type == "spectral" and args.n_carriers == 1:
            sco = SpectralCarrierOptimizer(n_power_iter=30, n_samples=80,
                                            seed=args.seed, t_low=20, t_high=500)
            carriers, carrier_stats = sco.compute_optimal_carrier(
                pipe, carrier_prompts, device=device, n_carriers=1)
            carrier = carriers[0]
        else:
            carrier, carrier_stats = build_protocol_carrier(
                pipe, carrier_prompts, source_imgs, device=device,
                carrier_type=args.carrier_type, n_carriers=args.n_carriers,
                seed=args.seed,
            )
        np.savez_compressed(carrier_path, v=carrier, carrier_type=args.carrier_type)
        stats_path.write_text(json.dumps(carrier_stats, indent=2, default=str))
        P(f"[asset] wrote {carrier_path}")

    # Clean reference pool generated from base model (the auditor's null pool)
    n_existing = len(list(clean_dir.glob("*.png")))
    if n_existing >= args.n_clean:
        clean_imgs = sorted(clean_dir.glob("*.png"))[:args.n_clean]
        clean_imgs = [Image.open(p).convert("RGB") for p in clean_imgs]
        P(f"[asset] reused {len(clean_imgs)} clean_pool images")
    else:
        clean_imgs = []
        for s in range(0, args.n_clean, GEN_BATCH):
            e = min(s + GEN_BATCH, args.n_clean)
            gens = [torch.Generator("cpu").manual_seed(args.seed + 70000 + i)
                    for i in range(s, e)]
            batch = pipe(clean_prompts[s:e], num_inference_steps=INFER_STEPS,
                         guidance_scale=GUIDANCE, generator=gens).images
            for k, img in enumerate(batch):
                img.save(clean_dir / f"{s + k:04d}.png")
            clean_imgs.extend(batch)
            P(f"[asset] clean_pool {e}/{args.n_clean}")

    # Compute mu_clean / sigma_clean and clean scores
    cl_lat = encode_images_batch(pipe.vae, clean_imgs, device, batch_size=16)
    mu_clean = cl_lat.mean(axis=0).astype(np.float64)
    sigma_clean = cl_lat.std(axis=0).astype(np.float64)
    np.savez_compressed(asset_dir / "latent_carrier.npz",
                         w_model=carrier.astype(np.float64),
                         mu_clean=mu_clean, sigma_clean=sigma_clean,
                         latent_dim=int(carrier.size))
    # Clean pool scores against carrier
    v_unit = carrier.astype(np.float64) / (np.linalg.norm(carrier) + 1e-12)
    centered = cl_lat.astype(np.float64) - mu_clean[np.newaxis, :]
    clean_scores = centered @ v_unit
    np.save(asset_dir / "clean_pool_scores.npy", clean_scores.astype(np.float32))
    P(f"[asset] clean_scores shape={clean_scores.shape}, mean={clean_scores.mean():.4f}, std={clean_scores.std():.4f}")

    # Suspect / train prompt pools (used by sweep to draw query prompts)
    (asset_dir / "suspect_prompt_pool.json").write_text(
        json.dumps(suspect_prompts, indent=0, ensure_ascii=False))
    (asset_dir / "train_prompt_pool.json").write_text(
        json.dumps(train_prompts, indent=0, ensure_ascii=False))
    (asset_dir / "carrier_prompt_pool.json").write_text(
        json.dumps(carrier_prompts, indent=0, ensure_ascii=False))

    h = hashlib.sha256(carrier.tobytes()).hexdigest()[:16]
    manifest = {
        "dataset": args.dataset_name,
        "image_dir": args.image_dir,
        "caption_file": args.caption_file,
        "n_clean": args.n_clean,
        "n_source": args.n_source,
        "seed": args.seed,
        "carrier_type": args.carrier_type,
        "n_carriers": args.n_carriers,
        "carrier_sha256_16": h,
        "model_dir": find_model(),
        "created_at": datetime.now().isoformat(),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    P(f"[asset] manifest -> {manifest_path}")
    P("[DONE]")


if __name__ == "__main__":
    main()
