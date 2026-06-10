"""
Open-world FPR calibration for radioactive training-data provenance.

The detector is calibrated against multiple clean negative sources instead of
one clean pool:
  - vanilla generations from one or more base models,
  - clean LoRA models trained with different seeds/prompt offsets,
  - optional real-image directories.

This addresses the reviewer concern that TPR@FPR is overfit to a single clean
distribution. It reports per-image mean-score FPR and model-level sparse
statistics (top20 / mixture) calibrated from clean-only pseudo-model samples.
"""
from __future__ import annotations

import argparse
import copy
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
os.environ.update({"TRANSFORMERS_VERBOSITY": "error", "PYTHONUNBUFFERED": "1", "WANDB_DISABLED": "true"})

if __name__ != "__main__":
    raise SystemExit(0)
from multiprocessing import freeze_support; freeze_support()

import numpy as np
import torch
from PIL import Image

from protocol_alignment import load_coco_captions
from radioactive.config import RadioactiveConfig
from radioactive.core.latent_carrier import LatentCarrierManager
from radioactive.core.radioactivity_detector import compute_watermark_scores
from radioactive.train.finetune import LoRAFineTuner


GEN_BATCH = 8
INFER_STEPS = 50
GUIDANCE = 7.5


def P(msg: str) -> None:
    print(msg, flush=True)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_imgs(folder: Path, limit: int) -> List[Image.Image]:
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    files = sorted([p for p in folder.iterdir() if p.suffix.lower() in exts])[:limit]
    return [Image.open(p).convert("RGB") for p in files]


def save_imgs(imgs: List[Image.Image], folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for i, img in enumerate(imgs):
        img.save(folder / f"{i:04d}.png")


def clone_pipe(pipe: Any):
    from diffusers import DDIMScheduler, StableDiffusionPipeline
    src = pipe.unet._orig_mod if hasattr(pipe.unet, "_orig_mod") else pipe.unet
    p = StableDiffusionPipeline(
        vae=pipe.vae,
        text_encoder=pipe.text_encoder,
        tokenizer=pipe.tokenizer,
        unet=copy.deepcopy(src),
        scheduler=DDIMScheduler.from_config(pipe.scheduler.config),
        safety_checker=None,
        feature_extractor=None,
    )
    p.set_progress_bar_config(disable=True)
    return p


def gen_images(pipe: Any, prompts: List[str], n: int, seed_offset: int) -> List[Image.Image]:
    imgs: List[Image.Image] = []
    for s in range(0, n, GEN_BATCH):
        e = min(s + GEN_BATCH, n)
        ps = [prompts[i % len(prompts)] for i in range(s, e)]
        gs = [torch.Generator("cpu").manual_seed(seed_offset + i) for i in range(s, e)]
        imgs.extend(pipe(ps, num_inference_steps=INFER_STEPS, guidance_scale=GUIDANCE, generator=gs).images)
        if e % 50 == 0 or e == n:
            P(f"    generated {e}/{n}")
    return imgs


def topk_stat(scores: np.ndarray, frac: float = 0.20) -> float:
    x = np.sort(np.asarray(scores, dtype=np.float64))
    k = max(1, int(np.ceil(len(x) * frac)))
    return float(x[-k:].mean())


def mixture_stat(scores: np.ndarray, neg_ref: np.ndarray) -> float:
    scores = np.asarray(scores, dtype=np.float64)
    neg = np.asarray(neg_ref, dtype=np.float64)
    mu = float(neg.mean())
    sigma = float(neg.std() + 1e-6)
    z = (scores - mu) / sigma
    return float(np.log1p(np.exp(z - 2.0)).mean())


def auc_from_stats(pos: np.ndarray, neg: np.ndarray) -> float:
    vals = np.r_[pos, neg]
    labels = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    order = np.argsort(vals)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(vals) + 1)
    n_pos = len(pos)
    n_neg = len(neg)
    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2) / max(n_pos * n_neg, 1))


def bootstrap_detector(
    pos_scores: np.ndarray,
    neg_scores: np.ndarray,
    n_query: int,
    boot: int,
    seed: int,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    out: Dict[str, Any] = {}
    for detector in ["top20", "mixture"]:
        pos_vals = []
        null_vals = []
        for _ in range(boot):
            ip = rng.choice(len(pos_scores), size=n_query, replace=True)
            ineg = rng.choice(len(neg_scores), size=n_query, replace=True)
            pos = pos_scores[ip]
            neg = neg_scores[ineg]
            if detector == "top20":
                pos_vals.append(topk_stat(pos, 0.20))
                null_vals.append(topk_stat(neg, 0.20))
            else:
                pos_vals.append(mixture_stat(pos, neg_scores))
                null_vals.append(mixture_stat(neg, neg_scores))
        pos_arr = np.asarray(pos_vals)
        null_arr = np.asarray(null_vals)
        row: Dict[str, Any] = {
            "stat_auc": auc_from_stats(pos_arr, null_arr),
            "pos_mean": float(pos_arr.mean()),
            "null_mean": float(null_arr.mean()),
        }
        for alpha, label in [(0.01, "1pct"), (0.05, "5pct")]:
            thr = float(np.quantile(null_arr, 1.0 - alpha, method="higher"))
            row[f"threshold_{label}"] = thr
            row[f"emp_fpr_{label}"] = float(np.mean(null_arr >= thr))
            row[f"tpr_at_{label}_fpr"] = float(np.mean(pos_arr >= thr))
        out[detector] = row
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-run", required=True, help="Run dir containing spectral_carrier.npz and latent_carrier.npz")
    parser.add_argument("--positive-dir", required=True, help="Directory of suspect/positive generated images")
    parser.add_argument("--caption-file", required=True)
    parser.add_argument("--base-models", nargs="+", required=True)
    parser.add_argument("--clean-seeds", nargs="+", type=int, default=[111, 222, 333])
    parser.add_argument("--prompt-offsets", nargs="+", type=int, default=[0, 300, 600])
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--n-query", nargs="+", type=int, default=[50, 100])
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--real-dir", default=None)
    args = parser.parse_args()

    seed_all(2025)
    from diffusers import DDIMScheduler, StableDiffusionPipeline

    device = "cuda" if torch.cuda.is_available() else "cpu"
    work = Path(os.environ.get("RADIO_WORK_DIR", PROJECT_ROOT))
    out_root = Path(args.output_root) if args.output_root else work / "results" / "openworld_fpr"
    run = out_root / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run.mkdir(parents=True, exist_ok=True)

    source = Path(args.source_run)
    carrier = np.load(source / "spectral_carrier.npz")["v"].astype(np.float32)
    lcm = LatentCarrierManager.load(str(source / "latent_carrier.npz"))
    pos_imgs = load_imgs(Path(args.positive_dir), args.n)
    prompts_all = load_coco_captions(args.caption_file)

    # Use VAE from the first base model for score extraction. SD v1.x VAEs are
    # compatible enough for this provenance score calibration; each base model
    # still contributes its own generated negative distribution.
    score_pipe = StableDiffusionPipeline.from_pretrained(args.base_models[0], torch_dtype=torch.float16, safety_checker=None).to(device)
    score_pipe.scheduler = DDIMScheduler.from_config(score_pipe.scheduler.config)
    score_pipe.set_progress_bar_config(disable=True)
    pos_scores = compute_watermark_scores(score_pipe.vae, pos_imgs, carrier, lcm.mu_clean, device=device)

    neg_sources: Dict[str, np.ndarray] = {}
    for model_idx, model_id in enumerate(args.base_models):
        P(f"[base] {model_id}")
        pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=torch.float16, safety_checker=None).to(device)
        pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
        pipe.set_progress_bar_config(disable=True)
        for offset in args.prompt_offsets:
            prompts = [prompts_all[(offset + i) % len(prompts_all)] for i in range(args.n)]
            vanilla_dir = run / f"vanilla_m{model_idx}_off{offset}"
            if vanilla_dir.is_dir() and len(list(vanilla_dir.glob("*.png"))) >= args.n:
                imgs = load_imgs(vanilla_dir, args.n)
            else:
                imgs = gen_images(pipe, prompts, args.n, seed_offset=80000 + model_idx * 10000 + offset)
                save_imgs(imgs, vanilla_dir)
            neg_sources[f"vanilla_m{model_idx}_off{offset}"] = compute_watermark_scores(score_pipe.vae, imgs, carrier, lcm.mu_clean, device=device)

        clean_base = load_imgs(source / "clean_base", min(args.n, 200))
        for seed in args.clean_seeds:
            label = f"clean_lora_m{model_idx}_seed{seed}"
            out_dir = run / label
            gen_dir = out_dir / "gen"
            if gen_dir.is_dir() and len(list(gen_dir.glob("*.png"))) >= args.n:
                imgs = load_imgs(gen_dir, args.n)
            else:
                cfg = RadioactiveConfig(
                    model_id=model_id,
                    lora_rank=16,
                    lora_alpha=16,
                    lora_epochs=20,
                    lora_batch_size=8,
                    lora_lr=5e-5,
                    num_inference_steps=INFER_STEPS,
                    guidance_scale=GUIDANCE,
                    output_dir=str(out_dir / "lora"),
                    radio_delta=0.0,
                )
                ft = LoRAFineTuner(cfg)
                train_prompts = [prompts_all[(seed + i) % len(prompts_all)] for i in range(len(clean_base))]
                clean_pipe = ft.finetune(clone_pipe(pipe), images=clean_base, prompts=train_prompts, carrier_flat=None)
                eval_prompts = [prompts_all[(seed + 500 + i) % len(prompts_all)] for i in range(args.n)]
                imgs = ft.generate(clean_pipe, eval_prompts, n_images=args.n)
                save_imgs(imgs, gen_dir)
                del clean_pipe
                torch.cuda.empty_cache()
            neg_sources[label] = compute_watermark_scores(score_pipe.vae, imgs, carrier, lcm.mu_clean, device=device)
        del pipe
        torch.cuda.empty_cache()

    if args.real_dir:
        real_path = Path(args.real_dir)
        if real_path.is_dir():
            imgs = load_imgs(real_path, args.n)
            neg_sources["real_images"] = compute_watermark_scores(score_pipe.vae, imgs, carrier, lcm.mu_clean, device=device)

    all_neg = np.concatenate(list(neg_sources.values()))
    per_image: Dict[str, Any] = {}
    for alpha, label in [(0.01, "1pct"), (0.05, "5pct")]:
        thr = float(np.quantile(all_neg, 1.0 - alpha, method="higher"))
        per_image[f"threshold_{label}"] = thr
        per_image[f"positive_tpr_{label}"] = float(np.mean(pos_scores >= thr))
        per_image[f"global_fpr_{label}"] = float(np.mean(all_neg >= thr))
    per_source = {}
    for name, scores in neg_sources.items():
        per_source[name] = {
            "n": len(scores),
            "mean": float(np.mean(scores)),
            "std": float(np.std(scores)),
            "fpr_1pct": float(np.mean(scores >= per_image["threshold_1pct"])),
            "fpr_5pct": float(np.mean(scores >= per_image["threshold_5pct"])),
        }

    sparse = {}
    for nq in args.n_query:
        sparse[f"nq{nq}"] = bootstrap_detector(pos_scores, all_neg, nq, args.bootstrap, 9000 + nq)

    result = {
        "params": vars(args),
        "source_run": str(source),
        "positive_dir": args.positive_dir,
        "positive_n": len(pos_scores),
        "negative_sources": per_source,
        "per_image_calibration": per_image,
        "sparse_calibration": sparse,
    }
    (run / "openworld_fpr.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    np.savez_compressed(run / "scores.npz", pos_scores=pos_scores, all_neg=all_neg, **{f"neg_{k}": v for k, v in neg_sources.items()})
    P(f"[DONE] {run}")


if __name__ == "__main__":
    main()
