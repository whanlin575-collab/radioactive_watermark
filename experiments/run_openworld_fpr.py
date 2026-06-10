"""
Open-World False-Positive Rate Evaluation
==========================================

Protocol (aligned with WAVES ICML 2024 / Tree-Ring / ROBIN):
  - Threshold calibration: set 1% FPR threshold on held-out vanilla SD negatives
  - Fix threshold once, then evaluate FPR on every negative source:
    * Vanilla SD (same model, no watermark, different prompts)
    * LSR clean_base (original un-watermarked training images)
    * Real photos (optional, COCO val2017 or similar)
    * Tree-Ring outputs (optional, cross-method)
    * ROBIN outputs (optional, cross-method)
  - Positive set: watermarked images from wm_spectral/ (known AUC ≈ 1.0)
  - Report per-source FPR + macro/micro FPR + confusion matrix

Usage:
  python run_openworld_fpr.py \\
    --run-dir results/lsr/2026-03-24_00-35-17 \\
    --output-dir results/security/openworld_fpr_seed2025

  python experiments/run_openworld_fpr.py \\
    --run-dir results/lsr/2026-03-24_00-35-17 \\
    --output-dir results/security/openworld_fpr_seed2025 \\
    --real-dir /path/to/coco_val2017_100
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(os.environ.get("RADIO_WORK_DIR", PROJECT_ROOT))

from protocol_alignment import default_caption_file, sample_prompt_splits
from radioactive.core.radioactivity_detector import compute_watermark_scores


def P(msg: str) -> None:
    print(msg, flush=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_model(project_root: Path) -> str:
    env_val = os.environ.get("RADIO_MODEL_DIR")
    if env_val:
        ep = Path(env_val).expanduser()
        if ep.is_dir() and (ep / "vae").is_dir():
            return str(ep.resolve())
    for name in ["stable-diffusion-v1-4", "stable-diffusion-v1-5-main",
                 "stable-diffusion-2-1-base"]:
        candidate = project_root / "model" / name
        if (candidate / "vae").is_dir():
            return str(candidate)
    return "runwayml/stable-diffusion-v1-5"


def load_dir_images(path: Path, limit: int) -> List[Image.Image]:
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    files = sorted(p for p in path.iterdir() if p.suffix.lower() in exts)[:limit]
    return [Image.open(fp).convert("RGB") for fp in files]


def gen_vanilla_sd(
    model_id: str, prompts: List[str], device: str, seed_off: int
) -> List[Image.Image]:
    from diffusers import AutoencoderKL, DDIMScheduler, StableDiffusionPipeline

    pipe = StableDiffusionPipeline.from_pretrained(
        model_id, torch_dtype=torch.float16, safety_checker=None
    )
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    try:
        pipe.enable_vae_tiling()
    except Exception:
        pass

    imgs: List[Image.Image] = []
    for i, prompt in enumerate(prompts):
        g = torch.Generator("cpu").manual_seed(seed_off + i)
        img = pipe(prompt, num_inference_steps=50, guidance_scale=7.5, generator=g).images[0]
        imgs.append(img)
        if (i + 1) % 20 == 0 or (i + 1) == len(prompts):
            P(f"    [{i + 1}/{len(prompts)}] generated")

    del pipe
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    return imgs


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    work_root = Path(os.environ.get("RADIO_WORK_DIR", str(project_root)))
    parser = argparse.ArgumentParser(description="Open-world FPR evaluation")
    parser.add_argument(
        "--run-dir",
        default=str(work_root / "results" / "lsr" / "2026-03-24_00-35-17"),
    )
    parser.add_argument(
        "--output-dir",
        default=str(work_root / "results" / "security" / "openworld_fpr_seed2025"),
    )
    parser.add_argument("--model-id", default=resolve_model(project_root))
    parser.add_argument(
        "--caption-file", default=str(default_caption_file(project_root))
    )
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--n-pos", type=int, default=100)
    parser.add_argument("--n-calibration", type=int, default=100)
    parser.add_argument("--n-neg", type=int, default=100)
    parser.add_argument("--real-dir", default=None)
    parser.add_argument("--tree-ring-dir", default=None)
    parser.add_argument("--robin-dir", default=None)
    args = parser.parse_args()

    set_seed(args.seed)
    t_start = time.time()

    run_dir = Path(args.run_dir).resolve()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    carrier = np.load(run_dir / "spectral_carrier.npz")["v"].astype(np.float64)
    mu_clean = np.load(run_dir / "latent_carrier.npz")["mu_clean"].astype(np.float64)

    P(f"\n{'='*70}")
    P(f"  Open-World False-Positive Rate Evaluation")
    P(f"  run_dir:  {run_dir}")
    P(f"  device:   {device}")
    P(f"{'='*70}\n")

    # ── Load VAE ──
    from diffusers import AutoencoderKL

    vae = AutoencoderKL.from_pretrained(args.model_id, subfolder="vae")
    vae = vae.to(device)
    vae.eval()

    # ── Load positive images from disk ──
    P("[LOAD] Loading watermarked positives from wm_spectral/")
    pos_images = load_dir_images(run_dir / "wm_spectral", args.n_pos)
    P(f"  {len(pos_images)} images loaded")

    pos_scores = compute_watermark_scores(vae, pos_images, carrier, mu_clean, device=device)

    # ── Calibration: generate vanilla SD negatives, set 99th percentile threshold ──
    P("[CALIBRATE] Generating vanilla SD calibration negatives")
    splits = sample_prompt_splits(
        args.caption_file,
        seed=args.seed,
        train_count=200,
        eval_count=100,
        clean_count=max(args.n_calibration + args.n_neg, 200),
        carrier_count=200,
    )
    cal_prompts = list(splits.clean[: args.n_calibration])
    vanilla_prompts = list(splits.clean[args.n_calibration : args.n_calibration + args.n_neg])

    cal_images = gen_vanilla_sd(args.model_id, cal_prompts, device, 71000)
    cal_scores = compute_watermark_scores(vae, cal_images, carrier, mu_clean, device=device)
    threshold = float(np.quantile(cal_scores, 0.99))

    P(f"  threshold (99th pct) = {threshold:.6f}")
    P(f"  calibration score: mean={float(np.mean(cal_scores)):.4f} std={float(np.std(cal_scores)):.4f}")

    # ── Positive TPR at fixed threshold ──
    tp = int((pos_scores > threshold).sum())
    fn = int((pos_scores <= threshold).sum())
    tpr = float((pos_scores > threshold).mean())
    P(f"\n[POSITIVE] TPR={tpr:.2%}  TP={tp}  FN={fn}  (n={len(pos_scores)})")

    # ── Build negative pools ──
    negative_sets: Dict[str, List[Image.Image]] = {}
    source_notes: Dict[str, str] = {}

    P("\n[NEG] Building negative source pools")

    P("  [vanilla_sd] Generating held-out vanilla SD negatives")
    negative_sets["vanilla_sd"] = gen_vanilla_sd(args.model_id, vanilla_prompts, device, 91000)
    source_notes["vanilla_sd"] = "Held-out clean prompts, same base model, no watermark"

    P("  [lsr_clean_base] Loading from clean_base/")
    negative_sets["lsr_clean_base"] = load_dir_images(run_dir / "clean_base", args.n_neg)
    source_notes["lsr_clean_base"] = "Original clean images before watermark injection"

    if args.real_dir:
        real_path = Path(args.real_dir).resolve()
        if real_path.is_dir():
            P(f"  [real_photos] Loading from {real_path}")
            negative_sets["real_photos"] = load_dir_images(real_path, args.n_neg)
            source_notes["real_photos"] = "Real-world natural photographs"
        else:
            P(f"  [WARN] --real-dir not found: {real_path}")

    if args.tree_ring_dir:
        tr_path = Path(args.tree_ring_dir).resolve()
        if tr_path.is_dir():
            P(f"  [tree_ring] Loading from {tr_path}")
            negative_sets["tree_ring"] = load_dir_images(tr_path, args.n_neg)
            source_notes["tree_ring"] = "Tree-Ring watermarked outputs (cross-method negative)"
        else:
            P(f"  [WARN] --tree-ring-dir not found: {tr_path}")

    if args.robin_dir:
        rb_path = Path(args.robin_dir).resolve()
        if rb_path.is_dir():
            P(f"  [robin] Loading from {rb_path}")
            negative_sets["robin"] = load_dir_images(rb_path, args.n_neg)
            source_notes["robin"] = "ROBIN watermarked outputs (cross-method negative)"
        else:
            P(f"  [WARN] --robin-dir not found: {rb_path}")

    # ── Evaluate each negative source ──
    P(f"\n  {'Source':<16} | {'FPR':>8} | {'FP':>4} | {'TN':>4} | {'Mean':>8} | {'Std':>8}")
    P(f"  {'-'*16}-+-{'-'*8}-+-{'-'*4}-+-{'-'*4}-+-{'-'*8}-+-{'-'*8}")

    per_source: Dict[str, Dict] = {}
    all_fp = 0
    all_tn = 0
    fprs: List[float] = []
    rows: List[Dict] = []
    rows.append({"source": "lsr_positive", "tp": tp, "fn": fn, "n": len(pos_scores)})

    for name, images in negative_sets.items():
        scores = compute_watermark_scores(vae, images, carrier, mu_clean, device=device)
        fp = int((scores > threshold).sum())
        tn = int((scores <= threshold).sum())
        fpr = fp / max(len(scores), 1)

        per_source[name] = {
            "n": len(scores),
            "score_mean": float(np.mean(scores)),
            "score_std": float(np.std(scores)),
            "fp": fp,
            "tn": tn,
            "fpr": float(fpr),
        }
        rows.append({"source": name, "fp": fp, "tn": tn, "n": len(scores)})
        all_fp += fp
        all_tn += tn
        fprs.append(fpr)

        P(f"  {name:<16} | {fpr:>7.2%} | {fp:>4} | {tn:>4} | {float(np.mean(scores)):>8.4f} | {float(np.std(scores)):>8.4f}")

    macro_fpr = float(np.mean(fprs)) if fprs else None
    micro_fpr = float(all_fp / max(all_fp + all_tn, 1))

    elapsed = time.time() - t_start

    P(f"\n{'='*70}")
    P(f"  Open-World FPR Summary")
    P(f"  Threshold:  {threshold:.6f} (99th pct on vanilla SD calibration)")
    P(f"  Positive:   TPR={tpr:.2%} ({tp}/{len(pos_scores)})")
    P(f"  Macro FPR:  {macro_fpr:.2%}" if macro_fpr is not None else "  Macro FPR: N/A")
    P(f"  Micro FPR:  {micro_fpr:.2%}")
    P(f"  Elapsed:    {elapsed:.1f}s ({elapsed/60:.1f}min)")
    P(f"{'='*70}\n")

    payload = {
        "seed": args.seed,
        "run_dir": str(run_dir),
        "elapsed_seconds": elapsed,
        "threshold_protocol": {
            "definition": "99th percentile on held-out vanilla SD negatives",
            "threshold": threshold,
            "n_calibration": args.n_calibration,
        },
        "positive_protocol": {
            "source": "wm_spectral/ (data-level watermarked images)",
            "n": len(pos_scores),
            "tp": tp,
            "fn": fn,
            "tpr": tpr,
        },
        "source_notes": source_notes,
        "per_source": per_source,
        "macro_fpr": macro_fpr,
        "micro_fpr": micro_fpr,
        "combined_confusion": {"tp": tp, "fn": fn, "fp": all_fp, "tn": all_tn},
    }

    with (out_dir / "openworld_fpr_summary.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    with (out_dir / "openworld_confusion_rows.json").open("w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)

    P(f"[DONE] Results saved to {out_dir}")


if __name__ == "__main__":
    main()
