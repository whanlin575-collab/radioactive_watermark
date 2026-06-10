"""
Image Quality Metrics for Radioactive Watermarks
=================================================

Computes FID, LPIPS, and CLIP-score on generated / watermarked image sets.

Usage:
  python run_quality_metrics.py                          # auto-detect results
  python run_quality_metrics.py --wm-dir path/wm --clean-dir path/clean
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(os.environ.get("RADIO_WORK_DIR", PROJECT_ROOT))
os.environ.update({"TRANSFORMERS_VERBOSITY": "error", "PYTHONUNBUFFERED": "1"})

import numpy as np
import torch
from PIL import Image

def P(m): print(m, flush=True)
def safe_gc():
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()


# ════════════════════════════════════════════════════════════════════
#  Metric implementations
# ════════════════════════════════════════════════════════════════════

def compute_psnr(imgs_a: List[Image.Image], imgs_b: List[Image.Image]) -> Dict[str, float]:
    vals = []
    for a, b in zip(imgs_a, imgs_b):
        a_np = np.array(a.resize((512, 512))).astype(np.float32) / 255.0
        b_np = np.array(b.resize((512, 512))).astype(np.float32) / 255.0
        mse = np.mean((a_np - b_np) ** 2)
        vals.append(10 * np.log10(1.0 / max(mse, 1e-10)))
    return {"psnr_mean": float(np.mean(vals)), "psnr_std": float(np.std(vals)), "psnr_n": len(vals)}


def compute_lpips(imgs_a: List[Image.Image], imgs_b: List[Image.Image],
                  device: str = "cuda") -> Dict[str, float]:
    import lpips as lpips_lib
    from torchvision import transforms as T
    loss_fn = lpips_lib.LPIPS(net='alex').to(device)
    tf = T.Compose([T.Resize(256), T.CenterCrop(256), T.ToTensor()])
    vals = []
    for a, b in zip(imgs_a, imgs_b):
        t1 = tf(a).unsqueeze(0).to(device) * 2 - 1
        t2 = tf(b).unsqueeze(0).to(device) * 2 - 1
        with torch.no_grad():
            vals.append(loss_fn(t1, t2).item())
    del loss_fn; safe_gc()
    return {"lpips_mean": float(np.mean(vals)), "lpips_std": float(np.std(vals)), "lpips_n": len(vals)}


def compute_fid(dir_a: str, dir_b: str, device: str = "cuda") -> Dict[str, float]:
    """Compute FID between two image directories using clean-fid."""
    try:
        from cleanfid import fid as cleanfid
        score = cleanfid.compute_fid(dir_a, dir_b, device=torch.device(device),
                                     num_workers=0)
        return {"fid": float(score)}
    except ImportError:
        pass
    try:
        from torchmetrics.image.fid import FrechetInceptionDistance
        from torchvision import transforms as T
        fid_metric = FrechetInceptionDistance(feature=2048, normalize=True).to(device)
        tf = T.Compose([T.Resize((299, 299)), T.ToTensor()])

        exts = {".png", ".jpg", ".jpeg", ".webp"}
        for d, is_real in [(dir_a, True), (dir_b, False)]:
            files = sorted([os.path.join(d, f) for f in os.listdir(d)
                          if os.path.splitext(f)[1].lower() in exts])
            batch = []
            for fp in files:
                img = Image.open(fp).convert("RGB")
                batch.append(tf(img))
                if len(batch) >= 32:
                    t = torch.stack(batch).to(device)
                    fid_metric.update(t, real=is_real)
                    batch = []
            if batch:
                t = torch.stack(batch).to(device)
                fid_metric.update(t, real=is_real)

        score = fid_metric.compute().item()
        del fid_metric; safe_gc()
        return {"fid": float(score)}
    except Exception as e:
        P(f"  [WARN] FID computation failed: {e}")
        return {"fid": -1.0, "fid_error": str(e)}


def compute_clip_score(images: List[Image.Image], prompts: List[str],
                       device: str = "cuda") -> Dict[str, float]:
    """Compute CLIP similarity between images and their prompts."""
    try:
        from transformers import CLIPModel, CLIPProcessor
        model_name = "openai/clip-vit-large-patch14"
        model = CLIPModel.from_pretrained(model_name).to(device)
        processor = CLIPProcessor.from_pretrained(model_name)
        model.eval()

        scores = []
        batch_size = 8
        for i in range(0, min(len(images), len(prompts)), batch_size):
            batch_imgs = images[i:i+batch_size]
            batch_prompts = prompts[i:i+batch_size]
            inputs = processor(text=batch_prompts, images=batch_imgs,
                             return_tensors="pt", padding=True, truncation=True)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = model(**inputs)
                logits = outputs.logits_per_image.diag().cpu().numpy()
                scores.extend(logits.tolist())

        del model, processor; safe_gc()
        return {"clip_score_mean": float(np.mean(scores)),
                "clip_score_std": float(np.std(scores)),
                "clip_score_n": len(scores)}
    except Exception as e:
        P(f"  [WARN] CLIP score failed: {e}")
        return {"clip_score_mean": -1.0, "clip_score_error": str(e)}


# ════════════════════════════════════════════════════════════════════
#  Main
# ════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Quality metrics for radioactive watermarks")
    parser.add_argument("--wm-dir", default=None, help="Directory with watermarked images")
    parser.add_argument("--clean-dir", default=None, help="Directory with clean base images")
    parser.add_argument("--gen-dir", default=None, help="Directory with generated images (for FID)")
    parser.add_argument("--gen-clean-dir", default=None, help="Directory with clean generated images (FID reference)")
    parser.add_argument("--prompts-file", default=None, help="JSON file with prompts for CLIP score")
    parser.add_argument("--output", default=None, help="Output JSON path")
    parser.add_argument("--auto-detect", action="store_true",
                        help="Auto-detect directories from latest LSR run")
    parser.add_argument("--caption-file", default=os.environ.get("ALIGN_CAPTION_FILE"))
    parser.add_argument("--seed", type=int, default=2025)
    args = parser.parse_args()

    results: Dict[str, Any] = {"timestamp": datetime.now().isoformat(), "metrics": {}}

    # Auto-detect from LSR results
    if args.auto_detect or (args.wm_dir is None and args.clean_dir is None):
        P("[Auto-detect] Searching for latest LSR run results...")
        lsr_dir = Path("results/lsr")
        if lsr_dir.exists():
            runs = sorted([d for d in lsr_dir.iterdir() if d.is_dir()])
            if runs:
                latest = runs[-1]
                P(f"  Found: {latest}")
                if (latest / "wm_spectral").exists():
                    args.wm_dir = str(latest / "wm_spectral")
                if (latest / "clean_base").exists():
                    args.clean_dir = str(latest / "clean_base")

        waves_dir = Path("results/waves_robustness")
        if waves_dir.exists():
            runs = sorted([d for d in waves_dir.iterdir() if d.is_dir()])
            if runs:
                latest = runs[-1]
                if (latest / "wm_spectral").exists() and args.wm_dir is None:
                    args.wm_dir = str(latest / "wm_spectral")
                if (latest / "clean_base").exists() and args.clean_dir is None:
                    args.clean_dir = str(latest / "clean_base")

    def load_imgs(d):
        exts = {".png", ".jpg", ".jpeg"}
        return [Image.open(os.path.join(d, f)).convert("RGB")
                for f in sorted(os.listdir(d)) if os.path.splitext(f)[1].lower() in exts]

    # PSNR + LPIPS (watermarked vs clean)
    if args.wm_dir and args.clean_dir:
        P(f"\n[PSNR] {args.wm_dir} vs {args.clean_dir}")
        wm_imgs = load_imgs(args.wm_dir)
        cl_imgs = load_imgs(args.clean_dir)
        n = min(len(wm_imgs), len(cl_imgs))
        P(f"  Comparing {n} image pairs")
        psnr = compute_psnr(wm_imgs[:n], cl_imgs[:n])
        results["metrics"]["psnr"] = psnr
        P(f"  PSNR = {psnr['psnr_mean']:.2f} ± {psnr['psnr_std']:.2f} dB")

        P(f"\n[LPIPS] {args.wm_dir} vs {args.clean_dir}")
        lpips_r = compute_lpips(wm_imgs[:n], cl_imgs[:n])
        results["metrics"]["lpips"] = lpips_r
        P(f"  LPIPS = {lpips_r['lpips_mean']:.4f} ± {lpips_r['lpips_std']:.4f}")
    else:
        P("[SKIP] No wm-dir / clean-dir for PSNR/LPIPS")

    # FID (watermarked vs clean)
    if args.wm_dir and args.clean_dir:
        P(f"\n[FID] {args.wm_dir} vs {args.clean_dir}")
        fid_r = compute_fid(args.wm_dir, args.clean_dir)
        results["metrics"]["fid_wm_vs_clean"] = fid_r
        P(f"  FID = {fid_r['fid']:.2f}")

    # FID (generated vs clean generated)
    if args.gen_dir and args.gen_clean_dir:
        P(f"\n[FID gen] {args.gen_dir} vs {args.gen_clean_dir}")
        fid_gen = compute_fid(args.gen_dir, args.gen_clean_dir)
        results["metrics"]["fid_gen"] = fid_gen
        P(f"  FID (gen) = {fid_gen['fid']:.2f}")

    # CLIP score
    if args.wm_dir and args.caption_file:
        P(f"\n[CLIP-score] on watermarked images")
        from protocol_alignment import sample_prompt_splits
        splits = sample_prompt_splits(args.caption_file, seed=args.seed,
                                     train_count=200, eval_count=50, clean_count=50)
        wm_imgs = load_imgs(args.wm_dir)
        n = min(len(wm_imgs), len(splits.train))
        clip_r = compute_clip_score(wm_imgs[:n], splits.train[:n])
        results["metrics"]["clip_score_wm"] = clip_r
        P(f"  CLIP score = {clip_r['clip_score_mean']:.4f}")

    # Save
    out_path = args.output or os.path.join(os.getcwd(), "results", "quality_metrics",
                                           f"quality_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    P(f"\n[DONE] Quality metrics saved to {out_path}")
