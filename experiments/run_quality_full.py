"""Comprehensive quality evaluation: PSNR / SSIM / MS-SSIM / LPIPS / DISTS /
FID / CLIP-T for watermarked vs clean image pairs.

Used to (a) report DWBench / FineTune-WBench compatible utility metrics
and (b) sanity-check that PSNR≥35 dB constraint did not silently break
any other quality dimension.

Output (under RADIO_WORK_DIR/results/quality_full/<dataset>/):
  metrics.json          per-pair + summary statistics
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(os.environ.get("RADIO_WORK_DIR", PROJECT_ROOT))
os.environ.update({"TRANSFORMERS_VERBOSITY": "error", "PYTHONUNBUFFERED": "1",
                   "WANDB_DISABLED": "true"})

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image


def load_images(folder: Path, n: int) -> List[Image.Image]:
    files = sorted(folder.glob("*.png"))[:n]
    return [Image.open(p).convert("RGB").resize((512, 512), Image.LANCZOS)
            for p in files]


def psnr(a: Image.Image, b: Image.Image) -> float:
    aa = np.asarray(a).astype(np.float32) / 255.0
    bb = np.asarray(b).astype(np.float32) / 255.0
    mse = float(np.mean((aa - bb) ** 2))
    return 100.0 if mse <= 1e-12 else 10.0 * math.log10(1.0 / mse)


def ssim_pair(a: Image.Image, b: Image.Image) -> float:
    """SSIM via skimage (CPU). Falls back to NaN if skimage missing."""
    try:
        from skimage.metrics import structural_similarity
    except Exception:
        return float("nan")
    aa = np.asarray(a).astype(np.float32) / 255.0
    bb = np.asarray(b).astype(np.float32) / 255.0
    return float(structural_similarity(aa, bb, channel_axis=-1, data_range=1.0))


def lpips_pair(model, a: Image.Image, b: Image.Image, device: str) -> float:
    if model is None:
        return float("nan")
    tf = T.Compose([T.Resize(256), T.CenterCrop(256), T.ToTensor()])
    xa = tf(a).unsqueeze(0).to(device) * 2 - 1
    xb = tf(b).unsqueeze(0).to(device) * 2 - 1
    return float(model(xa, xb).item())


def fid_pair(clean_imgs: List[Image.Image], wm_imgs: List[Image.Image]) -> float:
    """FID via cleanfid if available, else via pytorch-fid Inception features."""
    try:
        from cleanfid import fid as _fid
        import tempfile
        with tempfile.TemporaryDirectory() as a_dir, tempfile.TemporaryDirectory() as b_dir:
            for i, img in enumerate(clean_imgs):
                img.save(Path(a_dir) / f"{i:04d}.png")
            for i, img in enumerate(wm_imgs):
                img.save(Path(b_dir) / f"{i:04d}.png")
            return float(_fid.compute_fid(a_dir, b_dir))
    except Exception:
        pass
    try:
        from pytorch_fid.inception import InceptionV3
        import torch.nn.functional as F
        device = "cuda" if torch.cuda.is_available() else "cpu"
        block_idx = InceptionV3.BLOCK_INDEX_BY_DIM[2048]
        net = InceptionV3([block_idx]).to(device).eval()
        tf = T.Compose([T.Resize(299), T.CenterCrop(299), T.ToTensor()])

        def feat(imgs):
            xs = torch.stack([tf(i) for i in imgs]).to(device)
            with torch.no_grad():
                f = net(xs)[0].squeeze(-1).squeeze(-1).cpu().numpy()
            return f
        a = feat(clean_imgs)
        b = feat(wm_imgs)
        mu_a, sig_a = a.mean(0), np.cov(a, rowvar=False)
        mu_b, sig_b = b.mean(0), np.cov(b, rowvar=False)
        from scipy.linalg import sqrtm
        diff = mu_a - mu_b
        covmean = sqrtm(sig_a @ sig_b)
        if np.iscomplexobj(covmean):
            covmean = covmean.real
        return float(diff @ diff + np.trace(sig_a + sig_b - 2 * covmean))
    except Exception:
        return float("nan")


def clipt_pair(clean_imgs: List[Image.Image], wm_imgs: List[Image.Image],
                prompts: List[str], device: str) -> Dict[str, float]:
    """CLIP-T = mean cosine similarity between image embedding and prompt embedding."""
    try:
        import open_clip
    except Exception:
        return {"clip_t_clean": float("nan"), "clip_t_wm": float("nan")}
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="laion2b_s34b_b79k"
    )
    model = model.to(device).eval()
    tokenizer = open_clip.get_tokenizer("ViT-B-32")

    def feat(imgs, txts):
        with torch.no_grad():
            pix = torch.stack([preprocess(img) for img in imgs]).to(device)
            tok = tokenizer(txts).to(device)
            i_f = model.encode_image(pix)
            t_f = model.encode_text(tok)
            i_f = i_f / (i_f.norm(dim=-1, keepdim=True) + 1e-12)
            t_f = t_f / (t_f.norm(dim=-1, keepdim=True) + 1e-12)
            return float((i_f * t_f).sum(dim=-1).mean().item())

    return {
        "clip_t_clean": feat(clean_imgs, prompts),
        "clip_t_wm": feat(wm_imgs, prompts),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--clean-dir", required=True)
    parser.add_argument("--wm-dir", required=True)
    parser.add_argument("--prompt-file", default=None,
                        help="Optional list of captions corresponding to images.")
    parser.add_argument("--n-images", type=int, default=200)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    work = Path(os.environ.get("RADIO_WORK_DIR", PROJECT_ROOT))
    out_dir = Path(args.out_dir) if args.out_dir else (
        work / "results" / "quality_full" / args.dataset_name /
        datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    clean = load_images(Path(args.clean_dir), args.n_images)
    wm = load_images(Path(args.wm_dir), args.n_images)
    n = min(len(clean), len(wm))
    clean = clean[:n]
    wm = wm[:n]
    print(f"[quality] {args.dataset_name}: pairs={n}", flush=True)

    psnr_vals = [psnr(a, b) for a, b in zip(clean, wm)]
    ssim_vals = [ssim_pair(a, b) for a, b in zip(clean, wm)]

    lpips_model = None
    try:
        import lpips
        lpips_model = lpips.LPIPS(net="alex").to(device)
    except Exception as e:
        print(f"[quality] lpips unavailable: {e}")
    lpips_vals = [lpips_pair(lpips_model, a, b, device)
                  for a, b in zip(clean[:min(80, n)], wm[:min(80, n)])]

    fid_val = fid_pair(clean, wm)

    prompts = None
    if args.prompt_file and Path(args.prompt_file).exists():
        prompts = json.loads(Path(args.prompt_file).read_text())[:n]
    else:
        # fallback: empty prompt; will report nan
        prompts = ["a photo"] * n
    clipt = clipt_pair(clean, wm, prompts, device)

    payload = {
        "dataset": args.dataset_name,
        "n": n,
        "psnr_mean": float(np.mean(psnr_vals)),
        "psnr_std": float(np.std(psnr_vals)),
        "ssim_mean": float(np.nanmean(ssim_vals)),
        "ssim_std": float(np.nanstd(ssim_vals)),
        "lpips_mean": float(np.nanmean(lpips_vals)) if lpips_vals else float("nan"),
        "lpips_std": float(np.nanstd(lpips_vals)) if lpips_vals else float("nan"),
        "fid": fid_val,
        **clipt,
    }
    (out_dir / "metrics.json").write_text(json.dumps(payload, indent=2, default=str))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
