"""
Perceptual-Constrained Radioactive Carrier Pareto Search
========================================================

First-principles goal:

    maximize   radioactive signal after encoding / fine-tuning
    subject to perceptual distortion and semantic drift being small.

This script implements a practical, extensible approximation of the
generalized constrained problem:

    max_v  v^T H_train v
    s.t.   v^T H_perceptual v <= tau, ||v||=1

where:
  - H_train is approximated by the time-weighted gradient covariance used by
    SpectralCarrierOptimizer.
  - H_perceptual is approximated by a diagonal latent sensitivity mask derived
    from image texture/edge energy: smooth salient areas get high penalty,
    textured areas get low penalty.

We evaluate a Pareto grid:
  carriers = random, spectral, perceptual_masked_spectral, multi_carrier
  beta     = 0.5, 1, 2, 3, 5, 7, 10

Metrics:
  - PSNR / LPIPS: pixel and perceptual distortion.
  - direct_signal: mean projection shift in latent space along the carrier.
  - direct_auc / TPR: direct image-level separability before fine-tuning.
  - optional visual montage for best quality and strongest signal settings.

This is a quality-first selection step.  The selected beta/carrier should then
be used in the expensive DWBench/WAVES fine-tuning experiments.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(os.environ.get("RADIO_WORK_DIR", PROJECT_ROOT))
os.environ.update({"TRANSFORMERS_VERBOSITY": "error", "PYTHONUNBUFFERED": "1", "WANDB_DISABLED": "true"})

if __name__ != "__main__":
    raise SystemExit(0)
from multiprocessing import freeze_support; freeze_support()

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from sklearn import metrics as sk_metrics
from torchvision import transforms as T
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from protocol_alignment import load_coco_captions


def P(msg: str) -> None:
    print(msg, flush=True)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _find_model() -> str:
    env_val = os.environ.get("RADIO_MODEL_DIR")
    if env_val and os.path.isdir(env_val) and os.path.isdir(os.path.join(env_val, "vae")):
        return os.path.abspath(env_val)
    for n in ["stable-diffusion-v1-5-main", "stable-diffusion-v1-4", "stable-diffusion-2-1-base"]:
        p = os.path.join(PROJECT_ROOT, "model", n)
        if os.path.isdir(os.path.join(p, "vae")):
            return p
    return "runwayml/stable-diffusion-v1-5"


def load_images(image_dir: str, n: int) -> List[Image.Image]:
    files = sorted([p for p in Path(image_dir).iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}])
    if len(files) < n:
        raise RuntimeError(f"{image_dir} has {len(files)} images, need {n}")
    return [Image.open(p).convert("RGB").resize((512, 512), Image.LANCZOS) for p in files[:n]]


def normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).flatten()
    return v / (np.linalg.norm(v) + 1e-12)


def make_texture_mask(images: List[Image.Image], floor: float = 0.15, gamma: float = 1.5) -> np.ndarray:
    """Build a (1,4,64,64) latent-space mask from image texture/edge energy.

    Smooth areas have low mask values; textured/edge-rich areas have high mask
    values.  This approximates a diagonal perceptual constraint: avoid directions
    that decode into visible changes on smooth semantic regions.
    """
    masks = []
    for img in images:
        gray = np.asarray(img.convert("L").resize((512, 512))).astype(np.float32) / 255.0
        t = torch.from_numpy(gray)[None, None]
        # Sobel gradients.
        kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)[None, None]
        ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)[None, None]
        gx = F.conv2d(t, kx, padding=1)
        gy = F.conv2d(t, ky, padding=1)
        edge = torch.sqrt(gx * gx + gy * gy)
        # Local variance proxy.
        mean = F.avg_pool2d(t, kernel_size=9, stride=1, padding=4)
        mean2 = F.avg_pool2d(t * t, kernel_size=9, stride=1, padding=4)
        var = (mean2 - mean * mean).clamp_min(0).sqrt()
        score = edge + 2.0 * var
        score = F.avg_pool2d(score, kernel_size=8, stride=8).squeeze().numpy()
        score = score - score.min()
        score = score / (score.max() + 1e-8)
        masks.append(score)
    m = np.mean(np.stack(masks, axis=0), axis=0)
    m = floor + (1.0 - floor) * (m ** gamma)
    m4 = np.repeat(m[None, :, :], 4, axis=0)[None, :, :, :]
    return m4.astype(np.float32)


def orthogonalize(vectors: List[np.ndarray]) -> List[np.ndarray]:
    basis: List[np.ndarray] = []
    for v in vectors:
        u = normalize(v)
        for b in basis:
            u = u - float(u @ b) * b
        u = normalize(u)
        basis.append(u)
    return basis


@torch.no_grad()
def encode_latents(vae: Any, images: List[Image.Image], device: str, batch_size: int = 16) -> np.ndarray:
    tf = T.ToTensor()
    outs = []
    for s in range(0, len(images), batch_size):
        batch = images[s:s + batch_size]
        x = torch.stack([tf(img) for img in batch]).to(device=device, dtype=vae.dtype) * 2 - 1
        z = vae.encode(x).latent_dist.mean * vae.config.scaling_factor
        outs.append(z.float().cpu().numpy().reshape(len(batch), -1))
    return np.concatenate(outs, axis=0)


@torch.no_grad()
def watermark_images_custom(
    vae: Any,
    images: List[Image.Image],
    carrier: np.ndarray,
    beta: float,
    device: str,
    latent_mask: np.ndarray | None = None,
    residual_preserve: bool = False,
    batch_size: int = 16,
) -> List[Image.Image]:
    """Watermark images with optional perceptual latent mask.

    carrier is a flat unit vector in scaled latent coordinates.  We match the
    existing LSR convention z_w = z + (beta / scaling_factor) * carrier.
    """
    tf = T.ToTensor()
    sf = vae.config.scaling_factor
    v = normalize(carrier).reshape(1, 4, 64, 64).astype(np.float32)
    if latent_mask is not None:
        v = v * latent_mask.astype(np.float32)
        v = normalize(v).reshape(1, 4, 64, 64).astype(np.float32)
    v_t = torch.from_numpy(v).to(device=device, dtype=vae.dtype)
    out: List[Image.Image] = []
    for s in range(0, len(images), batch_size):
        batch = images[s:s + batch_size]
        x = torch.stack([tf(img) for img in batch]).to(device=device, dtype=vae.dtype) * 2 - 1
        z = vae.encode(x).latent_dist.mean
        z_w = z + (beta / sf) * v_t
        y_w = vae.decode(z_w).sample.clamp(-1, 1)
        if residual_preserve:
            # Directly using Dec(z_w) replaces the original image by a VAE
            # reconstruction, which can be visibly blurry even when beta=0.
            # Residual-preserving injection keeps the original image and adds
            # only the incremental effect caused by the carrier direction:
            #   x_w = x + [Dec(z + delta) - Dec(z)].
            # This isolates the watermark perturbation from VAE reconstruction
            # artifacts and is the right primitive for imperceptibility.
            y_0 = vae.decode(z).sample.clamp(-1, 1)
            y = (x + (y_w - y_0)).clamp(-1, 1)
        else:
            y = y_w
        arr = ((y.permute(0, 2, 3, 1).float().cpu().numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
        out.extend([Image.fromarray(a) for a in arr])
    return out


def psnr(a: Image.Image, b: Image.Image) -> float:
    aa = np.asarray(a).astype(np.float32) / 255.0
    bb = np.asarray(b).astype(np.float32) / 255.0
    mse = float(np.mean((aa - bb) ** 2))
    return 100.0 if mse <= 1e-12 else 10.0 * math.log10(1.0 / mse)


def auc_tpr(pos: np.ndarray, neg: np.ndarray) -> Dict[str, float]:
    y = np.r_[np.ones_like(pos), np.zeros_like(neg)]
    s = np.r_[pos, neg]
    auc = float(sk_metrics.roc_auc_score(y, s))
    fpr, tpr, _ = sk_metrics.roc_curve(y, s)
    def at(alpha: float) -> float:
        ok = np.where(fpr <= alpha)[0]
        return float(tpr[ok[-1]]) if len(ok) else 0.0
    return {"auc": auc, "tpr_at_fpr_001": at(0.01), "tpr_at_fpr_005": at(0.05)}


def make_montage(items: List[Tuple[str, Image.Image]], path: Path) -> None:
    cell = 180
    canvas = Image.new("RGB", (cell * len(items), cell + 34), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (label, img) in enumerate(items):
        canvas.paste(img.resize((cell, cell), Image.LANCZOS), (i * cell, 0))
        draw.text((i * cell + 4, cell + 8), label[:24], fill=(0, 0, 0))
    canvas.save(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--caption-file", required=True)
    parser.add_argument("--n-images", type=int, default=80)
    parser.add_argument("--n-carriers", type=int, default=4)
    parser.add_argument("--betas", nargs="+", type=float, default=[0.5, 1, 2, 3, 5, 7, 10])
    parser.add_argument("--seed", type=int, default=2025)
    args = parser.parse_args()

    seed_all(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    work = Path(os.environ.get("RADIO_WORK_DIR", PROJECT_ROOT))
    run = work / "results" / "perceptual_carrier_pareto" / args.dataset_name / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run.mkdir(parents=True, exist_ok=True)
    (run / "visuals").mkdir(exist_ok=True)

    from diffusers import DDIMScheduler, StableDiffusionPipeline
    from radioactive.core.spectral_carrier import SpectralCarrierOptimizer

    model_dir = _find_model()
    pipe = StableDiffusionPipeline.from_pretrained(model_dir, torch_dtype=torch.float16, safety_checker=None).to(device)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)

    images = load_images(args.image_dir, args.n_images)
    prompts = load_coco_captions(args.caption_file)
    random.Random(args.seed).shuffle(prompts)
    carrier_prompts = [prompts[i % len(prompts)] for i in range(256)]

    P("[carrier] computing spectral carriers")
    sco = SpectralCarrierOptimizer(n_power_iter=30, n_samples=80, seed=args.seed, t_low=20, t_high=500)
    spectral, spec_stats = sco.compute_optimal_carrier(pipe, carrier_prompts, device=device, n_carriers=args.n_carriers)
    mask = make_texture_mask(images)
    rng = np.random.RandomState(args.seed)
    random_carrier = normalize(rng.randn(4 * 64 * 64))

    carriers: Dict[str, Tuple[np.ndarray, np.ndarray | None, bool]] = {
        "random": (random_carrier, None, False),
        "spectral": (normalize(spectral[0]), None, False),
        "perceptual_masked_spectral": (normalize(spectral[0]), mask, False),
        "residual_spectral": (normalize(spectral[0]), None, True),
        "residual_masked_spectral": (normalize(spectral[0]), mask, True),
    }
    if len(spectral) > 1:
        multi = normalize(np.sum([normalize(spectral[i]) for i in range(min(args.n_carriers, len(spectral)))], axis=0))
        carriers["multi_spectral_sum"] = (multi, None, False)
        multi_m = normalize(np.sum([normalize(spectral[i]) for i in range(min(args.n_carriers, len(spectral)))], axis=0))
        carriers["multi_masked_sum"] = (multi_m, mask, False)
        carriers["residual_multi_masked_sum"] = (multi_m, mask, True)

    clean_lat = encode_latents(pipe.vae, images, device=device)
    rows: List[Dict[str, Any]] = []
    lpips_fn = None
    try:
        import lpips
        lpips_fn = lpips.LPIPS(net="alex").to(device)
        tf_lp = T.Compose([T.Resize(256), T.CenterCrop(256), T.ToTensor()])
    except Exception as ex:
        P(f"[warn] LPIPS unavailable: {ex}")
        tf_lp = None

    for cname, (carrier, cmask, residual_preserve) in carriers.items():
        c_eff = normalize(carrier.reshape(1, 4, 64, 64) * cmask).flatten() if cmask is not None else normalize(carrier)
        clean_scores = (clean_lat - clean_lat.mean(axis=0, keepdims=True)) @ c_eff
        for beta in args.betas:
            P(f"[eval] carrier={cname} beta={beta}")
            wm = watermark_images_custom(
                pipe.vae,
                images,
                c_eff,
                beta=beta,
                device=device,
                latent_mask=None,
                residual_preserve=residual_preserve,
            )
            wm_lat = encode_latents(pipe.vae, wm, device=device)
            wm_scores = (wm_lat - clean_lat.mean(axis=0, keepdims=True)) @ c_eff
            psnrs = [psnr(a, b) for a, b in zip(images, wm)]
            lp_vals = []
            if lpips_fn is not None and tf_lp is not None:
                with torch.no_grad():
                    for a, b in zip(images[: min(40, len(images))], wm[: min(40, len(wm))]):
                        xa = tf_lp(a).unsqueeze(0).to(device) * 2 - 1
                        xb = tf_lp(b).unsqueeze(0).to(device) * 2 - 1
                        lp_vals.append(float(lpips_fn(xa, xb).item()))
            roc = auc_tpr(wm_scores, clean_scores)
            row = {
                "dataset": args.dataset_name,
                "carrier": cname,
                "beta": beta,
                "psnr_mean": float(np.mean(psnrs)),
                "psnr_std": float(np.std(psnrs)),
                "lpips_mean": float(np.mean(lp_vals)) if lp_vals else -1.0,
                "direct_signal_mean": float(np.mean(wm_scores) - np.mean(clean_scores)),
                "direct_auc": roc["auc"],
                "direct_tpr_at_1pct": roc["tpr_at_fpr_001"],
                "direct_tpr_at_5pct": roc["tpr_at_fpr_005"],
                "passes_quality_gate": bool(np.mean(psnrs) >= 35.0 and (not lp_vals or np.mean(lp_vals) <= 0.01)),
            }
            rows.append(row)
            if beta in {1, 2, 3, 5, 10} and cname in {"spectral", "perceptual_masked_spectral", "multi_masked_sum"}:
                make_montage(
                    [("clean", images[0]), (f"{cname} beta={beta}", wm[0])],
                    run / "visuals" / f"{cname}_beta{str(beta).replace('.', '_')}.png",
                )

    csv_path = run / "pareto_results.csv"
    keys = list(rows[0].keys()) if rows else []
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)

    with (run / "run_manifest.json").open("w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "spectral_stats": spec_stats}, f, indent=2, default=str)

    # Pareto plot.
    if rows:
        fig, ax = plt.subplots(figsize=(9, 6))
        for cname in sorted(set(r["carrier"] for r in rows)):
            sub = [r for r in rows if r["carrier"] == cname]
            ax.plot([r["psnr_mean"] for r in sub], [r["direct_auc"] for r in sub], marker="o", label=cname)
            for r in sub:
                ax.text(r["psnr_mean"], r["direct_auc"], str(r["beta"]), fontsize=7)
        ax.axvline(35, color="green", linestyle="--", alpha=0.5, label="PSNR=35dB")
        ax.axhline(0.5, color="red", linestyle="--", alpha=0.4)
        ax.set_xlabel("PSNR clean vs watermarked (higher is better)")
        ax.set_ylabel("Direct latent detection AUC")
        ax.set_title(f"Perceptual carrier Pareto search ({args.dataset_name})")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(run / "pareto_psnr_auc.png", dpi=200)
        plt.close(fig)

    P(f"[DONE] Pareto results -> {run}")


if __name__ == "__main__":
    main()
