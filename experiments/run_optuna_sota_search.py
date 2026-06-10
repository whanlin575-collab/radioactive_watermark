"""Constrained Optuna search for the final provenance protocol.

This is a cheap proxy stage: it searches carrier / beta / detector choices under
image-quality constraints before spending GPU days on full fine-tuning.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(os.environ.get("RADIO_WORK_DIR", PROJECT_ROOT))

try:
    from experiments.autodl_runtime import configure_runtime
except Exception:  # pragma: no cover
    from autodl_runtime import configure_runtime  # type: ignore

configure_runtime(os.environ.get("RADIO_WORK_DIR"))

import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T

try:
    import optuna
except Exception as exc:  # pragma: no cover
    raise SystemExit("Optuna is required. Install with: pip install optuna") from exc

from protocol_alignment import load_coco_captions
from experiments.carrier_protocol import build_protocol_carrier, normalize
from experiments.provenance_metrics import bootstrap_detector, roc_auc_tpr, whiten_scores


def load_images(image_dir: str, n: int) -> List[Image.Image]:
    files = sorted([p for p in Path(image_dir).iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}])
    if len(files) < n:
        raise RuntimeError(f"{image_dir} has {len(files)} images, need {n}")
    return [Image.open(p).convert("RGB").resize((512, 512), Image.LANCZOS) for p in files[:n]]


@torch.no_grad()
def encode_latents(vae: Any, images: List[Image.Image], device: str, batch_size: int = 16) -> np.ndarray:
    tf = T.ToTensor()
    outs = []
    for start in range(0, len(images), batch_size):
        batch = images[start:start + batch_size]
        x = torch.stack([tf(img) for img in batch]).to(device=device, dtype=vae.dtype) * 2 - 1
        z = vae.encode(x).latent_dist.mean * vae.config.scaling_factor
        outs.append(z.float().cpu().numpy().reshape(len(batch), -1))
    return np.concatenate(outs, axis=0)


@torch.no_grad()
def watermark_images(vae: Any, images: List[Image.Image], carrier: np.ndarray, beta: float, device: str) -> List[Image.Image]:
    tf = T.ToTensor()
    sf = vae.config.scaling_factor
    v = torch.from_numpy(normalize(carrier).reshape(1, 4, 64, 64)).to(device=device, dtype=vae.dtype)
    out: List[Image.Image] = []
    for start in range(0, len(images), 16):
        batch = images[start:start + 16]
        x = torch.stack([tf(img) for img in batch]).to(device=device, dtype=vae.dtype) * 2 - 1
        z = vae.encode(x).latent_dist.mean
        y0 = vae.decode(z).sample.clamp(-1, 1)
        yw = vae.decode(z + (beta / sf) * v).sample.clamp(-1, 1)
        y = (x + (yw - y0)).clamp(-1, 1)
        arr = ((y.permute(0, 2, 3, 1).float().cpu().numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
        out.extend([Image.fromarray(a) for a in arr])
    return out


def psnr(a: Image.Image, b: Image.Image) -> float:
    aa = np.asarray(a).astype(np.float32) / 255.0
    bb = np.asarray(b).astype(np.float32) / 255.0
    mse = float(np.mean((aa - bb) ** 2))
    return 100.0 if mse <= 1e-12 else 10.0 * math.log10(1.0 / mse)


def compute_lpips(images_a: List[Image.Image], images_b: List[Image.Image], device: str) -> float:
    try:
        import lpips
    except Exception:
        return -1.0
    model = lpips.LPIPS(net="alex").to(device)
    tf = T.Compose([T.Resize(256), T.CenterCrop(256), T.ToTensor()])
    vals = []
    with torch.no_grad():
        for a, b in zip(images_a, images_b):
            xa = tf(a).unsqueeze(0).to(device) * 2 - 1
            xb = tf(b).unsqueeze(0).to(device) * 2 - 1
            vals.append(float(model(xa, xb).item()))
    del model
    return float(np.mean(vals)) if vals else -1.0


def find_model() -> str:
    env_val = os.environ.get("RADIO_MODEL_DIR")
    if env_val and os.path.isdir(os.path.join(env_val, "vae")):
        return os.path.abspath(env_val)
    for name in ["stable-diffusion-v1-5-main", "stable-diffusion-v1-4", "stable-diffusion-2-1-base"]:
        p = Path(PROJECT_ROOT) / "model" / name
        if (p / "vae").is_dir():
            return str(p)
    return "runwayml/stable-diffusion-v1-5"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--caption-file", required=True)
    parser.add_argument("--n-images", type=int, default=80)
    parser.add_argument("--n-trials", type=int, default=30)
    parser.add_argument("--timeout", type=int, default=None)
    parser.add_argument("--psnr-min", type=float, default=35.0)
    parser.add_argument("--lpips-max", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=2025)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    work = Path(os.environ["RADIO_WORK_DIR"])
    run = work / "results" / "optuna_sota_search" / args.dataset_name / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run.mkdir(parents=True, exist_ok=True)

    from diffusers import DDIMScheduler, StableDiffusionPipeline

    pipe = StableDiffusionPipeline.from_pretrained(find_model(), torch_dtype=torch.float16, safety_checker=None).to(device)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)

    images = load_images(args.image_dir, args.n_images)
    prompts = load_coco_captions(args.caption_file)
    random.Random(args.seed).shuffle(prompts)
    carrier_prompts = [prompts[i % len(prompts)] for i in range(256)]
    clean_lat = encode_latents(pipe.vae, images, device=device)
    clean_mu = clean_lat.mean(axis=0, keepdims=True)
    rows: List[Dict[str, Any]] = []

    def objective(trial: optuna.Trial) -> float:
        carrier_type = trial.suggest_categorical(
            "carrier_type",
            ["spectral", "residual_masked_spectral", "multi_spectral_sum", "residual_multi_masked_sum"],
        )
        n_carriers = trial.suggest_int("n_carriers", 1, 4)
        beta = trial.suggest_float("beta", 3.0, 8.0, step=0.5)
        detector = trial.suggest_categorical("detector", ["mean", "top20", "mixture"])
        n_query = trial.suggest_categorical("n_query", [50, 100, 200])
        radio_delta = trial.suggest_float("radio_delta", 4.0, 8.0, step=1.0)
        clean_leak_lambda = trial.suggest_float("clean_leak_lambda", 0.0, 0.2, step=0.05)
        mnt_weighting = trial.suggest_categorical("mnt_weighting", ["none", "sqrt_inverse_wr", "inverse_wr"])

        carrier, stats = build_protocol_carrier(
            pipe, carrier_prompts, images, device=device,
            carrier_type=carrier_type, n_carriers=n_carriers, seed=args.seed + trial.number,
        )
        wm = watermark_images(pipe.vae, images, carrier, beta, device=device)
        psnr_mean = float(np.mean([psnr(a, b) for a, b in zip(images, wm)]))
        lpips_mean = compute_lpips(images[: min(24, len(images))], wm[: min(24, len(wm))], device=device)
        if psnr_mean < args.psnr_min or (lpips_mean >= 0 and lpips_mean > args.lpips_max):
            raise optuna.TrialPruned(f"quality gate failed: PSNR={psnr_mean:.2f}, LPIPS={lpips_mean:.4f}")

        wm_lat = encode_latents(pipe.vae, wm, device=device)
        c = normalize(carrier)
        pos_scores = (wm_lat - clean_mu) @ c
        neg_scores = (clean_lat - clean_mu) @ c
        pos_w = whiten_scores(pos_scores, neg_scores)
        neg_w = whiten_scores(neg_scores, neg_scores)
        image_metrics = roc_auc_tpr(pos_w, neg_w)
        model_metrics = bootstrap_detector(
            pos_w, neg_w, n_query=n_query, boot=300, detector=detector,
            rng=np.random.default_rng(args.seed + 17 * trial.number),
        ).to_dict()
        score = min(
            float(model_metrics["tpr_at_fpr_001"]),
            float(model_metrics["tpr_at_fpr_005"]),
            max(0.0, (float(model_metrics["auc"]) - 0.5) / 0.5),
        )
        row = {
            "trial": trial.number,
            "dataset": args.dataset_name,
            "score": score,
            "psnr_mean": psnr_mean,
            "lpips_mean": lpips_mean,
            "image_auc": image_metrics["auc"],
            "image_tpr1": image_metrics["tpr_at_fpr_001"],
            "image_tpr5": image_metrics["tpr_at_fpr_005"],
            "model_auc": model_metrics["auc"],
            "model_tpr1": model_metrics["tpr_at_fpr_001"],
            "model_tpr5": model_metrics["tpr_at_fpr_005"],
            "carrier_type": carrier_type,
            "n_carriers": n_carriers,
            "beta": beta,
            "detector": detector,
            "n_query": n_query,
            "radio_delta": radio_delta,
            "clean_leak_lambda": clean_leak_lambda,
            "mnt_weighting": mnt_weighting,
            "carrier_stats": json.dumps(stats, default=str),
        }
        rows.append(row)
        trial.set_user_attr("row", row)
        return score

    sampler = optuna.samplers.TPESampler(seed=args.seed, multivariate=True)
    pruner = optuna.pruners.MedianPruner(n_warmup_steps=5)
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)
    study.optimize(objective, n_trials=args.n_trials, timeout=args.timeout, gc_after_trial=True)

    csv_path = run / "trials.csv"
    if rows:
        with csv_path.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    best = study.best_trial.user_attrs.get("row", {}) if study.best_trial else {}
    (run / "best_protocol.json").write_text(json.dumps({
        "best_value": study.best_value if study.best_trial else None,
        "best_params": study.best_params if study.best_trial else {},
        "best_row": best,
        "quality_gate": {"psnr_min": args.psnr_min, "lpips_max": args.lpips_max},
    }, indent=2, default=str))
    print(f"[DONE] Optuna search -> {run}")


if __name__ == "__main__":
    main()
