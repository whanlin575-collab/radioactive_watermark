"""Open-world FPR with multiple unrelated suspect LoRAs.

For each fixed protocol asset (carrier, mu_clean) we:
  1. Calibrate threshold at 1% / 5% FPR on the asset's clean_pool.
  2. Score every unrelated LoRA's generated images. Each unrelated LoRA
     simulates "another user fine-tunes SD on their own clean data, never
     touched our carrier"; the auditor's detector should report FPR ≤ alpha.
  3. Optionally include WAVES-attacked clean outputs as extra hard negatives.

Output: ``final_table_picture/opening_snapshot/tables/table_16_openworld_lora_fpr.csv``.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from PIL import Image

import os
import sys
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(os.environ.get("RADIO_WORK_DIR", PROJECT_ROOT))

from radioactive.core.radioactivity_detector import compute_watermark_scores
from experiments.provenance_metrics import roc_auc_tpr


WORKSPACE = Path("/root/autodl-tmp")
RUNS = WORKSPACE / "runs"
TABLES = WORKSPACE / "final_table_picture" / "opening_snapshot" / "tables"
TABLES.mkdir(parents=True, exist_ok=True)


def find_model() -> str:
    env_val = os.environ.get("RADIO_MODEL_DIR")
    if env_val and os.path.isdir(env_val) and os.path.isdir(os.path.join(env_val, "vae")):
        return os.path.abspath(env_val)
    for n in ["stable-diffusion-v1-5-main", "stable-diffusion-v1-4", "stable-diffusion-2-1-base"]:
        p = os.path.join(PROJECT_ROOT, "model", n)
        if os.path.isdir(os.path.join(p, "vae")):
            return p
    return "runwayml/stable-diffusion-v1-5"


def load_pool(folder: Path, n: int) -> List[Image.Image]:
    files = sorted(folder.glob("*.png"))[:n]
    return [Image.open(p).convert("RGB") for p in files]


def latest_run(parent: Path) -> Path | None:
    if not parent.is_dir():
        return None
    cands = [p for p in parent.iterdir() if p.is_dir() and p.name[:4].isdigit()]
    if not cands:
        return None
    return max(cands, key=lambda p: p.name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--asset-roots", nargs="+",
                        default=[str(RUNS / "lowwr_bisect_v1-5/assets")])
    parser.add_argument("--unrelated-root",
                        default=str(RUNS / "lowwr_bisect_v1-5/results/unrelated_loras"),
                        help="Directory containing <ds>_lora<k>_*/gens subfolders")
    parser.add_argument("--positive-runs", nargs="*",
                        default=[
                            str(RUNS / "final_protocol_v1-5/results/dwbench_audit"),
                        ])
    parser.add_argument("--datasets", nargs="+",
                        default=["celeba", "pokemon", "wikiart"])
    parser.add_argument("--n-images", type=int, default=100)
    parser.add_argument("--alpha-list", nargs="+", type=float, default=[0.01, 0.05])
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    from diffusers import AutoencoderKL
    vae = AutoencoderKL.from_pretrained(find_model(), subfolder="vae").to(device).eval()

    rows: List[Dict[str, Any]] = []
    for asset_root in args.asset_roots:
        for ds in args.datasets:
            asset_dir = Path(asset_root) / ds
            if not asset_dir.is_dir():
                print(f"[skip] {asset_dir} missing")
                continue
            carrier = np.load(asset_dir / "spectral_carrier.npz")["v"].astype(np.float64)
            mu_clean = np.load(asset_dir / "latent_carrier.npz")["mu_clean"].astype(np.float64)
            clean_pool = load_pool(asset_dir / "clean_pool", args.n_images)
            if not clean_pool:
                print(f"[skip] {asset_dir}/clean_pool is empty")
                continue

            print(f"[asset] {ds}: clean_pool={len(clean_pool)} -> threshold calibration",
                  flush=True)
            cal_scores = compute_watermark_scores(vae, clean_pool, carrier, mu_clean,
                                                    device=device)
            thresholds = {a: float(np.quantile(cal_scores, 1.0 - a, method="higher"))
                          for a in args.alpha_list}

            # Positive: load suspect generated images from final-protocol audit run
            for pos_root in args.positive_runs:
                run = latest_run(Path(pos_root) / ds / "lsr")
                if run is None:
                    continue
                pos_dir = run / "suspect_gen"
                if not pos_dir.is_dir():
                    continue
                pos_imgs = load_pool(pos_dir, args.n_images)
                if not pos_imgs:
                    continue
                pos_scores = compute_watermark_scores(vae, pos_imgs, carrier, mu_clean,
                                                        device=device)
                roc = roc_auc_tpr(pos_scores, cal_scores)
                for alpha in args.alpha_list:
                    thr = thresholds[alpha]
                    rows.append({
                        "asset": ds,
                        "source": "positive_final_protocol",
                        "alpha": alpha,
                        "threshold": thr,
                        "n": len(pos_scores),
                        "fp_or_tp": int((pos_scores >= thr).sum()),
                        "rate": float((pos_scores >= thr).mean()),
                        "score_mean": float(np.mean(pos_scores)),
                        "score_std": float(np.std(pos_scores)),
                        "auc_vs_cal": roc["auc"],
                    })

            # Open-world unrelated LoRAs
            unr_root = Path(args.unrelated_root)
            unr_dirs = sorted([d for d in unr_root.glob(f"{ds}_lora*")
                                if (d / "gens").is_dir()])
            print(f"[asset] {ds}: {len(unr_dirs)} unrelated LoRA dirs found",
                  flush=True)
            for d in unr_dirs:
                imgs = load_pool(d / "gens", args.n_images)
                if not imgs:
                    continue
                scores = compute_watermark_scores(vae, imgs, carrier, mu_clean,
                                                    device=device)
                for alpha in args.alpha_list:
                    thr = thresholds[alpha]
                    rows.append({
                        "asset": ds,
                        "source": d.name,
                        "alpha": alpha,
                        "threshold": thr,
                        "n": len(scores),
                        "fp_or_tp": int((scores >= thr).sum()),
                        "rate": float((scores >= thr).mean()),
                        "score_mean": float(np.mean(scores)),
                        "score_std": float(np.std(scores)),
                        "auc_vs_cal": float("nan"),
                    })

    out = TABLES / "table_16_openworld_lora_fpr.csv"
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=[
            "asset", "source", "alpha", "threshold", "n", "fp_or_tp", "rate",
            "score_mean", "score_std", "auc_vs_cal",
        ])
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"[openworld] wrote {out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
