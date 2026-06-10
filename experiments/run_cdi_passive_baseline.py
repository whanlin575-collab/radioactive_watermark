"""CDI passive baseline transplanted to LoRA fine-tuning threat model.

Implements the four MIA features from Dubinski et al. (CVPR 2025):
  1. Denoising Loss at t in {50, 100, 200, 300}                         [MIA-DL]
  2. SecMI_stat: posterior estimation error at t=100                    [MIA-SecMI]
  3. PIA: noise-prediction discrepancy between z and z_t at t=200       [MIA-PIA]
  4. PIAN: PIA with normalized noise (Gaussian projection)              [MIA-PIAN]

Then trains a logistic-regression scoring model on (P_ctrl, U_ctrl) and runs
Welch's two-sample t-test on (P_test, U_test) -> p-value & TPR@FPR=1%.

Usage example:
  python experiments/run_cdi_passive_baseline.py \
      --lora-dir <path-to-lora_weights> \
      --p-image-dir <suspect dataset images>  --n-p 100 \
      --u-image-dir <holdout same-distribution images> --n-u 100 \
      --caption-file <coco captions.json> \
      --tag celeba-rho1.0
Outputs:
  results/cdi_passive/<tag>/<ts>/checkpoint.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

# repo paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from radioactive.config import RadioactiveConfig
from radioactive.runtime_paths import resolve_model_dir
from diffusers import StableDiffusionPipeline, DDIMScheduler
from peft import PeftModel
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from scipy.stats import ttest_ind


# -------- I/O ----------------------------------------------------------------

def load_images(image_dir: str, n: int, seed: int = 2025,
                size: int = 512) -> List[Image.Image]:
    p = Path(image_dir)
    files = sorted(list(p.glob("*.png")) + list(p.glob("*.jpg")) + list(p.glob("*.jpeg")))
    rng = np.random.default_rng(seed)
    if len(files) > n:
        idx = rng.choice(len(files), n, replace=False)
        files = [files[i] for i in idx]
    imgs = [Image.open(f).convert("RGB").resize((size, size), Image.BICUBIC)
            for f in files[:n]]
    return imgs


def encode_latents(pipe, imgs: List[Image.Image], device: str = "cuda",
                   dtype: torch.dtype = torch.float32) -> torch.Tensor:
    with torch.no_grad():
        x = torch.stack([
            torch.from_numpy(np.asarray(im, dtype=np.float32)).permute(2, 0, 1)
            for im in imgs
        ]).to(device, dtype) / 255.0 * 2 - 1
        z0 = pipe.vae.encode(x).latent_dist.mean * pipe.vae.config.scaling_factor
    return z0.detach()


def get_text_embed(pipe, prompts: List[str]) -> torch.Tensor:
    with torch.no_grad():
        toks = pipe.tokenizer(prompts, padding="max_length",
                              max_length=pipe.tokenizer.model_max_length,
                              truncation=True, return_tensors="pt").input_ids.to(
            pipe.text_encoder.device)
        emb = pipe.text_encoder(toks)[0]
    return emb


def add_noise(z0: torch.Tensor, t: int, scheduler: DDIMScheduler,
              eps: torch.Tensor) -> torch.Tensor:
    abar = scheduler.alphas_cumprod[t].to(z0.dtype).to(z0.device)
    return abar.sqrt() * z0 + (1 - abar).sqrt() * eps


# -------- MIA features -------------------------------------------------------

def feat_denoising_loss(pipe, scheduler, z0: torch.Tensor, c_emb: torch.Tensor,
                        ts: List[int]) -> np.ndarray:
    """Loss at each t for each sample: shape (N, len(ts))."""
    N = z0.shape[0]
    out = np.zeros((N, len(ts)), dtype=np.float32)
    for ti, t in enumerate(ts):
        with torch.no_grad():
            eps = torch.randn_like(z0)
            zt = add_noise(z0, t, scheduler, eps)
            t_tensor = torch.full((N,), t, dtype=torch.long, device=z0.device)
            pred = pipe.unet(zt, t_tensor, encoder_hidden_states=c_emb).sample
            err = ((pred - eps) ** 2).mean(dim=(1, 2, 3))
        out[:, ti] = err.cpu().numpy()
    return out


def feat_secmi(pipe, scheduler, z0: torch.Tensor, c_emb: torch.Tensor,
               t: int = 100) -> np.ndarray:
    """SecMI_stat: posterior estimation error at t."""
    with torch.no_grad():
        eps = torch.randn_like(z0)
        zt = add_noise(z0, t, scheduler, eps)
        t_tensor = torch.full((zt.shape[0],), t, dtype=torch.long, device=z0.device)
        pred = pipe.unet(zt, t_tensor, encoder_hidden_states=c_emb).sample
        # one-step inverse: estimate z0 from zt + pred
        abar = scheduler.alphas_cumprod[t].to(zt.dtype).to(zt.device)
        z0_hat = (zt - (1 - abar).sqrt() * pred) / abar.sqrt()
        # forward again
        zt_hat = add_noise(z0_hat, t, scheduler, eps)
        diff = ((zt_hat - zt) ** 2).mean(dim=(1, 2, 3))
    return diff.cpu().numpy().reshape(-1, 1)


def feat_pia(pipe, scheduler, z0: torch.Tensor, c_emb: torch.Tensor,
             t: int = 200, normalize: bool = False) -> np.ndarray:
    """PIA: discrepancy between noise prediction on z0 and on z_t."""
    with torch.no_grad():
        N = z0.shape[0]
        # prediction on clean z0 at t=0  (equivalent to testing if model thinks z0 is noised at t)
        t0 = torch.zeros((N,), dtype=torch.long, device=z0.device)
        pred0 = pipe.unet(z0, t0, encoder_hidden_states=c_emb).sample
        # prediction on noised z_t at t
        eps = torch.randn_like(z0)
        zt = add_noise(z0, t, scheduler, eps)
        t_tensor = torch.full((N,), t, dtype=torch.long, device=z0.device)
        pred_t = pipe.unet(zt, t_tensor, encoder_hidden_states=c_emb).sample
        if normalize:
            pred0 = (pred0 - pred0.mean(dim=(1, 2, 3), keepdim=True)) / (
                pred0.std(dim=(1, 2, 3), keepdim=True) + 1e-8)
            pred_t = (pred_t - pred_t.mean(dim=(1, 2, 3), keepdim=True)) / (
                pred_t.std(dim=(1, 2, 3), keepdim=True) + 1e-8)
        diff = ((pred0 - pred_t) ** 2).mean(dim=(1, 2, 3))
    return diff.cpu().numpy().reshape(-1, 1)


def extract_all_features(pipe, scheduler, imgs: List[Image.Image],
                         prompts: List[str], device: str = "cuda",
                         batch: int = 4) -> np.ndarray:
    feats = []
    for i in range(0, len(imgs), batch):
        chunk = imgs[i:i + batch]
        ps = prompts[i:i + batch] if prompts else [""] * len(chunk)
        z0 = encode_latents(pipe, chunk, device=device,
                             dtype=pipe.unet.dtype)
        c = get_text_embed(pipe, ps)
        f_dl = feat_denoising_loss(pipe, scheduler, z0, c,
                                    ts=[50, 100, 200, 300])
        f_sec = feat_secmi(pipe, scheduler, z0, c, t=100)
        f_pia = feat_pia(pipe, scheduler, z0, c, t=200, normalize=False)
        f_pian = feat_pia(pipe, scheduler, z0, c, t=200, normalize=True)
        feats.append(np.concatenate([f_dl, f_sec, f_pia, f_pian], axis=1))
        torch.cuda.empty_cache()
    return np.concatenate(feats, axis=0)


# -------- CDI scoring + t-test ----------------------------------------------

def cdi_score_and_test(features_p: np.ndarray, features_u: np.ndarray,
                       n_trials: int = 100, seed: int = 2025) -> dict:
    """Logistic scoring + Welch t-test, repeated n_trials times.

    Splits P, U into ctrl (4/5) + test (1/5) k=5-fold style; returns
    aggregated p-value over trials.
    """
    rng = np.random.default_rng(seed)
    n = min(len(features_p), len(features_u))
    if n < 20:
        return {"p_value": float("nan"), "tpr_at_fpr_001": float("nan"),
                "n": n, "error": "too_few_samples"}

    p_values = []
    tpr_at_001 = []
    auc_list = []
    for trial in range(n_trials):
        # k=5 fold
        idx_p = rng.permutation(n)
        idx_u = rng.permutation(n)
        n_test = n // 5
        p_ctrl = features_p[idx_p[n_test:]]
        u_ctrl = features_u[idx_u[n_test:]]
        p_test = features_p[idx_p[:n_test]]
        u_test = features_u[idx_u[:n_test]]
        X_train = np.vstack([p_ctrl, u_ctrl])
        y_train = np.concatenate([np.ones(len(p_ctrl)), np.zeros(len(u_ctrl))])
        X_test_p = p_test
        X_test_u = u_test
        scaler = StandardScaler().fit(X_train)
        Xt = scaler.transform(X_train)
        clf = LogisticRegression(max_iter=200, C=1.0,
                                  random_state=trial).fit(Xt, y_train)
        s_p = clf.predict_proba(scaler.transform(X_test_p))[:, 1]
        s_u = clf.predict_proba(scaler.transform(X_test_u))[:, 1]
        # higher s for members
        t_stat, p_val = ttest_ind(s_p, s_u, equal_var=False,
                                   alternative="greater")
        p_values.append(float(p_val))
        # TPR@FPR=1%
        all_scores = np.concatenate([s_p, s_u])
        labels = np.concatenate([np.ones(len(s_p)), np.zeros(len(s_u))])
        thresh = np.quantile(s_u, 0.99)
        tpr_at_001.append(float((s_p >= thresh).mean()))
        # AUC via Mann-Whitney U
        from scipy.stats import mannwhitneyu
        auc = mannwhitneyu(s_p, s_u, alternative="greater").statistic / (
            len(s_p) * len(s_u))
        auc_list.append(float(auc))

    p_med = float(np.median(p_values))
    p_q90 = float(np.quantile(p_values, 0.90))
    return {
        "p_value_median": p_med,
        "p_value_p90": p_q90,
        "p_value_min": float(np.min(p_values)),
        "p_value_max": float(np.max(p_values)),
        "fraction_significant_p001": float(np.mean(np.array(p_values) < 0.01)),
        "fraction_significant_p005": float(np.mean(np.array(p_values) < 0.05)),
        "tpr_at_fpr_001_mean": float(np.mean(tpr_at_001)),
        "tpr_at_fpr_001_std": float(np.std(tpr_at_001)),
        "auc_mean": float(np.mean(auc_list)),
        "auc_std": float(np.std(auc_list)),
        "n": n,
        "n_trials": n_trials,
    }


# -------- main ---------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lora-dir", required=True,
                   help="Path to lora_weights directory (PEFT format)")
    p.add_argument("--p-image-dir", required=True,
                   help="Directory of suspect (member) images P")
    p.add_argument("--u-image-dir", required=True,
                   help="Directory of holdout (non-member) images U")
    p.add_argument("--n-p", type=int, default=100)
    p.add_argument("--n-u", type=int, default=100)
    p.add_argument("--caption-file", default=None)
    p.add_argument("--tag", required=True, help="Output subdir tag")
    p.add_argument("--n-trials", type=int, default=100)
    p.add_argument("--seed", type=int, default=2025)
    p.add_argument("--no-lora", action="store_true",
                   help="Run on vanilla SD (no LoRA loaded) — negative control")
    args = p.parse_args()

    out_root = Path("/root/autodl-tmp/runs") / "cdi_passive" / args.tag
    out_root = out_root / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_root.mkdir(parents=True, exist_ok=True)

    # ---- Load model ----
    model_id = resolve_model_dir() if "resolve_model_dir" in globals() \
        else os.environ.get("RADIO_MODEL_DIR",
                            "/root/autodl-tmp/watermark2/model/stable-diffusion-v1-5-main")
    print(f"[CDI] loading SD from {model_id}")
    pipe = StableDiffusionPipeline.from_pretrained(
        model_id, torch_dtype=torch.float32, safety_checker=None)
    if not args.no_lora:
        print(f"[CDI] loading LoRA from {args.lora_dir}")
        pipe.unet = PeftModel.from_pretrained(pipe.unet, args.lora_dir)
    pipe = pipe.to("cuda")
    pipe.unet.eval()
    pipe.vae.eval()
    pipe.text_encoder.eval()
    scheduler = DDIMScheduler.from_config(pipe.scheduler.config)

    # ---- Load P and U images ----
    print(f"[CDI] loading P from {args.p_image_dir} (N={args.n_p})")
    p_imgs = load_images(args.p_image_dir, args.n_p, seed=args.seed)
    print(f"[CDI] loading U from {args.u_image_dir} (N={args.n_u})")
    u_imgs = load_images(args.u_image_dir, args.n_u, seed=args.seed + 1)

    # default empty prompts (CDI paper supports unconditional or generic prompt)
    p_prompts = [""] * len(p_imgs)
    u_prompts = [""] * len(u_imgs)

    # ---- Extract features ----
    t0 = time.time()
    print("[CDI] extracting features for P ...")
    feat_p = extract_all_features(pipe, scheduler, p_imgs, p_prompts)
    print(f"  P features shape={feat_p.shape}  elapsed={time.time()-t0:.1f}s")
    t1 = time.time()
    print("[CDI] extracting features for U ...")
    feat_u = extract_all_features(pipe, scheduler, u_imgs, u_prompts)
    print(f"  U features shape={feat_u.shape}  elapsed={time.time()-t1:.1f}s")

    np.save(out_root / "features_p.npy", feat_p)
    np.save(out_root / "features_u.npy", feat_u)

    # ---- CDI scoring + t-test ----
    print(f"[CDI] running scoring + t-test over {args.n_trials} randomized trials...")
    result = cdi_score_and_test(feat_p, feat_u, n_trials=args.n_trials,
                                 seed=args.seed)
    result["lora_dir"] = args.lora_dir if not args.no_lora else "(vanilla SD)"
    result["p_image_dir"] = args.p_image_dir
    result["u_image_dir"] = args.u_image_dir
    result["n_p"] = args.n_p
    result["n_u"] = args.n_u
    result["features"] = ["DL_t50", "DL_t100", "DL_t200", "DL_t300",
                          "SecMI_t100", "PIA_t200", "PIAN_t200"]
    (out_root / "checkpoint.json").write_text(json.dumps(result, indent=2))
    print("=" * 60)
    print(f"[CDI] tag={args.tag}")
    print(f"  median p-value : {result['p_value_median']:.6e}")
    print(f"  significant p<0.01 fraction: {result['fraction_significant_p001']:.2%}")
    print(f"  TPR@FPR=1%   : {result['tpr_at_fpr_001_mean']:.3f} ± {result['tpr_at_fpr_001_std']:.3f}")
    print(f"  AUC          : {result['auc_mean']:.3f} ± {result['auc_std']:.3f}")
    print(f"  written to    : {out_root/'checkpoint.json'}")


if __name__ == "__main__":
    main()
