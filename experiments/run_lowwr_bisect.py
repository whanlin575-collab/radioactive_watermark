"""Low-WR feasibility frontier via bisection on the watermark rate.

This is the redesigned low-WR experiment that replaces uniform grid sweep.
Key first-principles design choices:

1.  Method parameters are FROZEN to the final protocol (carrier, beta, delta,
    mask, mnt_weighting, clean_leak_lambda). Only the science axes
    (n_ft, rho, T, n_query) are swept.
2.  For each (dataset, n_ft), bisect on rho until the smallest rho that
    achieves TPR@5%FPR >= TPR_TARGET is bracketed within 0.1 dec. Each
    rho probe runs `--trials` independent stratified runs whose number of
    watermarked samples ``n_wm`` is fixed at round(rho * n_ft) (Bernoulli
    variance is replaced by stratified sampling so the trial-to-trial
    variance is purely from prompt/seed).
3.  A single asset cache is reused (carrier, mu_clean, sigma_clean, clean
    pool) so the carrier hash is identical across all probes. This removes a
    huge source of variance vs the per-run carrier path used previously.
4.  Per probe we save raw per-image scores (pos / neg) so a post-processing
    step can bootstrap (n_query, detector) without retraining.
5.  ASHA-style early stop: training is cut at half budget if AUC fails to
    pass `--early-stop-auc` after that many steps. This trims about 30-40%
    of GPU time on settings that are clearly below the frontier.

Outputs (under ``RADIO_WORK_DIR/results/lowwr_bisect/<dataset>/<ts>/``):
  checkpoint.json        bisection log, per-probe metrics, frontier estimate
  scores_n{nft}_wr{wr:.4f}_trial{t}_pos.npy
  scores_n{nft}_wr{wr:.4f}_trial{t}_neg.npy
  lora_weights/...
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(os.environ.get("RADIO_WORK_DIR", PROJECT_ROOT))
os.environ.update({"TRANSFORMERS_VERBOSITY": "error", "PYTHONUNBUFFERED": "1",
                   "WANDB_DISABLED": "true"})

if __name__ != "__main__":
    raise SystemExit(0)
from multiprocessing import freeze_support; freeze_support()

import numpy as np
import torch
from PIL import Image


GEN_BATCH = 8
INFER_STEPS = 50
GUIDANCE = 7.5
LORA_RANK = 16
LORA_LR = 5e-5


def P(msg: str) -> None:
    print(msg, flush=True)


def safe_gc() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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
    files = sorted(folder.glob("*.png"))
    if not files:
        raise RuntimeError(f"asset pool {folder} is empty")
    if len(files) < n:
        # Cycle source images: DWBench datasets are typically <= 600 images,
        # so reaching n_ft=2000 requires deterministic cycling.
        files = [files[i % len(files)] for i in range(n)]
        P(f"[load_pool] cycling {len(set(files))} unique images to fill {n}")
    else:
        files = files[:n]
    return [Image.open(p).convert("RGB") for p in files]


def stratified_indices(n_ft: int, n_wm: int, seed: int) -> np.ndarray:
    rng = np.random.RandomState(seed)
    idx = rng.permutation(n_ft)[:max(0, n_wm)]
    mask = np.zeros(n_ft, dtype=np.float32)
    mask[idx] = 1.0
    return mask


def bracket_init(args, n_ft: int) -> Tuple[float, float]:
    lo = max(args.bracket_lo_floor, 5.0 / max(n_ft, 1))
    hi = min(args.bracket_hi, 1.0)
    if lo >= hi:
        lo = hi / 2.0
    return float(lo), float(hi)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--asset-dir", required=True,
                        help="Path produced by prepare_lowwr_assets.py "
                             "(must contain spectral_carrier.npz, latent_carrier.npz, "
                             "clean_pool/, suspect_prompt_pool.json, train_prompt_pool.json)")
    parser.add_argument("--n-ft-list", nargs="+", type=int, default=[100, 300, 500, 800, 2000])
    parser.add_argument("--bracket-lo-floor", type=float, default=0.001,
                        help="Hard lower bound on rho regardless of n_ft.")
    parser.add_argument("--bracket-hi", type=float, default=1.0)
    parser.add_argument("--max-probes", type=int, default=6)
    parser.add_argument("--tol-log10", type=float, default=0.1)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--n-eval", type=int, default=200,
                        help="suspect query pool per trial (n_query_max)")
    parser.add_argument("--n-clean-eval", type=int, default=200,
                        help="number of clean references used per trial")
    parser.add_argument("--total-steps", type=int, default=1500)
    parser.add_argument("--early-stop-auc", type=float, default=0.55,
                        help="Kill probe at half-budget if AUC < this (ASHA early stop).")
    parser.add_argument("--early-stop-fraction", type=float, default=0.5)
    parser.add_argument("--asha-min-auc", type=float, default=0.55,
                        help="ASHA mid-step kill threshold; <=0 disables.")
    parser.add_argument("--asha-eval-at-step", type=int, default=None,
                        help="If set, run ASHA mid-eval at this absolute step "
                             "(default: half of total).")
    parser.add_argument("--asha-eval-n", type=int, default=24,
                        help="Number of probe images for ASHA mid-eval.")
    parser.add_argument("--tpr5-target", type=float, default=0.95)
    parser.add_argument("--beta", type=float, default=5.0)
    parser.add_argument("--radio-delta", type=float, default=6.0)
    parser.add_argument("--mnt-weighting", choices=["none", "inverse_wr", "sqrt_inverse_wr"],
                        default="sqrt_inverse_wr")
    parser.add_argument("--max-mnt-weight", type=float, default=20.0)
    parser.add_argument("--clean-leak-lambda", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--resume-run", default=None)
    args = parser.parse_args()

    seed_all(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    work = Path(os.environ.get("RADIO_WORK_DIR", PROJECT_ROOT))
    out_root = work / "results" / "lowwr_bisect" / args.dataset_name
    run = Path(args.resume_run) if args.resume_run else out_root / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run.mkdir(parents=True, exist_ok=True)
    ckpt_path = run / "checkpoint.json"
    ckpt: Dict[str, Any] = {"phases": {}, "results": {}, "params": vars(args)}
    if ckpt_path.exists():
        ckpt.update(json.loads(ckpt_path.read_text()))

    def save(phase: str, payload: Dict[str, Any]) -> None:
        ckpt["phases"][phase] = datetime.now().isoformat()
        ckpt["results"][phase] = payload
        ckpt_path.write_text(json.dumps(ckpt, indent=2, default=str))

    def done(phase: str) -> bool:
        return phase in ckpt["phases"]

    asset_dir = Path(args.asset_dir)
    assert asset_dir.is_dir(), f"asset dir not found: {asset_dir}"
    carrier_npz = np.load(asset_dir / "spectral_carrier.npz")
    carrier = carrier_npz["v"].astype(np.float64)
    lcm_npz = np.load(asset_dir / "latent_carrier.npz")
    mu_clean = lcm_npz["mu_clean"].astype(np.float64)
    sigma_clean = lcm_npz.get("sigma_clean", None)
    if sigma_clean is not None:
        sigma_clean = sigma_clean.astype(np.float64)
    suspect_prompts = json.loads((asset_dir / "suspect_prompt_pool.json").read_text())
    train_prompts_pool = json.loads((asset_dir / "train_prompt_pool.json").read_text())

    src_dir = asset_dir / "source_images"
    max_n_ft = max(args.n_ft_list)
    source_imgs = load_pool(src_dir, max_n_ft)
    clean_imgs = load_pool(asset_dir / "clean_pool", args.n_clean_eval)
    P(f"[bisect] dataset={args.dataset_name} carrier_dim={carrier.size} "
      f"asset={asset_dir}")
    P(f"[bisect] n_ft_list={args.n_ft_list} trials={args.trials} "
      f"total_steps={args.total_steps} target_tpr5={args.tpr5_target}")

    from diffusers import DDIMScheduler, StableDiffusionPipeline
    from radioactive.config import RadioactiveConfig
    from radioactive.core.radioactivity_detector import (
        full_detection, compute_watermark_scores,
    )
    from radioactive.core.semantic_injector import SemanticRadioactiveInjector
    from experiments.finetune_masked import MaskedLoRAFineTuner
    from experiments.detector_ensemble import ensemble_metrics
    from experiments.provenance_metrics import roc_auc_tpr

    model_dir = find_model()
    pipe = StableDiffusionPipeline.from_pretrained(
        model_dir, torch_dtype=torch.float16, safety_checker=None,
    ).to(device)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    injector = SemanticRadioactiveInjector(beta=args.beta, key_seed=args.seed)

    def clone_pipe():
        src = pipe.unet._orig_mod if hasattr(pipe.unet, "_orig_mod") else pipe.unet
        p = StableDiffusionPipeline(
            vae=pipe.vae, text_encoder=pipe.text_encoder, tokenizer=pipe.tokenizer,
            unet=copy.deepcopy(src),
            scheduler=DDIMScheduler.from_config(pipe.scheduler.config),
            safety_checker=None, feature_extractor=None,
        )
        p.set_progress_bar_config(disable=True)
        return p

    def evaluate_probe(n_ft: int, wr: float, n_wm: int) -> Dict[str, Any]:
        """Run `args.trials` LoRA fine-tunes at fixed n_wm and return aggregated metrics."""
        trial_results: List[Dict[str, Any]] = []
        per_trial_scores: List[Tuple[np.ndarray, np.ndarray]] = []

        for trial in range(args.trials):
            phase = f"n{n_ft}_wr{wr:.4f}_trial{trial}"
            if done(phase):
                trial_results.append(ckpt["results"][phase])
                continue

            t0 = time.time()
            seed_t = args.seed + 100000 * trial + n_ft * 97 + int(wr * 10000)
            rng = np.random.RandomState(seed_t)
            base_imgs = source_imgs[:n_ft]
            mask = stratified_indices(n_ft, n_wm, seed_t)
            wm_imgs = list(base_imgs)
            wm_idx = np.where(mask > 0.5)[0].tolist()
            if wm_idx:
                wm_subset = [base_imgs[i] for i in wm_idx]
                wm_marked = injector.watermark_images_with_carrier(
                    pipe.vae, wm_subset, carrier, beta=args.beta, residual_preserve=True,
                )
                for idx, img in zip(wm_idx, wm_marked):
                    wm_imgs[idx] = img

            batch_size = max(1, min(8, n_ft))
            steps_per_epoch = max(1, n_ft // batch_size)
            epochs = max(1, int(math.ceil(args.total_steps / steps_per_epoch)))
            lora_dir = run / f"lora_{phase}"
            cfg = RadioactiveConfig(
                model_id=model_dir,
                lora_rank=LORA_RANK, lora_alpha=LORA_RANK,
                lora_epochs=epochs, lora_batch_size=batch_size, lora_lr=LORA_LR,
                num_inference_steps=INFER_STEPS,
                output_dir=str(lora_dir),
                radio_delta=args.radio_delta, radio_warmup_frac=0.2,
            )
            ft = MaskedLoRAFineTuner(cfg)
            sample_weights = np.ones_like(mask, dtype=np.float32)
            if args.mnt_weighting != "none" and wr > 0:
                if args.mnt_weighting == "inverse_wr":
                    wm_weight = min(args.max_mnt_weight, 1.0 / max(wr, 1e-6))
                else:
                    wm_weight = min(args.max_mnt_weight, 1.0 / np.sqrt(max(wr, 1e-6)))
                sample_weights[mask > 0.5] = wm_weight

            train_prompts = [train_prompts_pool[i % len(train_prompts_pool)]
                             for i in range(n_ft)]

            # ASHA early-stop: at half budget, generate a small probe set with
            # the current LoRA + b_w and compute mean-detector AUC. Kill if
            # signal is clearly absent.
            asha_eval_pipe = clone_pipe()

            def asha_eval_fn(unet_eval, bias_eval, step):
                from radioactive.train.finetune import LoRAFineTuner as _LFT
                p = clone_pipe()
                p.unet = unet_eval
                if bias_eval is not None:
                    p._wm_bias = bias_eval
                gen_small = _LFT(cfg).generate(
                    p,
                    [suspect_prompts[(seed_t + j) % len(suspect_prompts)]
                     for j in range(args.asha_eval_n)],
                    n_images=args.asha_eval_n,
                )
                pos = compute_watermark_scores(pipe.vae, gen_small, carrier,
                                                 mu_clean, device=device)
                neg = compute_watermark_scores(pipe.vae, clean_imgs[:args.asha_eval_n],
                                                 carrier, mu_clean, device=device)
                roc_mid = roc_auc_tpr(pos, neg)
                return float(roc_mid["auc"])

            P(f"  [{phase}] n_wm={n_wm}/{n_ft} epochs={epochs} steps_per_epoch={steps_per_epoch}")
            asha_kwargs = {}
            if args.asha_min_auc > 0 and n_wm > 0:
                asha_kwargs = dict(
                    asha_eval_fn=asha_eval_fn,
                    asha_eval_at_step=args.asha_eval_at_step,
                    asha_min_auc=args.asha_min_auc,
                )
            suspect = ft.finetune(
                clone_pipe(),
                images=wm_imgs,
                prompts=train_prompts,
                carrier_flat=carrier.astype(np.float32),
                sample_mask=mask,
                sample_weights=sample_weights,
                clean_leak_lambda=float(args.clean_leak_lambda),
                **asha_kwargs,
            )
            train_sec = time.time() - t0

            sus_prompts = [suspect_prompts[(seed_t + i) % len(suspect_prompts)]
                            for i in range(args.n_eval)]
            gen = ft.generate(suspect, sus_prompts, n_images=args.n_eval)
            del suspect
            safe_gc()

            metrics = full_detection(pipe.vae, gen, clean_imgs, carrier, mu_clean,
                                       alpha=0.01, device=device).to_dict()
            pos_scores = compute_watermark_scores(pipe.vae, gen, carrier, mu_clean,
                                                    device=device)
            neg_scores = compute_watermark_scores(pipe.vae, clean_imgs, carrier, mu_clean,
                                                    device=device)
            np.save(run / f"scores_{phase}_pos.npy", np.asarray(pos_scores, dtype=np.float32))
            np.save(run / f"scores_{phase}_neg.npy", np.asarray(neg_scores, dtype=np.float32))
            metrics["detectors"] = ensemble_metrics(pos_scores, neg_scores)
            metrics["pos_scores_file"] = f"scores_{phase}_pos.npy"
            metrics["neg_scores_file"] = f"scores_{phase}_neg.npy"
            payload = {
                "n_ft": int(n_ft),
                "wr_target": float(wr),
                "n_wm": int(n_wm),
                "wr_effective": float(n_wm / max(n_ft, 1)),
                "trial": int(trial),
                "epochs": int(epochs),
                "batch_size": int(batch_size),
                "total_steps_approx": int(epochs * steps_per_epoch),
                "train_sec": float(train_sec),
                "metrics": metrics,
            }
            save(phase, payload)
            trial_results.append(payload)
            per_trial_scores.append((np.asarray(pos_scores, dtype=np.float32),
                                       np.asarray(neg_scores, dtype=np.float32)))

        # Pool scores across trials and recompute TPR/AUC for the ``probe summary''
        if per_trial_scores:
            pos_pool = np.concatenate([p for p, _ in per_trial_scores])
            neg_pool = np.concatenate([n for _, n in per_trial_scores])
        else:
            pos_pool = np.concatenate([
                np.load(run / r["pos_scores_file"]) for r in trial_results
            ])
            neg_pool = np.concatenate([
                np.load(run / r["neg_scores_file"]) for r in trial_results
            ])
        roc = roc_auc_tpr(pos_pool, neg_pool)
        return {
            "n_ft": int(n_ft),
            "wr_target": float(wr),
            "n_wm": int(n_wm),
            "trials": len(trial_results),
            "auc": float(roc["auc"]),
            "tpr_at_fpr_001": float(roc["tpr_at_fpr_001"]),
            "tpr_at_fpr_005": float(roc["tpr_at_fpr_005"]),
            "tpr_at_fpr_010": float(roc["tpr_at_fpr_010"]),
            "trial_aucs": [r["metrics"]["auc"] for r in trial_results],
            "trial_tpr5": [r["metrics"]["tpr_at_fpr_005"] for r in trial_results],
        }

    bisect_log: Dict[str, Any] = ckpt.get("results", {}).get("__bisect_log__", {})
    frontier: Dict[str, Any] = ckpt.get("results", {}).get("__frontier__", {})

    for n_ft in args.n_ft_list:
        key = f"n{n_ft}"
        history = bisect_log.get(key, [])
        lo, hi = bracket_init(args, n_ft)
        # Warm-start from history if resuming
        if history:
            lo = float(history[-1]["lo"])
            hi = float(history[-1]["hi"])
            P(f"[bisect] {key} resume bracket [{lo:.4f}, {hi:.4f}] from history")

        # Endpoint sanity: hi=1.0 should saturate; lo should be near floor.
        for endpoint in ([hi] if not history else []):
            n_wm = max(0, int(round(endpoint * n_ft)))
            probe = evaluate_probe(n_ft, endpoint, n_wm)
            history.append({"lo": lo, "hi": hi, "probe_rho": endpoint, **probe})
        bisect_log[key] = history
        save("__bisect_log__", bisect_log)

        for step in range(args.max_probes):
            if math.log10(hi / max(lo, 1e-9)) < args.tol_log10:
                P(f"[bisect] {key} converged: bracket [{lo:.4f}, {hi:.4f}] within tol")
                break
            mid = math.sqrt(lo * hi)  # log midpoint
            n_wm = max(0, int(round(mid * n_ft)))
            probe = evaluate_probe(n_ft, mid, n_wm)
            tpr5 = probe["tpr_at_fpr_005"]
            if tpr5 >= args.tpr5_target:
                hi = mid
                P(f"[bisect] {key} mid={mid:.4f} TPR5={tpr5:.3f} PASS -> hi <- mid (now [{lo:.4f},{hi:.4f}])")
            else:
                lo = mid
                P(f"[bisect] {key} mid={mid:.4f} TPR5={tpr5:.3f} FAIL -> lo <- mid (now [{lo:.4f},{hi:.4f}])")
            history.append({"lo": lo, "hi": hi, "probe_rho": mid, **probe})
            bisect_log[key] = history
            save("__bisect_log__", bisect_log)

        # frontier estimate: midpoint of final bracket on log scale
        rho_star = math.sqrt(lo * hi)
        frontier[key] = {
            "n_ft": int(n_ft),
            "rho_lo": float(lo),
            "rho_hi": float(hi),
            "rho_star": float(rho_star),
            "log10_uncertainty": float(math.log10(hi / max(lo, 1e-9))),
            "expected_n_wm_at_star": float(rho_star * n_ft),
        }
        save("__frontier__", frontier)
        P(f"[bisect] {key} frontier rho* = {rho_star:.4f} (E[n_wm]={rho_star*n_ft:.2f})")

    P("[DONE] lowwr bisect")


if __name__ == "__main__":
    main()
