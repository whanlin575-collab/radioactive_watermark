"""
DWBench WR x Fine-Tuning Sample-Size Sweep
==========================================

Purpose
-------
DWBench evaluates dataset copyright auditing under watermark rate (WR)
settings. For text-to-image fine-tuning, the hardest regime is not large-scale
reuse but few-shot personalization: an attacker may fine-tune on only 3-50
images. In that regime, a dataset-level watermark is fundamentally limited by
the probability that the stolen subset contains enough watermarked examples.

This experiment directly measures the invariant:

    E[ < Enc(x_gen) - mu_clean, v > ] > 0

as a function of:

    n_ft      = number of images used by the attacker for fine-tuning
    WR        = watermark rate in the protected source dataset
    n_wm      = actual number of watermarked examples in the stolen subset

Protocol
--------
For each dataset, n_ft, WR, and trial:
  1. Select n_ft training images.
  2. Sample watermark membership with Bernoulli(WR).  This is the realistic
     "attacker randomly stole a subset" model.
  3. Watermark only selected members; keep others clean.
  4. Fine-tune a suspect LoRA with per-sample MNT mask.
  5. Generate outputs and run radioactive detection.
  6. Aggregate VSR = fraction of trials passing p<0.01 and AUC>=threshold.

For very small n_ft, the experiment also records the analytic hit probability:

    P(n_wm >= k) = 1 - BinomCDF(k-1; n_ft, WR)

This tells reviewers when failure is information-theoretic rather than a
method defect: if no watermarked example was stolen, no dataset-level audit can
recover signal.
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

from protocol_alignment import load_coco_captions, prompt_batch


LORA_RANK = 16
LORA_LR = 5e-5
INFER_STEPS = 50
GUIDANCE = 7.5
GEN_BATCH = 8
BETA = 3.0
RADIO_DELTA = 5.0
KEY_SEED = 2025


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


def binom_tail_prob(n: int, p: float, k: int) -> float:
    if k <= 0:
        return 1.0
    if p <= 0:
        return 0.0
    if p >= 1:
        return 1.0
    cdf = 0.0
    for i in range(k):
        cdf += math.comb(n, i) * (p ** i) * ((1 - p) ** (n - i))
    return float(max(0.0, min(1.0, 1.0 - cdf)))


def load_images(image_dir: str, n: int) -> List[Image.Image]:
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    files = sorted([p for p in Path(image_dir).iterdir() if p.suffix.lower() in exts])
    if len(files) == 0:
        raise RuntimeError(f"{image_dir} has no images")
    imgs = [Image.open(files[i % len(files)]).convert("RGB").resize((512, 512), Image.LANCZOS) for i in range(n)]
    if n > len(files):
        P(f"[load_images] cycling {len(files)} source images to fill {n} (ratio {n/len(files):.1f}x)")
    return imgs


def make_prompt_splits(caption_file: str, seed: int, train_count: int, eval_count: int, clean_count: int, carrier_count: int):
    """Build deterministic prompt splits, cycling if a dataset has few captions.

    DWBench generation datasets may have only a few hundred examples in our
    benchmark subset. For WR sweeps the image subset is what varies; prompts
    can be reused deterministically to avoid requiring thousands of captions.
    """
    from dataclasses import dataclass

    @dataclass
    class Splits:
        train: List[str]
        eval: List[str]
        clean: List[str]
        carrier: List[str]

    prompts = load_coco_captions(caption_file)
    rng = random.Random(seed)
    rng.shuffle(prompts)
    total = train_count + eval_count + clean_count + carrier_count
    expanded = [prompts[i % len(prompts)] for i in range(total)]
    a = 0
    train = expanded[a:a + train_count]
    a += train_count
    eval_prompts = expanded[a:a + eval_count]
    a += eval_count
    clean = expanded[a:a + clean_count]
    a += clean_count
    carrier = expanded[a:a + carrier_count]
    return Splits(train=train, eval=eval_prompts, clean=clean, carrier=carrier)


def save_imgs(imgs: List[Image.Image], folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for i, img in enumerate(imgs):
        img.save(folder / f"{i:04d}.png")


def _find_model() -> str:
    env_val = os.environ.get("RADIO_MODEL_DIR")
    if env_val and os.path.isdir(env_val) and os.path.isdir(os.path.join(env_val, "vae")):
        return os.path.abspath(env_val)
    for n in ["stable-diffusion-v1-5-main", "stable-diffusion-v1-4", "stable-diffusion-2-1-base"]:
        p = os.path.join(PROJECT_ROOT, "model", n)
        if os.path.isdir(os.path.join(p, "vae")):
            return p
    return "runwayml/stable-diffusion-v1-5"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--caption-file", required=True)
    parser.add_argument("--n-ft", nargs="+", type=int, default=[5, 30, 200, 600])
    parser.add_argument("--wrs", nargs="+", type=float, default=[1.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01])
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--n-eval", type=int, default=50)
    parser.add_argument("--n-clean", type=int, default=50)
    parser.add_argument("--total-steps", type=int, default=600)
    parser.add_argument("--auc-threshold", type=float, default=0.70)
    parser.add_argument("--beta", type=float, default=BETA, help="LSR latent watermark strength; beta=3 is residual-Pareto selected")
    parser.add_argument("--radio-delta", type=float, default=RADIO_DELTA)
    parser.add_argument("--carrier-type", default="spectral",
                        choices=["spectral", "residual_masked_spectral", "multi_spectral_sum", "multi_masked_sum", "residual_multi_masked_sum"])
    parser.add_argument("--n-carriers", type=int, default=1)
    parser.add_argument("--mnt-weighting", choices=["none", "inverse_wr", "sqrt_inverse_wr"], default="none")
    parser.add_argument("--max-mnt-weight", type=float, default=20.0)
    parser.add_argument("--clean-leak-lambda", type=float, default=0.0,
                        help="Sparse-aware clean leakage suppression lambda (0 disables)")
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--resume-run", default=None)
    args = parser.parse_args()

    seed_all(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    work = Path(os.environ.get("RADIO_WORK_DIR", PROJECT_ROOT))
    out_root = work / "results" / "dwbench_wr_sweep" / args.dataset_name
    run = Path(args.resume_run) if args.resume_run else out_root / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run.mkdir(parents=True, exist_ok=True)
    ckpt_path = run / "checkpoint.json"
    ckpt: Dict[str, Any] = {"phases": {}, "results": {}, "params": vars(args)}
    if ckpt_path.exists():
        ckpt.update(json.loads(ckpt_path.read_text()))

    def done(phase: str) -> bool:
        return phase in ckpt["phases"]

    def save(phase: str, payload: Dict[str, Any]) -> None:
        ckpt["phases"][phase] = datetime.now().isoformat()
        ckpt["results"][phase] = payload
        ckpt_path.write_text(json.dumps(ckpt, indent=2, default=str))

    max_n = max(args.n_ft)
    needed_prompts = max(max_n, args.n_eval, args.n_clean) + 256
    splits = make_prompt_splits(
        args.caption_file,
        seed=args.seed,
        train_count=max_n,
        eval_count=args.n_eval,
        clean_count=args.n_clean,
        carrier_count=max(256, max_n),
    )

    P(f"\n{'='*78}")
    P(f"  DWBench WR x n_ft sweep | dataset={args.dataset_name}")
    P(f"  n_ft={args.n_ft} | WR={args.wrs} | trials={args.trials}")
    P(f"  run={run}")
    P(f"{'='*78}\n")

    from diffusers import DDIMScheduler, StableDiffusionPipeline
    from radioactive.config import RadioactiveConfig
    from radioactive.core.latent_carrier import LatentCarrierManager, encode_images_batch
    from radioactive.core.radioactivity_detector import full_detection, compute_watermark_scores
    from radioactive.core.semantic_injector import SemanticRadioactiveInjector
    from radioactive.core.spectral_carrier import SpectralCarrierOptimizer
    from experiments.finetune_masked import MaskedLoRAFineTuner
    from experiments.detector_ensemble import ensemble_metrics
    from experiments.carrier_protocol import build_protocol_carrier

    model_dir = _find_model()
    pipe = StableDiffusionPipeline.from_pretrained(model_dir, torch_dtype=torch.float16, safety_checker=None).to(device)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)

    source_imgs = load_images(args.image_dir, max_n)

    clean_eval_dir = run / "clean_eval"
    if clean_eval_dir.is_dir() and len(list(clean_eval_dir.glob("*.png"))) >= args.n_clean:
        clean_eval = [Image.open(p).convert("RGB") for p in sorted(clean_eval_dir.glob("*.png"))[:args.n_clean]]
    else:
        clean_eval = []
        for s in range(0, args.n_clean, GEN_BATCH):
            e = min(s + GEN_BATCH, args.n_clean)
            ps = prompt_batch(splits.clean, s, e)
            gs = [torch.Generator("cpu").manual_seed(args.seed + 70000 + i) for i in range(s, e)]
            clean_eval.extend(pipe(ps, num_inference_steps=INFER_STEPS, guidance_scale=GUIDANCE, generator=gs).images)
        save_imgs(clean_eval, clean_eval_dir)

    carrier_path = run / "spectral_carrier.npz"
    lcm_path = run / "latent_carrier.npz"
    if carrier_path.exists() and lcm_path.exists():
        carrier = np.load(carrier_path)["v"]
        lcm = LatentCarrierManager.load(str(lcm_path))
    else:
        if args.carrier_type == "spectral" and args.n_carriers == 1:
            sco = SpectralCarrierOptimizer(n_power_iter=30, n_samples=80, seed=args.seed, t_low=20, t_high=500)
            carrier, carrier_stats = sco.compute_optimal_carrier(pipe, splits.carrier, device=device, n_carriers=1)
            carrier = carrier[0]
        else:
            carrier, carrier_stats = build_protocol_carrier(
                pipe, splits.carrier, source_imgs, device=device,
                carrier_type=args.carrier_type, n_carriers=args.n_carriers, seed=args.seed,
            )
        np.savez_compressed(carrier_path, v=carrier, carrier_type=args.carrier_type)
        (run / "carrier_stats.json").write_text(json.dumps(carrier_stats, indent=2, default=str))
        cl_lat = encode_images_batch(pipe.vae, clean_eval, device, batch_size=16)
        lcm = LatentCarrierManager()
        lcm.calibrate_clean(cl_lat)
        lcm.save(str(lcm_path))

    injector = SemanticRadioactiveInjector(beta=BETA, key_seed=args.seed)

    def clone_pipe():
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

    summary: Dict[str, Any] = {}
    for n_ft in args.n_ft:
        for wr in args.wrs:
            expected_n_wm = n_ft * wr
            if expected_n_wm < 0.1 and n_ft <= 10:
                continue
            phase_prefix = f"n{n_ft}_wr{wr:.4f}"
            trial_results = []
            for trial in range(args.trials):
                phase = f"{phase_prefix}_trial{trial}"
                if done(phase):
                    trial_results.append(ckpt["results"][phase])
                    continue

                rng = np.random.RandomState(args.seed + 100000 * trial + int(n_ft * 97) + int(wr * 10000))
                base_imgs = source_imgs[:n_ft]
                mask = (rng.rand(n_ft) < wr).astype(np.float32)
                if wr > 0 and mask.sum() == 0:
                    # Keep the Bernoulli result for realism in the metrics; no forced positive.
                    P(f"[{phase}] sampled n_wm=0 (realistic miss); training clean subset")

                wm_imgs = list(base_imgs)
                wm_indices = np.where(mask > 0.5)[0].tolist()
                if wm_indices:
                    wm_subset = [base_imgs[i] for i in wm_indices]
                    wm_marked = injector.watermark_images_with_carrier(
                        pipe.vae,
                        wm_subset,
                        carrier,
                        beta=args.beta,
                        residual_preserve=True,
                    )
                    for idx, img in zip(wm_indices, wm_marked):
                        wm_imgs[idx] = img

                n_wm = int(mask.sum())
                batch_size = max(1, min(8, n_ft))
                steps_per_epoch = max(1, n_ft // batch_size)
                epochs = max(1, int(math.ceil(args.total_steps / steps_per_epoch)))
                cfg = RadioactiveConfig(
                    model_id=model_dir,
                    lora_rank=LORA_RANK,
                    lora_alpha=LORA_RANK,
                    lora_epochs=epochs,
                    lora_batch_size=batch_size,
                    lora_lr=LORA_LR,
                    num_inference_steps=INFER_STEPS,
                    output_dir=str(run / f"lora_{phase}"),
                    radio_delta=args.radio_delta,
                    radio_warmup_frac=0.2,
                )
                ft = MaskedLoRAFineTuner(cfg)
                sample_weights = np.ones_like(mask, dtype=np.float32)
                if args.mnt_weighting != "none" and wr > 0:
                    if args.mnt_weighting == "inverse_wr":
                        wm_weight = min(args.max_mnt_weight, 1.0 / max(wr, 1e-6))
                    else:
                        wm_weight = min(args.max_mnt_weight, 1.0 / np.sqrt(max(wr, 1e-6)))
                    sample_weights[mask > 0.5] = wm_weight
                t0 = time.time()
                suspect = ft.finetune(
                    clone_pipe(),
                    images=wm_imgs,
                    prompts=prompt_batch(splits.train, 0, n_ft),
                    carrier_flat=carrier.astype(np.float32),
                    sample_mask=mask,
                    sample_weights=sample_weights,
                    clean_leak_lambda=float(args.clean_leak_lambda),
                )
                train_sec = time.time() - t0
                gen = ft.generate(suspect, splits.eval, n_images=args.n_eval)
                del suspect
                safe_gc()
                metrics = full_detection(pipe.vae, gen, clean_eval, carrier, lcm.mu_clean, alpha=0.01, device=device).to_dict()
                pos_scores = compute_watermark_scores(pipe.vae, gen, carrier, lcm.mu_clean, device=device)
                neg_scores = compute_watermark_scores(pipe.vae, clean_eval, carrier, lcm.mu_clean, device=device)
                detectors = ensemble_metrics(pos_scores, neg_scores)
                success = bool(metrics["p_value"] < 0.01 and metrics["auc"] >= args.auc_threshold)
                # Save raw per-image scores so a post-processor can pool them
                # across trials to build a much larger null distribution.
                pos_scores_path = run / f"scores_{phase}_pos.npy"
                neg_scores_path = run / f"scores_{phase}_neg.npy"
                try:
                    np.save(pos_scores_path, np.asarray(pos_scores, dtype=np.float32))
                    np.save(neg_scores_path, np.asarray(neg_scores, dtype=np.float32))
                except Exception:
                    pass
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
                    "success": success,
                    "mnt_weighting": args.mnt_weighting,
                    "clean_leak_lambda": float(args.clean_leak_lambda),
                    "wm_sample_weight": float(sample_weights[mask > 0.5].mean()) if n_wm else 0.0,
                    "hit_prob_ge1": binom_tail_prob(n_ft, wr, 1),
                    "hit_prob_ge2": binom_tail_prob(n_ft, wr, 2),
                    "hit_prob_ge5": binom_tail_prob(n_ft, wr, 5),
                    "metrics": metrics,
                    "detectors": detectors,
                    "pos_scores_file": pos_scores_path.name,
                    "neg_scores_file": neg_scores_path.name,
                }
                P(
                    f"[{phase}] n_wm={n_wm}/{n_ft} "
                    f"AUC={metrics['auc']:.4f} TPR@1={metrics['tpr_at_fpr_001']:.2%} "
                    f"success={success}"
                )
                save(phase, payload)
                trial_results.append(payload)

            if trial_results:
                key = phase_prefix
                success_rate = float(np.mean([r.get("success", False) for r in trial_results]))
                auc_mean = float(np.mean([r["metrics"].get("auc", 0.0) for r in trial_results]))
                nwm_mean = float(np.mean([r.get("n_wm", 0) for r in trial_results]))
                summary[key] = {
                    "n_ft": n_ft,
                    "wr": wr,
                    "vsr": success_rate,
                    "auc_mean": auc_mean,
                    "n_wm_mean": nwm_mean,
                    "hit_prob_ge1": binom_tail_prob(n_ft, wr, 1),
                    "hit_prob_ge2": binom_tail_prob(n_ft, wr, 2),
                    "hit_prob_ge5": binom_tail_prob(n_ft, wr, 5),
                }
                P(f"[summary] {key}: VSR={success_rate:.2f}, AUC={auc_mean:.3f}, E[n_wm]={nwm_mean:.2f}")

    save("SUMMARY", summary)
    P("[DONE] DWBench WR x n_ft sweep")


if __name__ == "__main__":
    main()
