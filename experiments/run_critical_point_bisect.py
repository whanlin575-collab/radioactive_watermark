"""
Experiment D — Critical-failure-point bisection (δ and β ablation)
==================================================================

╔══════════════════════════════════════════════════════════════════════╗
║  Question we are answering                                          ║
║                                                                     ║
║    Standard ablation grids (δ ∈ {0,1,2,5,10,20}, β ∈ {1,2,5,10,20}) ║
║    saturate at AUC=1.0 across the entire useful region. They        ║
║    cannot tell a reviewer *where* the watermark mechanism breaks.   ║
║                                                                     ║
║    This script replaces the uniform grid with a binary search       ║
║    that finds the **critical-failure point**:                       ║
║                                                                     ║
║          δ_crit  =  smallest δ for which AUC ≥ AUC_TARGET           ║
║          β_crit  =  smallest β for which AUC ≥ AUC_TARGET           ║
║                                                                     ║
║    Reviewer reads the per-probe table and recovers the bisection    ║
║    by hand:  start [lo, hi], probe mid, push lo or hi.              ║
╚══════════════════════════════════════════════════════════════════════╝

Reviewer-style derivation (δ axis):
  STEP 1.  Endpoint sanity:
              AUC(δ=δ_lo)  must be < AUC_TARGET   (failure boundary)
              AUC(δ=δ_hi)  must be ≥ AUC_TARGET   (success boundary)
           If either fails, we widen the bracket and report.

  STEP 2.  Binary search:
              probe ← (δ_lo + δ_hi) / 2
              train fresh LoRA r=16 + WBI at radio_delta=probe (β=BETA_REF)
              generate N_DET suspect images, score against cached clean
              if AUC(probe) ≥ AUC_TARGET:   δ_hi ← probe   (still works → seek smaller)
              else                       :   δ_lo ← probe   (broken → seek larger)
              repeat until (δ_hi − δ_lo) < TOL_DELTA  or  max-probes hit.

  STEP 3.  δ_crit ≈ midpoint of final bracket.  Width is the uncertainty.

β axis is identical except:
   - WM dataset is regenerated for each probe with β=probe (data-time injection).
   - Training δ is fixed to DELTA_REF=5.

Why this matters:
  - δ_crit is the **minimum training-side bias absorption** the WBI
    mechanism needs in order for the constant shift to overcome SGD noise.
    It probes the radioactive *training* threshold.
  - β_crit is the **minimum data-time pixel distortion** required for the
    watermark to be picked up by fine-tuning. It probes the radioactive
    *data* threshold (and is constrained by image quality / PSNR floor).

Outputs:
  results/critical_bisect/<axis>/<ts>/
    ├── checkpoint.json      (per-probe AUC + bracket history)
    ├── run_manifest.json    (frozen config + RNG seeds)
    └── lora_probe_<axis>_<value>/   (per-probe LoRA weights, kept lean)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(os.environ.get("RADIO_WORK_DIR", PROJECT_ROOT))
os.environ.update({"TRANSFORMERS_VERBOSITY": "error", "PYTHONUNBUFFERED": "1"})

from protocol_alignment import default_caption_file, load_coco_captions
from experiments.sota_common import (
    Checkpoint,
    clone_pipe,
    find_model,
    gen_clean_images,
    load_or_compute_carrier,
    load_images,
    lsr_run_dir,
    safe_gc,
    save_images,
    work_dir,
)


# ─────────────────────────────────────────────────────────────────
#  Constants — locked to the main LSR / SOTA protocol
# ─────────────────────────────────────────────────────────────────
LORA_RANK = 16
LORA_LR = 5e-5
LORA_BATCH = 8
LORA_EPOCHS = 80          # 2000 steps when N_TRAIN=200, batch=8 (~10-12 min)
N_TRAIN = 200
N_DET = 50                # detection set per probe (small for fast bisection)
INFER_STEPS = 50
GUIDANCE = 7.5
GEN_BATCH = 8
KEY_SEED = 2025
DELTA_REF = 5.0           # frozen δ when bisecting β
BETA_REF = 10.0           # frozen β when bisecting δ
AUC_TARGET = 0.7
P_VALUE_TARGET = 0.01
MAX_PROBES = 8


# ─────────────────────────────────────────────────────────────────
#  Argparse
# ─────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Critical-point bisection (δ or β)")
parser.add_argument("--axis", choices=["delta", "beta"], required=True)
parser.add_argument("--lo", type=float, default=None,
                    help="Lower bracket (default: 0.05 for δ, 0.25 for β)")
parser.add_argument("--hi", type=float, default=None,
                    help="Upper bracket (default: 2.0 for δ, 10.0 for β)")
parser.add_argument("--tol", type=float, default=None,
                    help="Stop when (hi-lo) < tol (default: 0.10 for δ, 0.40 for β)")
parser.add_argument("--auc-target", type=float, default=AUC_TARGET)
parser.add_argument("--max-probes", type=int, default=MAX_PROBES)
parser.add_argument("--n-det", type=int, default=N_DET)
parser.add_argument("--lora-epochs", type=int, default=LORA_EPOCHS)
parser.add_argument("--n-train", type=int, default=N_TRAIN)
parser.add_argument("--caption-file",
                    default=os.environ.get("ALIGN_CAPTION_FILE",
                                           str(default_caption_file(os.getcwd()))))
parser.add_argument("--seed", type=int, default=2025)
parser.add_argument("--key-seed", type=int, default=KEY_SEED)
parser.add_argument("--resume-run", default=None)
cmd = parser.parse_args()

if cmd.lo is None:
    cmd.lo = 0.05 if cmd.axis == "delta" else 0.25
if cmd.hi is None:
    cmd.hi = 2.0 if cmd.axis == "delta" else 10.0
if cmd.tol is None:
    cmd.tol = 0.10 if cmd.axis == "delta" else 0.40

assert cmd.lo < cmd.hi, "lo must be < hi"


# ─────────────────────────────────────────────────────────────────
#  Output dir
# ─────────────────────────────────────────────────────────────────
results_root = Path(work_dir()) / "results" / "critical_bisect" / cmd.axis
results_root.mkdir(parents=True, exist_ok=True)
if cmd.resume_run:
    RUN = Path(cmd.resume_run)
else:
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    RUN = results_root / ts
RUN.mkdir(parents=True, exist_ok=True)
ckpt = Checkpoint.open(RUN / "checkpoint.json")


def P(m: str):
    print(m, flush=True)


# ─────────────────────────────────────────────────────────────────
#  Load base + carrier + mu_clean (reuse lsr cache when possible)
# ─────────────────────────────────────────────────────────────────
LOCAL_MODEL = find_model()
P(f"\n{'='*72}")
P(f"  Critical-point bisection  axis={cmd.axis}")
P(f"  Base model : {LOCAL_MODEL}")
P(f"  Output     : {RUN}")
P(f"  Bracket    : [{cmd.lo:.4f}, {cmd.hi:.4f}]   tol={cmd.tol:.3f}")
P(f"  AUC target : {cmd.auc_target}    max-probes : {cmd.max_probes}")
if cmd.axis == "delta":
    P(f"  Frozen β   : {BETA_REF}")
else:
    P(f"  Frozen δ   : {DELTA_REF}")
P(f"{'='*72}\n")

t0 = time.time()
from diffusers import StableDiffusionPipeline, DDIMScheduler
pipe = StableDiffusionPipeline.from_pretrained(
    LOCAL_MODEL, torch_dtype=torch.float16, safety_checker=None
)
pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
pipe = pipe.to("cuda")
pipe.set_progress_bar_config(disable=True)
P(f"[load] base in {time.time()-t0:.1f}s")

lsr_carrier_path = lsr_run_dir() / "latent_carrier.npz"
local_carrier_path = RUN / "latent_carrier.npz"
if lsr_carrier_path.exists() and not local_carrier_path.exists():
    try:
        os.symlink(lsr_carrier_path, local_carrier_path)
    except OSError:
        shutil.copy(lsr_carrier_path, local_carrier_path)

all_prompts = load_coco_captions(cmd.caption_file)
rng = np.random.default_rng(cmd.seed)
shuffled = rng.permutation(len(all_prompts))
prompt_pool = [all_prompts[i] for i in shuffled]

carrier_prompts = prompt_pool[:200]
clean_det_prompts = prompt_pool[200:200 + cmd.n_det]
sus_det_prompts = prompt_pool[200 + cmd.n_det : 200 + 2 * cmd.n_det]
train_prompts = prompt_pool[200 + 2 * cmd.n_det : 200 + 2 * cmd.n_det + cmd.n_train]

carrier_flat, mu_clean = load_or_compute_carrier(
    pipe, carrier_prompts, local_carrier_path, key_seed=cmd.key_seed,
)
carrier_hash = hashlib.sha256(carrier_flat.tobytes()).hexdigest()[:16]
P(f"[carrier] dim={carrier_flat.size} hash={carrier_hash}")


# ─────────────────────────────────────────────────────────────────
#  Manifest
# ─────────────────────────────────────────────────────────────────
manifest = {
    "experiment": f"critical_bisect_{cmd.axis}",
    "model_id": LOCAL_MODEL,
    "carrier_sha256_16": carrier_hash,
    "axis": cmd.axis,
    "config": {
        "lo_init": cmd.lo,
        "hi_init": cmd.hi,
        "tol": cmd.tol,
        "auc_target": cmd.auc_target,
        "p_value_target": P_VALUE_TARGET,
        "max_probes": cmd.max_probes,
        "n_det": cmd.n_det,
        "n_train": cmd.n_train,
        "lora_rank": LORA_RANK,
        "lora_epochs": cmd.lora_epochs,
        "lora_lr": LORA_LR,
        "lora_batch": LORA_BATCH,
        "delta_ref": DELTA_REF,
        "beta_ref": BETA_REF,
        "seed": cmd.seed,
        "key_seed": cmd.key_seed,
    },
    "started_at": datetime.now().isoformat(),
}
with (RUN / "run_manifest.json").open("w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=2, ensure_ascii=False)


# ─────────────────────────────────────────────────────────────────
#  Cache: clean source images (used for β-injection on δ-axis)
#         + clean detection reference (used for AUC vs vanilla pipe)
# ─────────────────────────────────────────────────────────────────
from radioactive.config import RadioactiveConfig
from radioactive.train.finetune import LoRAFineTuner
from radioactive.core.semantic_injector import SemanticRadioactiveInjector
from radioactive.core.radioactivity_detector import (
    compute_watermark_scores,
    compute_auc_and_tpr,
    welch_t_test,
)


SHARED = Path(work_dir()) / "results" / "critical_bisect" / "_shared"
SHARED.mkdir(parents=True, exist_ok=True)
clean_src_dir = SHARED / "clean_src"
clean_det_dir = SHARED / "clean_det"

if clean_src_dir.is_dir() and len(list(clean_src_dir.glob("*.png"))) >= cmd.n_train:
    clean_src_imgs = load_images(clean_src_dir)[: cmd.n_train]
    P(f"[shared] reused {len(clean_src_imgs)} clean source images")
else:
    P(f"[shared] generating {cmd.n_train} clean source images...")
    clean_src_imgs = gen_clean_images(
        pipe, train_prompts, cmd.n_train,
        seed_off=42, batch_size=GEN_BATCH,
        n_steps=INFER_STEPS, guidance=GUIDANCE, label="src",
    )
    save_images(clean_src_imgs, clean_src_dir)

if clean_det_dir.is_dir() and len(list(clean_det_dir.glob("*.png"))) >= cmd.n_det:
    clean_det_imgs = load_images(clean_det_dir)[: cmd.n_det]
    P(f"[shared] reused {len(clean_det_imgs)} clean detection images")
else:
    P(f"[shared] generating {cmd.n_det} clean detection images from VANILLA pipe...")
    clean_det_imgs = gen_clean_images(
        pipe, clean_det_prompts, cmd.n_det,
        seed_off=80000, batch_size=GEN_BATCH,
        n_steps=INFER_STEPS, guidance=GUIDANCE, label="clean_det",
    )
    save_images(clean_det_imgs, clean_det_dir)

scores_clean = compute_watermark_scores(
    pipe.vae, clean_det_imgs, carrier_flat, mu_clean, device="cuda"
)
P(f"[shared] clean scores  mean={scores_clean.mean():.4f}  std={scores_clean.std():.4f}")


# ─────────────────────────────────────────────────────────────────
#  WM-dataset cache for δ-axis (β fixed → cache once)
# ─────────────────────────────────────────────────────────────────
def get_wm_dataset(beta: float) -> Tuple[Path, List[Any]]:
    """Return (cache_dir, list of WM PIL images) for the given β."""
    tag = f"beta_{beta:.4f}".rstrip("0").rstrip(".")
    cdir = SHARED / f"wm_src__{tag}"
    if cdir.is_dir() and len(list(cdir.glob("*.png"))) >= cmd.n_train:
        imgs = load_images(cdir)[: cmd.n_train]
        return cdir, imgs
    P(f"[wm-data] generating WM dataset (β={beta}) ...")
    injector = SemanticRadioactiveInjector(beta=beta, key_seed=cmd.key_seed)
    wm_imgs = injector.watermark_images_with_carrier(
        pipe.vae, clean_src_imgs, carrier_flat.astype(np.float32), beta=beta,
    )
    save_images(wm_imgs, cdir)
    return cdir, wm_imgs


# ─────────────────────────────────────────────────────────────────
#  One probe = train fresh LoRA + sample N_DET suspects + AUC
# ─────────────────────────────────────────────────────────────────
def probe(value: float) -> Dict[str, Any]:
    key = f"{cmd.axis}_{value:.4f}"
    cached = ckpt.data.get("results", {}).get(key)
    if isinstance(cached, dict) and "auc" in cached:
        P(f"  [probe] {cmd.axis}={value:.4f}  [SKIP] cached  AUC={cached['auc']:.4f}")
        return cached

    if cmd.axis == "delta":
        radio_delta = float(value)
        beta = BETA_REF
    else:  # beta axis
        radio_delta = DELTA_REF
        beta = float(value)

    _, wm_imgs = get_wm_dataset(beta)

    out_dir = RUN / f"lora_{cmd.axis}_{value:.4f}".rstrip("0").rstrip(".")
    cfg = RadioactiveConfig(
        model_id=LOCAL_MODEL,
        lora_rank=LORA_RANK,
        lora_alpha=LORA_RANK,
        lora_epochs=cmd.lora_epochs,
        lora_batch_size=LORA_BATCH,
        lora_lr=LORA_LR,
        num_inference_steps=INFER_STEPS,
        output_dir=str(out_dir),
        radio_delta=radio_delta,
        radio_warmup_frac=0.2,
    )
    ft = LoRAFineTuner(cfg)
    p = clone_pipe(pipe)
    t_train = time.time()
    p = ft.finetune(
        p, images=wm_imgs,
        prompts=train_prompts[: len(wm_imgs)],
        carrier_flat=carrier_flat.astype(np.float32) if radio_delta > 0 else None,
    )
    train_sec = time.time() - t_train

    t_gen = time.time()
    sus_imgs = ft.generate(p, sus_det_prompts, n_images=cmd.n_det)
    gen_sec = time.time() - t_gen

    scores_sus = compute_watermark_scores(
        pipe.vae, sus_imgs, carrier_flat, mu_clean, device="cuda"
    )
    roc = compute_auc_and_tpr(scores_sus, scores_clean)
    p_val, t_stat, _, _ = welch_t_test(scores_sus, scores_clean, alpha=0.01)

    record = {
        "axis": cmd.axis,
        "value": float(value),
        "delta_used": float(radio_delta),
        "beta_used": float(beta),
        "auc": float(roc["auc"]),
        "tpr_at_fpr_001": float(roc["tpr_at_fpr_001"]),
        "tpr_at_fpr_005": float(roc["tpr_at_fpr_005"]),
        "p_value": float(p_val),
        "t_statistic": float(t_stat),
        "n_det": int(cmd.n_det),
        "score_sus_mean": float(scores_sus.mean()),
        "score_sus_std": float(scores_sus.std()),
        "score_clean_mean": float(scores_clean.mean()),
        "score_clean_std": float(scores_clean.std()),
        "passes": bool((roc["auc"] >= cmd.auc_target) and (p_val < P_VALUE_TARGET)),
        "train_sec": float(train_sec),
        "gen_sec": float(gen_sec),
    }
    ckpt.mark(key, record)

    P(f"  [probe] {cmd.axis}={value:.4f}  AUC={record['auc']:.4f}  "
      f"p={record['p_value']:.2e}  TPR@1%={record['tpr_at_fpr_001']:.0%}  "
      f"pass={'Y' if record['passes'] else 'N'}  "
      f"({train_sec:.0f}s+{gen_sec:.0f}s)")

    # Drop heavy LoRA weights for non-final probes (keep checkpoint.json only)
    weights = out_dir / "lora_weights"
    if weights.is_dir():
        try:
            shutil.rmtree(weights)
        except Exception:
            pass

    safe_gc()
    return record


# ─────────────────────────────────────────────────────────────────
#  Bisection driver
# ─────────────────────────────────────────────────────────────────
P(f"\n[bisect] axis={cmd.axis}  AUC_target={cmd.auc_target}")
P(f"  {'#':>2}  {'value':>8}  {'AUC':>7}  {'p-value':>9}  {'pass':>4}  "
  f"{'lo':>8}  {'hi':>8}  {'width':>7}")
P(f"  {'-'*2}  {'-'*8}  {'-'*7}  {'-'*9}  {'-'*4}  {'-'*8}  {'-'*8}  {'-'*7}")

history: List[Dict[str, Any]] = list(ckpt.data.get("history", []))
lo, hi = float(cmd.lo), float(cmd.hi)
if history:
    last = history[-1]
    lo = float(last.get("lo_after", lo))
    hi = float(last.get("hi_after", hi))
    P(f"  [resume] bracket from history: [{lo:.4f}, {hi:.4f}]")


def record_step(probe_idx: int, val: float, rec: Dict[str, Any],
                lo_a: float, hi_a: float):
    step = {
        "probe_idx": probe_idx,
        "value": val,
        "auc": rec["auc"],
        "p_value": rec["p_value"],
        "passes": rec["passes"],
        "lo_after": lo_a,
        "hi_after": hi_a,
        "width_after": hi_a - lo_a,
    }
    history.append(step)
    ckpt.data["history"] = history
    ckpt.mark(f"step_{probe_idx}", step)
    P(f"  {probe_idx:>2}  {val:>8.4f}  {rec['auc']:>7.4f}  "
      f"{rec['p_value']:>9.2e}  {'Y' if rec['passes'] else 'N':>4}  "
      f"{lo_a:>8.4f}  {hi_a:>8.4f}  {hi_a-lo_a:>7.4f}")


# Step 0: probe endpoints if not done (sanity)
probe_idx = sum(1 for h in history if isinstance(h, dict))
if not history:
    rec_lo = probe(lo)
    if rec_lo["passes"]:
        P(f"  [warn] AUC at lo={lo:.4f} already passes — bracket too tight; "
          f"reporting δ_crit ≤ {lo:.4f}.")
    record_step(probe_idx, lo, rec_lo, lo, hi)
    probe_idx += 1

    rec_hi = probe(hi)
    if not rec_hi["passes"]:
        P(f"  [warn] AUC at hi={hi:.4f} does NOT pass — widen --hi; "
          f"reporting δ_crit > {hi:.4f}.")
    record_step(probe_idx, hi, rec_hi, lo, hi)
    probe_idx += 1

# Bisection
while (hi - lo) > cmd.tol and probe_idx < cmd.max_probes + 2:
    mid = 0.5 * (lo + hi)
    rec = probe(mid)
    if rec["passes"]:
        hi = mid           # mid still detectable → seek smaller δ/β
    else:
        lo = mid           # mid broken → seek larger δ/β
    record_step(probe_idx, mid, rec, lo, hi)
    probe_idx += 1


# ─────────────────────────────────────────────────────────────────
#  Final summary
# ─────────────────────────────────────────────────────────────────
crit_low = lo
crit_high = hi
crit_mid = 0.5 * (lo + hi)
all_results = [v for k, v in ckpt.data.get("results", {}).items()
               if isinstance(v, dict) and "auc" in v and k.startswith(cmd.axis)]
all_results.sort(key=lambda r: r["value"])

summary = {
    "axis": cmd.axis,
    "critical_lower_bound": float(crit_low),
    "critical_upper_bound": float(crit_high),
    "critical_midpoint": float(crit_mid),
    "bracket_width": float(crit_high - crit_low),
    "auc_target": float(cmd.auc_target),
    "n_probes": int(probe_idx),
    "history": history,
    "per_probe_table": all_results,
    "finished_at": datetime.now().isoformat(),
}
ckpt.mark("summary", summary)

P(f"\n{'='*72}")
P(f"  Bisection done — axis={cmd.axis}  probes={probe_idx}")
P(f"  {cmd.axis}_crit ∈ [{crit_low:.4f}, {crit_high:.4f}]   midpoint={crit_mid:.4f}")
P(f"  width = {crit_high - crit_low:.4f}  (target tol = {cmd.tol:.3f})")
P(f"{'='*72}\n")
