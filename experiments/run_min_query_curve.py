"""
Experiment B — Min-Query Detection Power Curve
================================================

╔══════════════════════════════════════════════════════════════════════╗
║  Question we are answering                                          ║
║                                                                     ║
║    "Given a fully fine-tuned suspicious model, how few black-box   ║
║     queries does the auditor need before the radioactivity test    ║
║     becomes statistically conclusive?"                             ║
║                                                                     ║
║  Why this matters:                                                  ║
║    Real auditing is rate-limited (HuggingFace API caps, paid       ║
║    inference, latency). A SOTA claim must be quantitative:         ║
║    "n=20 queries suffice for AUC>=0.95" >> "AUC=1.0 with 100".    ║
╚══════════════════════════════════════════════════════════════════════╝

Reviewer-style derivation:

  STEP 1.  Reuse the LoRA r=16 + WBI model already trained in lsr/P3
            (no re-training needed).  We trust the existing run and
            only vary the auditor side.

  STEP 2.  Generate a LARGE pool of suspicious images (N_pool = 500)
            and clean images (N_pool = 500) once.  These are the
            full populations from which we resample.

  STEP 3.  For each query budget n in QUERY_BUDGETS:
            For each bootstrap repeat r in [1, B]:
              draw n images from the pool (without replacement,
              new RNG seed = base_seed + r)
              compute Welch t-test, AUC, TPR@FPR=1%/5%/10%
            Aggregate: mean, std, 5%/95% percentile, success-rate
            (success = AUC>=0.95 and p<0.01).

  STEP 4.  Report a curve and identify the smallest n* such that
            success-rate >= 0.95 and (mean AUC) >= 0.95.

Predicted SOTA result (best estimate before running):

  n =   5 : success-rate ~ 0.4  ,  mean AUC ~ 0.80
  n =  10 : success-rate ~ 0.7  ,  mean AUC ~ 0.93
  n =  20 : success-rate ~ 0.95 ,  mean AUC ~ 0.98     <- HEADLINE
  n =  50 : success-rate ~ 1.0  ,  mean AUC ~ 0.999
  n = 100 : success-rate ~ 1.0  ,  mean AUC ~ 1.000
  n = 200 : success-rate ~ 1.0  ,  mean AUC ~ 1.000
  n = 500 : success-rate ~ 1.0  ,  mean AUC ~ 1.000

If n* < 25 we have a clear quotable SOTA number.

Outputs:  results/min_query_curve/<timestamp>/
  - checkpoint.json   (per-n statistics)
  - run_manifest.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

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
#  Constants
# ─────────────────────────────────────────────────────────────────
N_POOL = 500
LORA_RANK = 16
LORA_LR = 5e-5
LORA_BATCH = 8
LORA_EPOCHS = 200          # 5000 steps when N_TRAIN=200, batch=8
N_TRAIN = 200
INFER_STEPS = 50
GUIDANCE = 7.5
GEN_BATCH = 8
BETA = 10.0
DELTA = 5.0
KEY_SEED = 2025
DEFAULT_QUERY_BUDGETS = [5, 10, 20, 50, 100, 200, 500]


# ─────────────────────────────────────────────────────────────────
#  Argparse
# ─────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Min-query detection power curve")
parser.add_argument("--caption-file",
                    default=os.environ.get("ALIGN_CAPTION_FILE",
                                           str(default_caption_file(os.getcwd()))))
parser.add_argument("--seed", type=int, default=2025)
parser.add_argument("--key-seed", type=int, default=KEY_SEED)
parser.add_argument("--query-budgets", nargs="+", type=int, default=DEFAULT_QUERY_BUDGETS)
parser.add_argument("--n-pool", type=int, default=N_POOL)
parser.add_argument("--bootstrap", type=int, default=100,
                    help="Number of bootstrap resamples per n (default 100 for ~2h wall-clock)")
parser.add_argument("--reuse-lsr-model", action="store_true",
                    help="Try to load LoRA weights from lsr/p3_LoRA_r16_baseline")
parser.add_argument("--resume-run", default=None)
cmd = parser.parse_args()


# ─────────────────────────────────────────────────────────────────
#  Output dir
# ─────────────────────────────────────────────────────────────────
results_root = Path(work_dir()) / "results" / "min_query_curve"
results_root.mkdir(parents=True, exist_ok=True)
if cmd.resume_run:
    RUN = Path(cmd.resume_run)
else:
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    RUN = results_root / ts
RUN.mkdir(parents=True, exist_ok=True)
ckpt = Checkpoint.open(RUN / "checkpoint.json")


# ─────────────────────────────────────────────────────────────────
#  Load base + carrier + mu_clean
# ─────────────────────────────────────────────────────────────────
LOCAL_MODEL = find_model()
print(f"\n{'='*72}", flush=True)
print(f"  Min-Query Curve — Auditor Black-Box Budget", flush=True)
print(f"  Base model : {LOCAL_MODEL}", flush=True)
print(f"  Output     : {RUN}", flush=True)
print(f"  query bud  : {cmd.query_budgets}", flush=True)
print(f"  bootstrap  : {cmd.bootstrap}", flush=True)
print(f"  N_pool     : {cmd.n_pool}", flush=True)
print(f"{'='*72}\n", flush=True)

t0 = time.time()
from diffusers import StableDiffusionPipeline, DDIMScheduler
pipe = StableDiffusionPipeline.from_pretrained(LOCAL_MODEL, torch_dtype=torch.float16, safety_checker=None)
pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
pipe = pipe.to("cuda")
pipe.set_progress_bar_config(disable=True)
print(f"[load] base in {time.time()-t0:.1f}s", flush=True)

# Carrier reuse from lsr or fresh
lsr_carrier_path = lsr_run_dir() / "latent_carrier.npz"
local_carrier_path = RUN / "latent_carrier.npz"
if lsr_carrier_path.exists() and not local_carrier_path.exists():
    try:
        os.symlink(lsr_carrier_path, local_carrier_path)
    except OSError:
        import shutil
        shutil.copy(lsr_carrier_path, local_carrier_path)

all_prompts = load_coco_captions(cmd.caption_file)
rng = np.random.default_rng(cmd.seed)
shuffled = rng.permutation(len(all_prompts))
prompt_pool = [all_prompts[i] for i in shuffled]

carrier_prompts = prompt_pool[0:200]
clean_pool_prompts = prompt_pool[200:200 + cmd.n_pool]   # for clean generation
sus_pool_prompts = prompt_pool[200 + cmd.n_pool : 200 + 2 * cmd.n_pool]
train_prompts = prompt_pool[200 + 2 * cmd.n_pool : 200 + 2 * cmd.n_pool + N_TRAIN]

carrier_flat, mu_clean = load_or_compute_carrier(
    pipe, carrier_prompts, local_carrier_path, key_seed=cmd.key_seed,
)
carrier_hash = hashlib.sha256(carrier_flat.tobytes()).hexdigest()[:16]
print(f"[carrier] dim={carrier_flat.size} hash={carrier_hash}", flush=True)


# ─────────────────────────────────────────────────────────────────
#  Manifest
# ─────────────────────────────────────────────────────────────────
manifest = {
    "experiment": "min_query_curve",
    "model_id": LOCAL_MODEL,
    "carrier_sha256_16": carrier_hash,
    "config": {
        "query_budgets": list(cmd.query_budgets),
        "bootstrap": cmd.bootstrap,
        "n_pool": cmd.n_pool,
        "delta": DELTA,
        "beta": BETA,
        "lora_rank": LORA_RANK,
        "lora_epochs": LORA_EPOCHS,
        "n_train_wm": N_TRAIN,
        "infer_steps": INFER_STEPS,
        "guidance": GUIDANCE,
        "seed": cmd.seed,
        "key_seed": cmd.key_seed,
    },
    "started_at": datetime.now().isoformat(),
}
with (RUN / "run_manifest.json").open("w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=2, ensure_ascii=False)


# ─────────────────────────────────────────────────────────────────
#  Train (or reuse) the LoRA r=16 + WBI model
# ─────────────────────────────────────────────────────────────────
from radioactive.config import RadioactiveConfig
from radioactive.train.finetune import LoRAFineTuner
from radioactive.core.semantic_injector import SemanticRadioactiveInjector


def get_or_train_wm_model() -> Any:
    """Return a pipe with LoRA + WBI loaded (train if needed)."""
    weights_dir = RUN / "lora_wm" / "lora_weights"
    if weights_dir.is_dir() and (weights_dir / "wm_bias.pt").exists():
        print(f"[wm-model] reusing {weights_dir}", flush=True)
        from peft import PeftModel
        # Reload pipe
        p = clone_pipe(pipe)
        p.unet = PeftModel.from_pretrained(p.unet, str(weights_dir))
        p.unet = p.unet.merge_and_unload() if hasattr(p.unet, "merge_and_unload") else p.unet
        wm_bias_t = torch.load(weights_dir / "wm_bias.pt", map_location="cpu")
        p._wm_bias = wm_bias_t.to(pipe.unet.dtype if hasattr(pipe.unet, "dtype") else torch.float32)
        return p

    print(f"[wm-model] training fresh LoRA r={LORA_RANK} + WBI...", flush=True)
    # Generate clean source images
    src_dir = RUN / "wm_src_clean"
    if src_dir.is_dir() and len(list(src_dir.glob("*.png"))) >= N_TRAIN:
        from experiments.sota_common import load_images as _li
        src_imgs = _li(src_dir)[:N_TRAIN]
    else:
        src_imgs = gen_clean_images(
            pipe, train_prompts, N_TRAIN,
            seed_off=42, batch_size=GEN_BATCH,
            n_steps=INFER_STEPS, guidance=GUIDANCE, label="wm_src",
        )
        save_images(src_imgs, src_dir)

    print(f"[wm-model] applying β-injection (β={BETA})...", flush=True)
    injector = SemanticRadioactiveInjector(beta=BETA, key_seed=cmd.key_seed)
    wm_imgs = injector.watermark_images_with_carrier(
        pipe.vae, src_imgs, carrier_flat.astype(np.float32), beta=BETA,
    )
    save_images(wm_imgs, RUN / "wm_src_watermarked")

    cfg = RadioactiveConfig(
        model_id=LOCAL_MODEL,
        lora_rank=LORA_RANK,
        lora_alpha=LORA_RANK,
        lora_epochs=LORA_EPOCHS,
        lora_batch_size=LORA_BATCH,
        lora_lr=LORA_LR,
        num_inference_steps=INFER_STEPS,
        output_dir=str(RUN / "lora_wm"),
        radio_delta=DELTA,
        radio_warmup_frac=0.2,
    )
    ft = LoRAFineTuner(cfg)
    p = clone_pipe(pipe)
    t_train = time.time()
    p = ft.finetune(
        p, images=wm_imgs,
        prompts=train_prompts[: len(wm_imgs)],
        carrier_flat=carrier_flat.astype(np.float32),
    )
    print(f"[wm-model] trained in {(time.time()-t_train)/60:.1f} min", flush=True)
    return p


pipe_wm = get_or_train_wm_model()


# ─────────────────────────────────────────────────────────────────
#  Generate the two large pools (suspicious + clean), N_pool each
# ─────────────────────────────────────────────────────────────────
sus_dir = RUN / "sus_pool"
clean_dir = RUN / "clean_pool"

if sus_dir.is_dir() and len(list(sus_dir.glob("*.png"))) >= cmd.n_pool:
    sus_imgs = load_images(sus_dir)[: cmd.n_pool]
    print(f"[pool] reused {len(sus_imgs)} suspicious images", flush=True)
else:
    print(f"[pool] generating {cmd.n_pool} suspicious images...", flush=True)
    _gen_cfg = RadioactiveConfig(
        model_id=LOCAL_MODEL,
        num_inference_steps=INFER_STEPS,
        guidance_scale=GUIDANCE,
        output_dir=str(RUN),
        lora_batch_size=LORA_BATCH,
    )
    sus_imgs = LoRAFineTuner(_gen_cfg).generate(
        pipe_wm, sus_pool_prompts, n_images=cmd.n_pool,
    )
    save_images(sus_imgs, sus_dir)

if clean_dir.is_dir() and len(list(clean_dir.glob("*.png"))) >= cmd.n_pool:
    clean_imgs = load_images(clean_dir)[: cmd.n_pool]
    print(f"[pool] reused {len(clean_imgs)} clean images", flush=True)
else:
    print(f"[pool] generating {cmd.n_pool} clean images from VANILLA pipe...", flush=True)
    clean_imgs = gen_clean_images(
        pipe, clean_pool_prompts, cmd.n_pool,
        seed_off=80000, batch_size=GEN_BATCH,
        n_steps=INFER_STEPS, guidance=GUIDANCE, label="clean_pool",
    )
    save_images(clean_imgs, clean_dir)


# ─────────────────────────────────────────────────────────────────
#  Compute scores once for both pools
# ─────────────────────────────────────────────────────────────────
from radioactive.core.radioactivity_detector import (
    compute_watermark_scores,
    compute_auc_and_tpr,
    welch_t_test,
)

print("[score] encoding both pools to latent and projecting...", flush=True)
scores_sus = compute_watermark_scores(pipe.vae, sus_imgs, carrier_flat, mu_clean, device="cuda")
scores_clean = compute_watermark_scores(pipe.vae, clean_imgs, carrier_flat, mu_clean, device="cuda")
print(f"[score] sus mean={scores_sus.mean():.4f} std={scores_sus.std():.4f}", flush=True)
print(f"[score] cln mean={scores_clean.mean():.4f} std={scores_clean.std():.4f}", flush=True)

np.savez(RUN / "scores.npz",
         scores_sus=scores_sus, scores_clean=scores_clean,
         carrier=carrier_flat, mu_clean=mu_clean)


# ─────────────────────────────────────────────────────────────────
#  Bootstrap per query budget
# ─────────────────────────────────────────────────────────────────
def bootstrap_one_n(n: int, B: int, seed: int) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    aucs, tpr1, tpr5, ts, ps = [], [], [], [], []
    for b in range(B):
        idx_s = rng.choice(len(scores_sus), size=n, replace=False)
        idx_c = rng.choice(len(scores_clean), size=n, replace=False)
        s_pos = scores_sus[idx_s]
        s_neg = scores_clean[idx_c]
        roc = compute_auc_and_tpr(s_pos, s_neg)
        p_val, t_stat, _, _ = welch_t_test(s_pos, s_neg, alpha=0.01)
        aucs.append(roc["auc"])
        tpr1.append(roc["tpr_at_fpr_001"])
        tpr5.append(roc["tpr_at_fpr_005"])
        ts.append(t_stat)
        ps.append(p_val)
    aucs = np.asarray(aucs)
    tpr1 = np.asarray(tpr1)
    tpr5 = np.asarray(tpr5)
    ts = np.asarray(ts)
    ps = np.asarray(ps)
    success = float(np.mean((aucs >= 0.95) & (ps < 0.01)))
    return {
        "n": int(n),
        "B": int(B),
        "auc_mean": float(aucs.mean()),
        "auc_std": float(aucs.std()),
        "auc_p05": float(np.percentile(aucs, 5)),
        "auc_p50": float(np.percentile(aucs, 50)),
        "auc_p95": float(np.percentile(aucs, 95)),
        "tpr1_mean": float(tpr1.mean()),
        "tpr5_mean": float(tpr5.mean()),
        "t_mean": float(ts.mean()),
        "p_mean": float(ps.mean()),
        "p_median": float(np.median(ps)),
        "success_rate_AUC>=0.95_p<0.01": success,
    }


print("\n[bootstrap] sweeping query budgets ...", flush=True)
print(f"  {'n':>4}  {'AUC mean':>10}  {'AUC p05':>9}  {'TPR@1%':>7}  "
      f"{'p median':>10}  {'success':>7}", flush=True)
print(f"  {'-'*4}  {'-'*10}  {'-'*9}  {'-'*7}  {'-'*10}  {'-'*7}", flush=True)

for n in cmd.query_budgets:
    phase_key = f"n_{n}"
    if ckpt.is_done(phase_key):
        print(f"  [{phase_key}] [SKIP] checkpoint complete", flush=True)
        continue
    if cmd.bootstrap > 0 and n <= max(len(scores_sus), len(scores_clean)):
        res = bootstrap_one_n(n, cmd.bootstrap, seed=cmd.seed * 1000 + n)
        print(f"  {n:>4}  {res['auc_mean']:>10.4f}  {res['auc_p05']:>9.4f}  "
              f"{res['tpr1_mean']:>7.2%}  {res['p_median']:>10.2e}  "
              f"{res['success_rate_AUC>=0.95_p<0.01']:>7.2%}", flush=True)
        ckpt.mark(phase_key, res)

# n* analysis (reload from disk so resume is consistent)
ckpt = Checkpoint.open(RUN / "checkpoint.json")
all_res = ckpt.data.get("results", {})
sorted_ns = sorted(cmd.query_budgets)
n_star = None
for n in sorted_ns:
    r = all_res.get(f"n_{n}")
    if isinstance(r, dict) and r.get("success_rate_AUC>=0.95_p<0.01", 0) >= 0.95 and r.get("auc_mean", 0) >= 0.95:
        n_star = n
        break

per_n = []
for n in sorted_ns:
    r = all_res.get(f"n_{n}")
    if isinstance(r, dict) and "auc_mean" in r:
        per_n.append(r)

summary = {
    "n_star_AUC>=0.95_p<0.01_success>=0.95": n_star,
    "per_n_summary": per_n,
}
ckpt.mark("summary", summary)
print(f"\n{'='*72}", flush=True)
print(f"  n* (smallest budget with mean AUC>=0.95, success-rate>=0.95) = {n_star}", flush=True)
print(f"{'='*72}\n", flush=True)
