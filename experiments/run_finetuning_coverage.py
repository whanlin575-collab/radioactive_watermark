"""
Experiment C — Fine-tuning regime coverage
============================================

╔══════════════════════════════════════════════════════════════════════╗
║  Question we are answering                                          ║
║                                                                     ║
║    "Does the radioactive-watermark machinery still work outside    ║
║     of vanilla LoRA, in the few-shot / DreamBooth / Textual-       ║
║     Inversion fine-tuning regimes that real users actually use?"   ║
╚══════════════════════════════════════════════════════════════════════╝

Reviewer-style derivation:

  Sub-experiment C1.  Few-shot LoRA + WBI
    Same trainer as lsr.P3, but N in {5, 10, 30} (instead of 200).
    Hypothesis:  detection power degrades gracefully with N, not a
    cliff edge.  Specifically AUC should still be > 0.9 at N >= 10
    because the WBI bias is a single global parameter that does not
    require many samples to converge once the carrier is fixed.

  Sub-experiment C2.  DreamBooth-style Full-FT + WBI
    Same trainer with use_full_finetune=True, N=30 watermarked images,
    instructive token in the prompts (mimicking DreamBooth).
    Hypothesis:  even with all UNet params trainable and small N,
    the radioactive bias survives.  This is the strongest possible
    test of "is the bias absorbed regardless of how aggressively
    UNet is moved".

  Sub-experiment C3.  Textual Inversion + (attempted) MNT
    UNet & VAE FROZEN, only one new text-embedding token is trained.
    Hypothesis:  the radioactive watermark MOSTLY FAILS in this
    regime, because the carrier v_w lives in the spatial latent
    grid and a single token embedding cannot represent a constant
    spatial bias absorbing a 16384-d shift.  We expect AUC near 0.5.
    This is the kind of negative result that converts an open
    "does-it-work-for-everything?" question into a clean methodological
    boundary in the paper.

Outputs:  results/finetuning_coverage/<timestamp>/
  - checkpoint.json  (per sub-experiment metrics)
  - C1_lora_*/, C2_dreambooth_*/, C3_ti_*/   (training logs / weights)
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
LORA_RANK = 16
LORA_LR = 5e-5
LORA_BATCH = 4         # smaller batch for very small datasets
INFER_STEPS = 50
GUIDANCE = 7.5
GEN_BATCH = 8
BETA = 10.0
DELTA = 5.0
KEY_SEED = 2025
N_EVAL = 100
N_CLEAN = 100

# Few-shot dataset sizes
DEFAULT_FEWSHOT = [5, 10, 30]

# To keep total optimization steps comparable across N, we set epochs
# inversely proportional to N. Target ~ 2000 steps for few-shot LoRA
# and DreamBooth (typical DreamBooth runs 800-1200 steps; we slightly
# overshoot to ensure WBI converges).
LORA_TARGET_STEPS = 2000
DB_TARGET_STEPS = 1500
TI_TARGET_STEPS = 3000


# ─────────────────────────────────────────────────────────────────
#  Argparse
# ─────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Fine-tuning regime coverage")
parser.add_argument("--caption-file",
                    default=os.environ.get("ALIGN_CAPTION_FILE",
                                           str(default_caption_file(os.getcwd()))))
parser.add_argument("--seed", type=int, default=2025)
parser.add_argument("--key-seed", type=int, default=KEY_SEED)
parser.add_argument("--phases", nargs="+",
                    choices=["c1", "c2", "c3"],
                    default=["c1", "c2", "c3"])
parser.add_argument("--fewshot-sizes", nargs="+", type=int, default=DEFAULT_FEWSHOT)
parser.add_argument("--beta", type=float, default=BETA)
parser.add_argument("--radio-delta", type=float, default=DELTA)
parser.add_argument("--carrier-type", default="spectral",
                    choices=["spectral", "residual_masked_spectral", "multi_spectral_sum", "multi_masked_sum", "residual_multi_masked_sum"])
parser.add_argument("--n-carriers", type=int, default=1)
parser.add_argument("--resume-run", default=None)
cmd = parser.parse_args()


# ─────────────────────────────────────────────────────────────────
#  Output
# ─────────────────────────────────────────────────────────────────
results_root = Path(work_dir()) / "results" / "finetuning_coverage"
results_root.mkdir(parents=True, exist_ok=True)
if cmd.resume_run:
    RUN = Path(cmd.resume_run)
else:
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    RUN = results_root / ts
RUN.mkdir(parents=True, exist_ok=True)
ckpt = Checkpoint.open(RUN / "checkpoint.json")


# ─────────────────────────────────────────────────────────────────
#  Setup
# ─────────────────────────────────────────────────────────────────
LOCAL_MODEL = find_model()
print(f"\n{'='*72}\n  Fine-tuning Regime Coverage  \n  base = {LOCAL_MODEL}\n  out = {RUN}\n  phases = {cmd.phases}\n{'='*72}\n", flush=True)

t0 = time.time()
from diffusers import StableDiffusionPipeline, DDIMScheduler
pipe = StableDiffusionPipeline.from_pretrained(LOCAL_MODEL, torch_dtype=torch.float16, safety_checker=None)
pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
pipe = pipe.to("cuda")
pipe.set_progress_bar_config(disable=True)
print(f"[load] base in {time.time()-t0:.1f}s", flush=True)

# Carrier
lsr_carrier_path = lsr_run_dir() / "latent_carrier.npz"
local_carrier_path = RUN / "latent_carrier.npz"
if cmd.carrier_type == "spectral" and cmd.n_carriers == 1 and lsr_carrier_path.exists() and not local_carrier_path.exists():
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
clean_eval_prompts = prompt_pool[200:300]
eval_prompts = prompt_pool[300:400]
train_prompts_full = prompt_pool[400:600]   # up to 200 for largest few-shot

if cmd.carrier_type == "spectral" and cmd.n_carriers == 1:
    carrier_flat, mu_clean = load_or_compute_carrier(
        pipe, carrier_prompts, local_carrier_path, key_seed=cmd.key_seed,
    )
    carrier_stats = {"carrier_type": "spectral", "effective_n_carriers": 1}
else:
    from experiments.carrier_protocol import build_protocol_carrier
    from radioactive.core.latent_carrier import encode_images_batch

    ref_dir = RUN / "carrier_ref_clean"
    if ref_dir.is_dir() and len(list(ref_dir.glob("*.png"))) >= 40:
        carrier_ref_imgs = load_images(ref_dir)[:40]
    else:
        carrier_ref_imgs = gen_clean_images(
            pipe, carrier_prompts[:40], 40, seed_off=90000,
            batch_size=GEN_BATCH, n_steps=INFER_STEPS, guidance=GUIDANCE,
            label="carrier_ref",
        )
        save_images(carrier_ref_imgs, ref_dir)
    carrier_flat, carrier_stats = build_protocol_carrier(
        pipe, carrier_prompts, carrier_ref_imgs, device="cuda",
        carrier_type=cmd.carrier_type, n_carriers=cmd.n_carriers, seed=cmd.key_seed,
    )
    cl_lat = encode_images_batch(pipe.vae, carrier_ref_imgs, "cuda", batch_size=16, verbose=False)
    mu_clean = cl_lat.mean(axis=0).astype(np.float64)
    np.savez(
        local_carrier_path,
        w_model=carrier_flat,
        mu_clean=mu_clean,
        latent_dim=int(carrier_flat.size),
        carrier_type=cmd.carrier_type,
    )
    (RUN / "carrier_stats.json").write_text(json.dumps(carrier_stats, indent=2, default=str))
carrier_hash = hashlib.sha256(carrier_flat.tobytes()).hexdigest()[:16]
print(f"[carrier] dim={carrier_flat.size} hash={carrier_hash}", flush=True)


# ─────────────────────────────────────────────────────────────────
#  Manifest
# ─────────────────────────────────────────────────────────────────
manifest = {
    "experiment": "finetuning_coverage",
    "model_id": LOCAL_MODEL,
    "carrier_sha256_16": carrier_hash,
    "config": {
        "fewshot_sizes": list(cmd.fewshot_sizes),
        "lora_rank": LORA_RANK,
        "lora_lr": LORA_LR,
        "lora_batch": LORA_BATCH,
        "lora_target_steps": LORA_TARGET_STEPS,
        "db_target_steps": DB_TARGET_STEPS,
        "ti_target_steps": TI_TARGET_STEPS,
        "delta": cmd.radio_delta,
        "beta": cmd.beta,
        "carrier_type": cmd.carrier_type,
        "n_carriers": cmd.n_carriers,
        "n_eval": N_EVAL,
        "n_clean": N_CLEAN,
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
#  Cached vanilla negatives
# ─────────────────────────────────────────────────────────────────
clean_dir = RUN / "vanilla_clean_eval"
if clean_dir.is_dir() and len(list(clean_dir.glob("*.png"))) >= N_CLEAN:
    clean_eval_imgs = load_images(clean_dir)[:N_CLEAN]
    print(f"[cache] reused {len(clean_eval_imgs)} clean_eval images", flush=True)
else:
    clean_eval_imgs = gen_clean_images(
        pipe, clean_eval_prompts, N_CLEAN,
        seed_off=80000, batch_size=GEN_BATCH,
        n_steps=INFER_STEPS, guidance=GUIDANCE, label="clean_eval",
    )
    save_images(clean_eval_imgs, clean_dir)


# ─────────────────────────────────────────────────────────────────
#  Watermarked source pool (max size we'll need)
# ─────────────────────────────────────────────────────────────────
def get_wm_imgs(n: int) -> tuple:
    src_dir = RUN / f"wm_src_clean_n{n}"
    wm_dir = RUN / f"wm_src_n{n}"
    prompts_n = train_prompts_full[:n]
    if wm_dir.is_dir() and len(list(wm_dir.glob("*.png"))) >= n:
        wm_imgs = load_images(wm_dir)[:n]
    else:
        if src_dir.is_dir() and len(list(src_dir.glob("*.png"))) >= n:
            src_imgs = load_images(src_dir)[:n]
        else:
            src_imgs = gen_clean_images(
                pipe, prompts_n, n, seed_off=42 + n,
                batch_size=GEN_BATCH, n_steps=INFER_STEPS, guidance=GUIDANCE,
                label=f"wm_src_n{n}",
            )
            save_images(src_imgs, src_dir)
        from radioactive.core.semantic_injector import SemanticRadioactiveInjector
        injector = SemanticRadioactiveInjector(beta=cmd.beta, key_seed=cmd.key_seed)
        wm_imgs = injector.watermark_images_with_carrier(
            pipe.vae, src_imgs, carrier_flat.astype(np.float32), beta=cmd.beta,
        )
        save_images(wm_imgs, wm_dir)
    return wm_imgs, prompts_n


# ─────────────────────────────────────────────────────────────────
#  Common helpers
# ─────────────────────────────────────────────────────────────────
from radioactive.config import RadioactiveConfig
from radioactive.train.finetune import LoRAFineTuner
from radioactive.core.radioactivity_detector import full_detection
from accelerate.state import AcceleratorState, PartialState


def _reset_accelerator():
    """Reset Accelerator singleton so a new instance can be created."""
    AcceleratorState._reset_state(reset_partial_state=True)


def detect_and_log(label: str, sus_imgs):
    metrics = full_detection(
        pipe.vae, sus_imgs, clean_eval_imgs,
        carrier_flat, mu_clean, alpha=0.01, device="cuda",
    )
    print(f"  [{label}] {metrics.summary()}", flush=True)
    return metrics


# ─────────────────────────────────────────────────────────────────
#  Phase C1: Few-shot LoRA + WBI
# ─────────────────────────────────────────────────────────────────
def phase_c1():
    res = {}
    for n in cmd.fewshot_sizes:
        phase_id = f"c1_lora_n{n}"
        if ckpt.is_done(phase_id):
            res[phase_id] = ckpt.data["results"][phase_id]
            print(f"  [{phase_id}] [SKIP]", flush=True)
            continue

        print(f"\n  [{phase_id}] N={n} watermarked images, LoRA r=16 + WBI", flush=True)
        wm_imgs, prompts_n = get_wm_imgs(n)

        steps_per_epoch = max(1, n // LORA_BATCH)
        epochs = max(50, LORA_TARGET_STEPS // steps_per_epoch)
        print(f"  steps/ep={steps_per_epoch}  epochs={epochs}  total={epochs*steps_per_epoch}", flush=True)

        out_dir = RUN / phase_id
        out_dir.mkdir(parents=True, exist_ok=True)
        cfg = RadioactiveConfig(
            model_id=LOCAL_MODEL,
            lora_rank=LORA_RANK, lora_alpha=LORA_RANK,
            lora_epochs=epochs, lora_batch_size=LORA_BATCH, lora_lr=LORA_LR,
            num_inference_steps=INFER_STEPS, output_dir=str(out_dir),
            radio_delta=cmd.radio_delta, radio_warmup_frac=0.2,
        )
        ft = LoRAFineTuner(cfg)
        p_clone = clone_pipe(pipe)
        t_train = time.time()
        p_clone = ft.finetune(
            p_clone, images=wm_imgs, prompts=prompts_n,
            carrier_flat=carrier_flat.astype(np.float32),
        )
        print(f"  [train] {(time.time()-t_train)/60:.1f} min", flush=True)
        sus = ft.generate(p_clone, eval_prompts, n_images=N_EVAL)
        m = detect_and_log(phase_id, sus)
        ckpt.mark(phase_id, {
            "n": n, "epochs": epochs, "steps": epochs * steps_per_epoch,
            "metrics": m.to_dict(),
        })
        res[phase_id] = ckpt.data["results"][phase_id]
        del p_clone; safe_gc()
    return res


# ─────────────────────────────────────────────────────────────────
#  Phase C2: DreamBooth-style Full-FT + WBI
# ─────────────────────────────────────────────────────────────────
def phase_c2():
    """
    DreamBooth-style: full UNet trainable, N=30 watermarked images,
    promote a unique-token-style prompt template.

    Note: We do NOT include prior-preservation loss (which requires
    a separate clean-prior dataset). The pure DreamBooth-style
    full-FT + small dataset is already the methodological stress test
    we care about.
    """
    phase_id = "c2_dreambooth_n30"
    if ckpt.is_done(phase_id):
        print(f"  [{phase_id}] [SKIP]", flush=True)
        return ckpt.data["results"][phase_id]

    n = 30
    print(f"\n  [{phase_id}] DreamBooth full-FT + WBI, N={n}", flush=True)
    wm_imgs, prompts_n = get_wm_imgs(n)
    db_prompts = [f"a sks photo of {p}" for p in prompts_n]

    steps_per_epoch = max(1, n // LORA_BATCH)
    epochs = max(40, DB_TARGET_STEPS // steps_per_epoch)

    out_dir = RUN / phase_id
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = RadioactiveConfig(
        model_id=LOCAL_MODEL,
        lora_rank=LORA_RANK, lora_alpha=LORA_RANK,
        lora_epochs=epochs, lora_batch_size=LORA_BATCH,
        lora_lr=2e-6,           # Full-FT needs much lower LR
        num_inference_steps=INFER_STEPS, output_dir=str(out_dir),
        radio_delta=cmd.radio_delta, radio_warmup_frac=0.2,
        use_full_finetune=True,
    )
    ft = LoRAFineTuner(cfg)
    p_clone = clone_pipe(pipe)
    t_train = time.time()
    p_clone = ft.finetune(
        p_clone, images=wm_imgs, prompts=db_prompts,
        carrier_flat=carrier_flat.astype(np.float32),
    )
    print(f"  [train] {(time.time()-t_train)/60:.1f} min", flush=True)
    db_eval_prompts = [f"a sks photo of {p}" for p in eval_prompts]
    sus = ft.generate(p_clone, db_eval_prompts, n_images=N_EVAL)
    m = detect_and_log(phase_id, sus)
    ckpt.mark(phase_id, {
        "n": n, "epochs": epochs, "steps": epochs * steps_per_epoch,
        "lr": 2e-6, "metrics": m.to_dict(),
    })
    del p_clone; safe_gc()
    return ckpt.data["results"][phase_id]


# ─────────────────────────────────────────────────────────────────
#  Phase C3: Textual Inversion (UNet frozen)
# ─────────────────────────────────────────────────────────────────
def phase_c3():
    phase_id = "c3_textual_inversion_n30"
    if ckpt.is_done(phase_id):
        print(f"  [{phase_id}] [SKIP]", flush=True)
        return ckpt.data["results"][phase_id]

    n = 30
    print(f"\n  [{phase_id}] Textual Inversion (UNet frozen), N={n}", flush=True)
    wm_imgs, prompts_n = get_wm_imgs(n)

    steps_per_epoch = max(1, n // LORA_BATCH)
    epochs = max(60, TI_TARGET_STEPS // steps_per_epoch)

    out_dir = RUN / phase_id
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = RadioactiveConfig(
        model_id=LOCAL_MODEL,
        lora_epochs=epochs, lora_batch_size=LORA_BATCH,
        lora_lr=5e-4,           # TI typically uses higher LR
        num_inference_steps=INFER_STEPS, output_dir=str(out_dir),
        radio_delta=cmd.radio_delta, radio_warmup_frac=0.2,
    )
    from experiments.finetune_textual_inversion import TextualInversionFineTuner
    ft = TextualInversionFineTuner(cfg, placeholder_token="<wm-token>",
                                   initializer_token="object")
    p_clone = clone_pipe(pipe)
    t_train = time.time()
    p_clone, placeholder = ft.finetune(
        p_clone, images=wm_imgs, prompts=prompts_n,
        carrier_flat=carrier_flat.astype(np.float32),
    )
    print(f"  [train] {(time.time()-t_train)/60:.1f} min", flush=True)
    sus = ft.generate(p_clone, eval_prompts, n_images=N_EVAL)
    m = detect_and_log(phase_id, sus)
    ckpt.mark(phase_id, {
        "n": n, "epochs": epochs, "steps": epochs * steps_per_epoch,
        "lr": 5e-4, "placeholder_token": placeholder, "metrics": m.to_dict(),
        "note": "If AUC is near 0.5, this confirms the methodological "
                "boundary: WBI cannot absorb the radioactive bias when "
                "UNet is frozen and only a single token-embedding is trained.",
    })
    del p_clone; safe_gc()
    return ckpt.data["results"][phase_id]


# ─────────────────────────────────────────────────────────────────
#  Run selected phases
# ─────────────────────────────────────────────────────────────────
phase_funcs = {"c1": phase_c1, "c2": phase_c2, "c3": phase_c3}
for ph in cmd.phases:
    print(f"\n{'─'*72}\n  >>> Phase {ph.upper()}\n{'─'*72}", flush=True)
    _reset_accelerator()
    try:
        phase_funcs[ph]()
    except Exception as e:
        import traceback; traceback.print_exc()
        ckpt.mark(f"{ph}_error", {"error": str(e)})


# ─────────────────────────────────────────────────────────────────
#  Summary
# ─────────────────────────────────────────────────────────────────
print(f"\n{'='*72}\n  Fine-tuning coverage summary\n{'='*72}", flush=True)
for k, v in ckpt.data.get("results", {}).items():
    if isinstance(v, dict) and "metrics" in v:
        m = v["metrics"]
        print(f"  {k:<28}  AUC={m['auc']:.4f}  TPR@1%={m['tpr_at_fpr_001']:.2%}  "
              f"p={m['p_value']:.2e}", flush=True)
print(flush=True)
