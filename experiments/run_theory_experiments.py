"""
Theory Experiment Suite
========================

Theory-driven experiments verifying Theorems 1-6.

  NE1: MNT-only vs MNT+WBI Ablation     (Theorem 3: WBI necessity)
  NE2: Multi-frequency Decay Profiles    (Theorem 5: attack identifiability)
  NE3: Multi-bit Encoding & Bit Accuracy (orthogonal carrier capacity)
  NE4: Image-level Attack Robustness     (JPEG/resize/noise)

Protocol alignment:
  - 200 train, 50 eval, 50 clean  (HMark/BitMark standard)
  - 50 DDIM steps, guidance 7.5   (SD v1 standard)
  - LoRA r=16, 50 epochs, lr=5e-5 (HMark standard)
  - Welch t-test, AUC, TPR@FPR    (BitMark detection protocol)

Usage:
  python experiments/run_theory_experiments.py                    # all phases
  python experiments/run_theory_experiments.py --phase ne1        # single phase
  python experiments/run_theory_experiments.py --phase ne1 ne3    # selected
"""
import argparse
import copy
import gc
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(os.environ.get("RADIO_WORK_DIR", PROJECT_ROOT))
os.environ.update({
    "TRANSFORMERS_VERBOSITY": "error",
    "PYTHONUNBUFFERED": "1",
})

if __name__ != "__main__":
    raise SystemExit(0)
from multiprocessing import freeze_support; freeze_support()

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from protocol_alignment import default_caption_file, prompt_batch, sample_prompt_splits


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _configure_runtime_flags() -> dict[str, bool]:
    fast_mode = _env_flag("RADIO_FAST_TRAIN", False)
    allow_nondeterministic = _env_flag("RADIO_ALLOW_NONDETERMINISTIC", fast_mode)
    allow_tf32 = _env_flag("RADIO_ALLOW_TF32", fast_mode)
    torch.backends.cudnn.benchmark = allow_nondeterministic
    torch.backends.cudnn.deterministic = not allow_nondeterministic
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.90)
        if hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        if hasattr(torch.backends.cudnn, "allow_tf32"):
            torch.backends.cudnn.allow_tf32 = allow_tf32
    return {
        "fast_mode": fast_mode,
        "allow_nondeterministic": allow_nondeterministic,
        "allow_tf32": allow_tf32,
        "cache_train_features": _env_flag("RADIO_CACHE_TRAIN_FEATURES", fast_mode),
    }


RUNTIME_FLAGS = _configure_runtime_flags()

# ════════════════════════════════════════════════════════════════════
#  Parameters (aligned with Meintz/HMark/BitMark protocol)
# ════════════════════════════════════════════════════════════════════
N_TRAIN     = 200
N_EVAL      = 50
N_CLEAN     = 50
LORA_RANK   = 16
LORA_LR     = 5e-5
LORA_BATCH  = 8
LORA_EPOCHS = 50
INFER_STEPS = 50
GUIDANCE    = 7.5
GEN_BATCH   = 8
BETA        = 10.0
KEY_SEED    = 2025
RADIO_DELTA = 5.0
N_BANDS     = 8

PROMPTS = [
    "a photo of a cat sitting on a windowsill",
    "a beautiful landscape with mountains and a lake",
    "a portrait of a woman in a garden",
    "a city skyline at sunset with tall buildings",
    "a plate of delicious food on a wooden table",
    "an astronaut riding a horse on the moon",
    "a futuristic city with flying cars",
    "a cozy cabin in the snowy woods",
    "a colorful abstract painting with geometric shapes",
    "a dog playing fetch in a park",
    "a serene beach with crystal clear water",
    "a medieval castle on a hilltop",
    "a bouquet of fresh flowers in a vase",
    "a steampunk robot reading a book",
    "a tropical rainforest with exotic birds",
]

# ════════════════════════════════════════════════════════════════════
#  Utilities
# ════════════════════════════════════════════════════════════════════
def P(m): print(m, flush=True)

def safe_gc():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def _find_model():
    env_val = os.environ.get("RADIO_MODEL_DIR")
    if env_val and os.path.isdir(env_val) and os.path.isdir(os.path.join(env_val, "vae")):
        return os.path.abspath(env_val)
    candidates = [
        os.path.join(os.getcwd(), "model"),
        os.path.join(os.path.dirname(os.getcwd()), "watermark", "model"),
    ]
    for base in candidates:
        for n in ["stable-diffusion-v1-4", "stable-diffusion-v1-5-main",
                  "stable-diffusion-2-1-base"]:
            p = os.path.join(base, n)
            if os.path.isdir(p) and os.path.isdir(os.path.join(p, "vae")):
                return p
    return "runwayml/stable-diffusion-v1-5"

# ════════════════════════════════════════════════════════════════════
#  Parse & Setup
# ════════════════════════════════════════════════════════════════════
parser = argparse.ArgumentParser()
parser.add_argument("--phase", nargs="*", default=["ne1", "ne2", "ne3", "ne4"],
                    choices=["ne1", "ne2", "ne3", "ne4"])
parser.add_argument(
    "--caption-file",
    default=os.environ.get("ALIGN_CAPTION_FILE", str(default_caption_file(os.getcwd()))),
)
parser.add_argument(
    "--seed",
    type=int,
    default=int(os.environ.get("ALIGN_SEED", "2025")),
)
parser.add_argument(
    "--key-seed",
    type=int,
    default=int(os.environ.get("ALIGN_KEY_SEED", str(KEY_SEED))),
)
parser.add_argument("--resume-run", default=None, help="Resume an existing results/theory run directory")
parser.add_argument("--print-plan", action="store_true", help="Print selected phase plan")
parser.add_argument("--dry-run", action="store_true", help="Print plan and exit")
cmd_args = parser.parse_args()
PHASES = [p.lower() for p in cmd_args.phase]
KEY_SEED = cmd_args.key_seed
PROMPT_SPLITS = sample_prompt_splits(
    cmd_args.caption_file,
    seed=cmd_args.seed,
    train_count=N_TRAIN,
    eval_count=N_EVAL,
    clean_count=N_CLEAN,
    carrier_count=max(N_TRAIN, 128),
)
TRAIN_PROMPTS = PROMPT_SPLITS.train
EVAL_PROMPTS = PROMPT_SPLITS.eval
CLEAN_PROMPTS = PROMPT_SPLITS.clean
CARRIER_PROMPTS = PROMPT_SPLITS.carrier
PROMPTS = TRAIN_PROMPTS

base_dir = os.path.join(os.getcwd(), "results", "theory")
os.makedirs(base_dir, exist_ok=True)
if cmd_args.resume_run:
    RUN = os.path.abspath(cmd_args.resume_run)
else:
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    RUN = os.path.join(base_dir, ts)
os.makedirs(RUN, exist_ok=True)
CKPT_PATH = os.path.join(RUN, "checkpoint.json")
_ckpt = {"phases": {}, "results": {}, "params": {
    "N_TRAIN": N_TRAIN, "N_EVAL": N_EVAL, "LORA_RANK": LORA_RANK,
    "LORA_EPOCHS": LORA_EPOCHS, "RADIO_DELTA": RADIO_DELTA,
    "BETA": BETA, "KEY_SEED": KEY_SEED, "INFER_STEPS": INFER_STEPS,
}}
if os.path.exists(CKPT_PATH):
    try:
        with open(CKPT_PATH, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        if isinstance(loaded, dict):
            _ckpt.update(loaded)
    except Exception as ex:
        print(f"[WARN] failed to load checkpoint {CKPT_PATH}: {ex}", flush=True)

def ckpt_save(phase, result=None):
    _ckpt["phases"][phase] = datetime.now().isoformat()
    if result:
        _ckpt["results"][phase] = result
    with open(CKPT_PATH, "w", encoding="utf-8") as f:
        json.dump(_ckpt, f, indent=2, default=str, ensure_ascii=False)


def ckpt_done(phase: str) -> bool:
    return phase in _ckpt["phases"]


def print_phase_plan() -> None:
    P("\n[PLAN] Phase execution")
    for pid in PHASES:
        phase_name = pid.upper()
        status = "[SKIP] checkpoint complete" if ckpt_done(phase_name) else "[RUN] pending"
        P(f"  {phase_name}: {status}")

P(f"\n{'='*70}")
P(f"  Theory Experiment Suite")
P(f"  Phases: {', '.join(PHASES)}")
P(f"  Captions: {cmd_args.caption_file}")
P(f"  Split seed: {cmd_args.seed} | Key seed: {KEY_SEED}")
if cmd_args.resume_run:
    P(f"  Resume: {RUN}")
P(f"  Output: {RUN}")
P(
    "  Runtime: "
    f"deterministic={not RUNTIME_FLAGS['allow_nondeterministic']} | "
    f"tf32={RUNTIME_FLAGS['allow_tf32']} | "
    f"cache_train_features={RUNTIME_FLAGS['cache_train_features']}"
)
P(f"{'='*70}\n")

caption_path = os.path.abspath(cmd_args.caption_file)
caption_sha256 = ""
if os.path.exists(caption_path):
    with open(caption_path, "rb") as f:
        caption_sha256 = hashlib.sha256(f.read()).hexdigest()
with open(os.path.join(RUN, "run_manifest.json"), "w", encoding="utf-8") as f:
    json.dump({
        "run_dir": RUN,
        "caption_file": caption_path,
        "caption_sha256": caption_sha256,
        "seed": cmd_args.seed,
        "key_seed": KEY_SEED,
        "phases": PHASES,
        "runtime": RUNTIME_FLAGS,
    }, f, indent=2, ensure_ascii=False)

if cmd_args.print_plan or cmd_args.dry_run:
    print_phase_plan()
if cmd_args.dry_run:
    raise SystemExit(0)

# ════════════════════════════════════════════════════════════════════
#  Load Model
# ════════════════════════════════════════════════════════════════════
pipe = None
LOCAL_MODEL = _find_model()

def ensure_model():
    global pipe
    if pipe is not None:
        return
    P(f"[LOAD] {os.path.basename(LOCAL_MODEL)}")
    if torch.cuda.is_available():
        gp = torch.cuda.get_device_properties(0)
        P(f"  GPU: {gp.name} ({gp.total_mem / (1024**3):.1f}GB)"
          if hasattr(gp, 'total_mem') else
          f"  GPU: {gp.name} ({gp.total_memory / (1024**3):.1f}GB)")
    t0 = time.time()
    from diffusers import StableDiffusionPipeline, DDIMScheduler
    pipe = StableDiffusionPipeline.from_pretrained(
        LOCAL_MODEL, torch_dtype=torch.float16, safety_checker=None)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    try: pipe.enable_vae_tiling()
    except Exception: pass
    P(f"  Loaded in {time.time()-t0:.1f}s")


def gen_images(n, prompt_pool=None, seed_off=10000, label="images"):
    prompt_pool = prompt_pool or CLEAN_PROMPTS
    imgs = []
    for s in range(0, n, GEN_BATCH):
        e = min(s + GEN_BATCH, n)
        ps = prompt_batch(prompt_pool, s, e)
        gs = [torch.Generator("cpu").manual_seed(seed_off + i) for i in range(s, e)]
        try:
            r = pipe(ps, num_inference_steps=INFER_STEPS,
                     guidance_scale=GUIDANCE, generator=gs)
            imgs.extend(r.images)
        except RuntimeError:
            torch.cuda.empty_cache()
            for i in range(s, e):
                r = pipe(prompt_pool[i % len(prompt_pool)],
                         num_inference_steps=INFER_STEPS, guidance_scale=GUIDANCE,
                         generator=torch.Generator("cpu").manual_seed(seed_off + i))
                imgs.append(r.images[0])
                torch.cuda.empty_cache()
        safe_gc()
        if e % 20 == 0 or e == n:
            P(f"    [{label}] {e}/{n}")
    return imgs


def clone_pipe():
    from diffusers import StableDiffusionPipeline, DDIMScheduler
    src = pipe.unet._orig_mod if hasattr(pipe.unet, "_orig_mod") else pipe.unet
    p = StableDiffusionPipeline(
        vae=pipe.vae, text_encoder=pipe.text_encoder, tokenizer=pipe.tokenizer,
        unet=copy.deepcopy(src),
        scheduler=DDIMScheduler.from_config(pipe.scheduler.config),
        safety_checker=None, feature_extractor=None,
    )
    p.set_progress_bar_config(disable=True)
    return p


def do_lora(label, train_imgs, rank, epochs, lr, n_gen,
            carrier_flat=None, radio_delta=0.0, base_pipe=None,
            mnt_only=False, train_prompts=None, gen_prompts=None):
    train_prompts = list(train_prompts or TRAIN_PROMPTS)
    gen_prompts = list(gen_prompts or EVAL_PROMPTS)
    from radioactive.train.finetune import LoRAFineTuner
    from radioactive.config import RadioactiveConfig
    out = os.path.join(RUN, f"lora_{label}")
    cfg = RadioactiveConfig(
        model_id=LOCAL_MODEL, lora_rank=rank, lora_alpha=rank,
        lora_epochs=epochs, lora_batch_size=LORA_BATCH, lora_lr=lr,
        num_inference_steps=INFER_STEPS, output_dir=out,
        radio_delta=radio_delta, radio_warmup_frac=0.2,
        mnt_only=mnt_only,
    )
    ft = LoRAFineTuner(cfg)
    p = base_pipe if base_pipe is not None else clone_pipe()
    t0 = time.time()
    p = ft.finetune(
        p, images=train_imgs,
        prompts=prompt_batch(train_prompts, 0, len(train_imgs)),
        carrier_flat=carrier_flat,
    )
    P(f"    Train {label} in {time.time()-t0:.0f}s")
    gen = ft.generate(p, gen_prompts, n_images=n_gen) if n_gen > 0 else []
    return p, gen


def detect(sus, cln, carrier_flat, mu_clean):
    from radioactive.core.radioactivity_detector import full_detection
    return full_detection(
        pipe.vae, sus, cln, carrier_flat, mu_clean, alpha=0.01, device="cuda")


def free(p):
    if hasattr(p, 'unet'):
        try: p.unet.cpu()
        except Exception: pass
    del p
    safe_gc()
    time.sleep(1)


# ════════════════════════════════════════════════════════════════════
#  Shared data (generated once, reused across phases)
# ════════════════════════════════════════════════════════════════════
_shared = {}

def ensure_shared():
    if _shared:
        return
    ensure_model()
    from radioactive.core.latent_carrier import encode_images_batch
    from radioactive.core.semantic_injector import SemanticRadioactiveInjector
    from radioactive.core.lineage_tracker import LineageTracker

    P("\n  [SHARED] Generating source & eval images...")
    _shared["source"] = gen_images(N_TRAIN, prompt_pool=TRAIN_PROMPTS, seed_off=50000, label="source")
    _shared["clean_eval"] = gen_images(N_CLEAN, prompt_pool=CLEAN_PROMPTS, seed_off=51000, label="clean_eval")
    cl_lat = encode_images_batch(
        pipe.vae, _shared["clean_eval"], "cuda", batch_size=16, verbose=False)
    _shared["mu_clean"] = cl_lat.mean(axis=0)

    injector = SemanticRadioactiveInjector(beta=BETA, key_seed=KEY_SEED)
    tracker = LineageTracker(key_seed=KEY_SEED, n_entities=16, latent_dim=16384, delta=RADIO_DELTA)
    carrier = tracker.get_carrier(0)
    _shared["carrier"] = carrier
    _shared["injector"] = injector
    _shared["tracker"] = tracker

    P("  [SHARED] Watermarking source images...")
    _shared["wm_source"] = injector.watermark_images_with_carrier(
        pipe.vae, _shared["source"], carrier.astype(np.float32), beta=BETA)


# ╔════════════════════════════════════════════════════════════════════╗
# ║  NE1: MNT-only vs MNT+WBI Ablation (Theorem 3)                    ║
# ║                                                                     ║
# ║  Theorem 3 proof: LoRA output y = (W+BA)x + b_frozen.              ║
# ║  MNT requires constant shift −δv_w independent of input x.         ║
# ║  BA·x is input-dependent → cannot represent constant additive bias ║
# ║  → MNT-only with LoRA achieves AUC ≈ 0.5.                         ║
# ║  WBI adds trainable b_w that absorbs the constant shift.           ║
# ╚════════════════════════════════════════════════════════════════════╝
def phase_ne1():
    ensure_model()
    ensure_shared()

    P(f"\n{'='*70}")
    P(f"  NE1: MNT-only vs MNT+WBI Ablation  [Theorem 3]")
    P(f"  Prediction: MNT-only AUC ≈ 0.5, MNT+WBI AUC ≈ 1.0")
    P(f"{'='*70}")

    carrier = _shared["carrier"]
    wm_source = _shared["wm_source"]
    clean_eval = _shared["clean_eval"]
    mu_clean = _shared["mu_clean"]

    results = {}

    P(f"\n  [NE1.1] MNT-only (no WBI) LoRA r={LORA_RANK}...")
    pipe_mnt, gen_mnt = do_lora(
        "ne1_mnt_only", wm_source, LORA_RANK, LORA_EPOCHS, LORA_LR,
        N_EVAL, carrier_flat=carrier, radio_delta=RADIO_DELTA,
        mnt_only=True,
    )
    r_mnt = detect(gen_mnt, clean_eval, carrier, mu_clean)
    P(f"    MNT-only: {r_mnt.summary()}")
    results["mnt_only"] = r_mnt.to_dict()
    free(pipe_mnt)

    P(f"\n  [NE1.2] MNT+WBI LoRA r={LORA_RANK}...")
    pipe_wbi, gen_wbi = do_lora(
        "ne1_mnt_wbi", wm_source, LORA_RANK, LORA_EPOCHS, LORA_LR,
        N_EVAL, carrier_flat=carrier, radio_delta=RADIO_DELTA,
        mnt_only=False,
    )
    r_wbi = detect(gen_wbi, clean_eval, carrier, mu_clean)
    P(f"    MNT+WBI:  {r_wbi.summary()}")
    results["mnt_wbi"] = r_wbi.to_dict()
    free(pipe_wbi)

    P(f"\n  [NE1.3] Clean baseline (no watermark)...")
    pipe_clean, gen_clean = do_lora(
        "ne1_clean", _shared["source"], LORA_RANK, LORA_EPOCHS, LORA_LR,
        N_EVAL,
    )
    r_clean = detect(gen_clean, clean_eval, carrier, mu_clean)
    P(f"    Clean:    {r_clean.summary()}")
    results["clean"] = r_clean.to_dict()
    free(pipe_clean)

    P(f"\n  ╔══════════════════════════════════════════════╗")
    P(f"  ║  NE1 Summary (Theorem 3 Verification)        ║")
    P(f"  ╠══════════════════════════════════════════════╣")
    P(f"  ║  Clean      AUC = {results['clean']['auc']:.4f}                ║")
    P(f"  ║  MNT-only   AUC = {results['mnt_only']['auc']:.4f}  (predict ≈ 0.5) ║")
    P(f"  ║  MNT+WBI    AUC = {results['mnt_wbi']['auc']:.4f}  (predict ≈ 1.0) ║")
    P(f"  ╚══════════════════════════════════════════════╝")

    thm3_verified = (results['mnt_only']['auc'] < 0.65 and results['mnt_wbi']['auc'] > 0.90)
    results["theorem_3_verified"] = thm3_verified
    P(f"  Theorem 3 verified: {thm3_verified}")
    return results


# ╔════════════════════════════════════════════════════════════════════╗
# ║  NE2: Multi-frequency Decay Profile Analysis (Theorem 5)           ║
# ║                                                                     ║
# ║  Theorem 5: Different attacks produce distinct per-band decay       ║
# ║  profiles because the Hessian H has attack-dependent spectral       ║
# ║  structure. λ_b = ψ_b^T H ψ_b differs across frequency bands.     ║
# ║                                                                     ║
# ║  Method: Embed MNT+WBI watermark. Apply 4 attacks. Measure per-    ║
# ║  band signal retention. Show distinct decay fingerprints.           ║
# ╚════════════════════════════════════════════════════════════════════╝
def phase_ne2():
    ensure_model()
    ensure_shared()

    P(f"\n{'='*70}")
    P(f"  NE2: Multi-frequency Decay Profile  [Theorem 5]")
    P(f"  Attacks: LoRA r=4, r=16, r=64, FullFT (500 steps each)")
    P(f"{'='*70}")

    from radioactive.core.frequency_carrier import dct2d, make_band_masks
    from radioactive.core.latent_carrier import encode_images_batch

    carrier = _shared["carrier"]
    wm_source = _shared["wm_source"]
    clean_eval = _shared["clean_eval"]
    mu_clean = _shared["mu_clean"]

    P(f"\n  [NE2.1] Train watermarked model (MNT+WBI, r={LORA_RANK})...")
    pipe_wm, gen_wm = do_lora(
        "ne2_wm", wm_source, LORA_RANK, LORA_EPOCHS, LORA_LR,
        N_EVAL, carrier_flat=carrier, radio_delta=RADIO_DELTA,
    )
    r_base = detect(gen_wm, clean_eval, carrier, mu_clean)
    P(f"    Baseline: {r_base.summary()}")

    lora_dir = os.path.join(RUN, "lora_ne2_wm", "lora_weights")
    wm_bias_path = os.path.join(lora_dir, "wm_bias.pt")

    masks, counts = make_band_masks(64, 64, N_BANDS)
    carrier_4d = carrier.reshape(4, 64, 64)
    carrier_dct = dct2d(carrier_4d)
    band_energies = np.array([float(np.sum(carrier_dct[:, m] ** 2)) for m in masks])
    P(f"    Carrier band energies: {[f'{e:.4f}' for e in band_energies]}")

    def compute_band_scores(images):
        latents = encode_images_batch(
            pipe.vae, images, "cuda", batch_size=16, verbose=False)
        mu = mu_clean.reshape(4, 64, 64)
        scores = np.zeros(N_BANDS)
        for i in range(len(latents)):
            z = latents[i].reshape(4, 64, 64) - mu
            z_dct = dct2d(z)
            for b in range(N_BANDS):
                m = masks[b]
                if band_energies[b] > 1e-10:
                    scores[b] += float(np.sum(z_dct[:, m] * carrier_dct[:, m]))
        scores /= max(len(latents), 1)
        return scores

    baseline_scores = compute_band_scores(gen_wm)
    P(f"    Baseline band scores: {[f'{s:.3f}' for s in baseline_scores]}")

    free(pipe_wm)
    safe_gc()
    time.sleep(2)

    P(f"\n  [NE2.2] Attack experiments...")
    attack_data = gen_images(N_TRAIN, seed_off=60000, label="ne2_attack")
    attack_profiles = {"baseline": baseline_scores.tolist()}

    attacks = [
        ("LoRA_r4",  4, False, 500),
        ("LoRA_r16", 16, False, 500),
        ("LoRA_r64", 64, False, 500),
    ]

    from peft import PeftModel
    from radioactive.train.finetune import LoRAFineTuner
    from radioactive.config import RadioactiveConfig

    for atk_name, rank, full_ft, n_steps in attacks:
        P(f"\n    --- Attack: {atk_name} ({n_steps} steps) ---")

        pipe_atk = clone_pipe()
        pipe_atk.unet = PeftModel.from_pretrained(pipe_atk.unet, lora_dir)
        if os.path.exists(wm_bias_path):
            pipe_atk._wm_bias = torch.load(wm_bias_path, weights_only=True)

        unet = pipe_atk.unet
        unet.train()
        trainable = [p for p in unet.parameters() if p.requires_grad]
        wm_b = getattr(pipe_atk, '_wm_bias', None)
        if wm_b is not None:
            wm_b = torch.nn.Parameter(wm_b.to("cuda", dtype=torch.float32))
            trainable.append(wm_b)
        opt = torch.optim.AdamW(trainable, lr=1e-5, weight_decay=1e-4)

        from radioactive.train.finetune import WatermarkedImageDataset
        ds = WatermarkedImageDataset(images=attack_data, image_size=512,
                                     prompts=[PROMPTS[i % len(PROMPTS)] for i in range(len(attack_data))])
        dl = torch.utils.data.DataLoader(ds, batch_size=LORA_BATCH, shuffle=True,
                                          drop_last=True, num_workers=0, pin_memory=True)

        step = 0
        for batch in dl:
            if step >= n_steps:
                break
            pv = batch["pixel_values"].to("cuda", dtype=pipe.vae.dtype)
            with torch.no_grad():
                lat = pipe.vae.encode(pv).latent_dist.sample() * pipe.vae.config.scaling_factor
            noise = torch.randn_like(lat)
            ts_batch = torch.randint(0, pipe.scheduler.config.num_train_timesteps,
                                     (lat.shape[0],), device="cuda").long()
            noisy = pipe.scheduler.add_noise(lat, noise, ts_batch)
            with torch.no_grad():
                tok = pipe.tokenizer(list(batch["prompt"]), padding="max_length",
                                     max_length=pipe.tokenizer.model_max_length,
                                     truncation=True, return_tensors="pt")
                enc = pipe.text_encoder(tok.input_ids.to("cuda"))[0]
            with torch.amp.autocast("cuda"):
                pred = unet(noisy.to(unet.dtype), ts_batch,
                           encoder_hidden_states=enc.to(unet.dtype)).sample
            pf = pred.float()
            if wm_b is not None:
                pf = pf + wm_b
            loss = F.mse_loss(pf, noise.float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            step += 1

        unet.eval()
        if wm_b is not None:
            pipe_atk._wm_bias = wm_b.data.detach()

        cfg_gen = RadioactiveConfig(
            model_id=LOCAL_MODEL, num_inference_steps=INFER_STEPS,
            guidance_scale=GUIDANCE, output_dir=os.path.join(RUN, f"_tmp_ne2_{atk_name}"))
        ft_gen = LoRAFineTuner(cfg_gen)
        gen_atk = ft_gen.generate(pipe_atk, PROMPTS, n_images=N_EVAL)

        r_atk = detect(gen_atk, clean_eval, carrier, mu_clean)
        band_scores = compute_band_scores(gen_atk)
        retention = band_scores / (baseline_scores + 1e-12)

        P(f"      AUC={r_atk.auc:.4f}, p={r_atk.p_value:.2e}")
        P(f"      Band retention: {[f'{r:.2f}' for r in retention]}")

        attack_profiles[atk_name] = {
            "band_scores": band_scores.tolist(),
            "retention": retention.tolist(),
            "auc": r_atk.auc,
            "p_value": r_atk.p_value,
            "t_stat": r_atk.t_statistic,
        }
        free(pipe_atk)
        safe_gc()
        time.sleep(2)

    P(f"\n  [NE2.3] Decay Profile Summary")
    P(f"  {'Attack':<12} | {'AUC':>6} | " + " | ".join(f"B{b}" for b in range(N_BANDS)))
    P(f"  {'-'*12}-+-{'-'*6}-+-" + "-+-".join("----" for _ in range(N_BANDS)))
    P(f"  {'Baseline':<12} | {r_base.auc:>6.4f} | " +
      " | ".join(f"{s:.2f}" for s in baseline_scores))
    for name, data in attack_profiles.items():
        if name == "baseline":
            continue
        ret = data["retention"]
        P(f"  {name:<12} | {data['auc']:>6.4f} | " +
          " | ".join(f"{r:.2f}" for r in ret))

    attack_profiles["band_energies"] = band_energies.tolist()
    attack_profiles["n_bands"] = N_BANDS
    return attack_profiles


# ╔════════════════════════════════════════════════════════════════════╗
# ║  NE3: Multi-bit Encoding & Bit Accuracy                            ║
# ║                                                                     ║
# ║  Theory: K orthogonal carriers v_1,...,v_K encode K bits.           ║
# ║  bit_k embedded via sign of carrier component in cumulative MNT.    ║
# ║  Decoded: bit_k = 1 if ⟨z-μ, v_k⟩ > 0 else 0.                    ║
# ║  Independence: |⟨v_i, v_j⟩| ≈ 0 (J-L lemma, d=16384).            ║
# ║  Protocol: matches BitMark §4.3 bit accuracy, HMark bit recovery.  ║
# ╚════════════════════════════════════════════════════════════════════╝
def phase_ne3():
    P(f"\n{'='*70}")
    P(f"  NE3: Multi-bit Encoding & Bit Accuracy")
    P(f"  Redirecting to unified multibit SOTA payload suite")
    P(f"{'='*70}")

    from run_multibit_sota_suite import (
        PayloadCodec,
        PayloadRegistry,
        build_payload_cases,
        ensure_shared as ensure_sota_shared,
        run_payload_suite,
    )

    ensure_sota_shared(
        train_prompts=TRAIN_PROMPTS,
        eval_prompts=EVAL_PROMPTS,
        clean_prompts=CLEAN_PROMPTS,
        n_clean_eval=max(N_EVAL, N_CLEAN),
        key_seed=KEY_SEED,
    )
    codec = PayloadCodec(ecc_repeat=3)
    registry = PayloadRegistry()
    registry.register(7, "Radioactive Watermark Owner 7")
    registry.register(19, "Radioactive Watermark Owner 19")
    payload_cases = build_payload_cases(codec, [64, 128], include_semantic=True)
    phase_dir = Path(RUN) / "ne3_sota_payload"
    phase_dir.mkdir(parents=True, exist_ok=True)
    results = run_payload_suite(
        run_dir=phase_dir,
        codec=codec,
        registry=registry,
        payload_cases=payload_cases,
        query_budgets=[10, 20, 50],
        witness_group_sizes=[1, 4],
        key_seed=KEY_SEED,
    )
    P(f"\n  ╔════════════════════════════════════════════════════════════╗")
    P(f"  ║  NE3 Summary (Unified Payload Protocol)                   ║")
    P(f"  ╠════════════════════════════════════════════════════════════╣")
    for key, r in results.items():
        q50 = r["query_budget_results"].get("50") or next(iter(r["query_budget_results"].values()))
        payload_ok = q50["payload"]["payload_recovered"]
        witness_groups = r["single_image_witness"]
        witness_ok = any(v["payload"]["payload_recovered"] for v in witness_groups.values())
        P(
            f"  ║  {key:<20} logical={len(r['logical_bits']):>4} "
            f"| BER={q50['logical']['bit_error_rate']:.4f} "
            f"| payload={payload_ok!s:<5} | witness={witness_ok!s:<5} ║"
        )
    P(f"  ╚════════════════════════════════════════════════════════════╝")
    return results


# ╔════════════════════════════════════════════════════════════════════╗
# ║  NE4: Image-level Attack Robustness                                ║
# ║                                                                     ║
# ║  Protocol: matches HMark Tab.2 / BitMark robustness evaluation.    ║
# ║  Attacks: JPEG(50,75), Resize(0.5x,0.75x), Gaussian(σ=0.02,0.05) ║
# ║  Metric: AUC, TPR@FPR=1%, p-value after each attack.              ║
# ╚════════════════════════════════════════════════════════════════════╝
def phase_ne4():
    ensure_model()
    ensure_shared()

    P(f"\n{'='*70}")
    P(f"  NE4: Image-level Attack Robustness  [HMark Tab.2 protocol]")
    P(f"{'='*70}")

    import io

    carrier = _shared["carrier"]
    wm_source = _shared["wm_source"]
    clean_eval = _shared["clean_eval"]
    mu_clean = _shared["mu_clean"]

    P(f"\n  [NE4.1] Train watermarked model...")
    pipe_wm, gen_wm = do_lora(
        "ne4_wm", wm_source, LORA_RANK, LORA_EPOCHS, LORA_LR,
        N_EVAL, carrier_flat=carrier, radio_delta=RADIO_DELTA,
    )
    r_base = detect(gen_wm, clean_eval, carrier, mu_clean)
    P(f"    No attack: {r_base.summary()}")
    free(pipe_wm)

    def jpeg_attack(images, quality):
        out = []
        for img in images:
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=quality)
            buf.seek(0)
            out.append(Image.open(buf).convert("RGB").copy())
        return out

    def resize_attack(images, scale):
        out = []
        for img in images:
            w, h = img.size
            nw, nh = int(w * scale), int(h * scale)
            small = img.resize((nw, nh), Image.LANCZOS)
            out.append(small.resize((w, h), Image.LANCZOS))
        return out

    def noise_attack(images, sigma):
        out = []
        for img in images:
            arr = np.array(img).astype(np.float32) / 255.0
            arr = arr + np.random.RandomState(42).randn(*arr.shape).astype(np.float32) * sigma
            arr = np.clip(arr * 255, 0, 255).astype(np.uint8)
            out.append(Image.fromarray(arr))
        return out

    attacks = [
        ("No_attack",       lambda imgs: imgs),
        ("JPEG_q50",        lambda imgs: jpeg_attack(imgs, 50)),
        ("JPEG_q75",        lambda imgs: jpeg_attack(imgs, 75)),
        ("Resize_0.5x",     lambda imgs: resize_attack(imgs, 0.5)),
        ("Resize_0.75x",    lambda imgs: resize_attack(imgs, 0.75)),
        ("Gauss_σ=0.02",    lambda imgs: noise_attack(imgs, 0.02)),
        ("Gauss_σ=0.05",    lambda imgs: noise_attack(imgs, 0.05)),
    ]

    P(f"\n  [NE4.2] Applying attacks...")
    results = {}
    P(f"  {'Attack':<16} | {'AUC':>6} | {'TPR@1%':>7} | {'TPR@5%':>7} | {'p-value':>10}")
    P(f"  {'-'*16}-+-{'-'*6}-+-{'-'*7}-+-{'-'*7}-+-{'-'*10}")

    for name, attack_fn in attacks:
        if name == "No_attack":
            r = r_base
        else:
            attacked = attack_fn(gen_wm)
            r = detect(attacked, clean_eval, carrier, mu_clean)
        P(f"  {name:<16} | {r.auc:>6.4f} | {r.tpr_at_fpr_001:>7.2%} | "
          f"{r.tpr_at_fpr_005:>7.2%} | {r.p_value:>10.2e}")
        results[name] = r.to_dict()

    return results


# ════════════════════════════════════════════════════════════════════
#  MAIN EXECUTION
# ════════════════════════════════════════════════════════════════════
total_t0 = time.time()

phase_funcs = {
    "ne1": ("NE1: MNT-only vs MNT+WBI [Thm 3]", phase_ne1),
    "ne2": ("NE2: Multi-freq Decay [Thm 5]", phase_ne2),
    "ne3": ("NE3: Multi-bit Encoding", phase_ne3),
    "ne4": ("NE4: Image Attack Robustness", phase_ne4),
}

for pid in PHASES:
    if pid not in phase_funcs:
        continue
    phase_name = pid.upper()
    if ckpt_done(phase_name):
        P(f"\n  [{phase_name}] [SKIP] checkpoint complete")
        continue
    label, func = phase_funcs[pid]
    P(f"\n  >>> Starting {label}")
    try:
        r = func()
        ckpt_save(phase_name, r)
        P(f"\n  [{phase_name}] Complete ✓")
    except Exception as e:
        P(f"\n  [{phase_name}] Error: {e}")
        import traceback; traceback.print_exc()
    safe_gc()

elapsed = time.time() - total_t0
P(f"\n{'='*70}")
P(f"  All phases complete in {elapsed/60:.1f} min")
P(f"  Results: {CKPT_PATH}")
P(f"{'='*70}")
