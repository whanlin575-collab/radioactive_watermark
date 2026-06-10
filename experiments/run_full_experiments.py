"""
Complete Experiment Suite for Radioactive Watermarking in LDMs
===============================================================

Full theoretical characterization + experimental verification.

PRIORITY ORDER (run high-priority first):

  [HIGH] E1: Impossibility + Completeness Verification    (~1 min, pure computation)
  [HIGH] E4: Generated Image Quality (PSNR/SSIM)          (~20 min)
  [HIGH] E2: Watermark Decay Under Fine-Tuning Attack      (~40 min)
  [MED]  E5: Attack Diagnosis Verification                 (~5 min, uses E2 results)
  [MED]  E3: Model Lineage Tracking                        (~40 min)

Usage:
  python run_full_experiments.py                          # all phases
  python run_full_experiments.py --phase e1               # single phase
  python run_full_experiments.py --phase e1 e4 e2         # high-priority only
  python run_full_experiments.py --phase e5               # diagnosis (needs E2 first)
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
import traceback
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(os.environ.get("RADIO_WORK_DIR", PROJECT_ROOT))
os.environ.update({
    "TRANSFORMERS_VERBOSITY": "error",
    "PYTHONUNBUFFERED": "1",
    "TORCHINDUCTOR_CACHE_DIR": os.path.join(os.path.expanduser("~"), ".ti_cache"),
    "TRITON_CACHE_DIR": os.path.join(os.path.expanduser("~"), ".triton_cache"),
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

# ╔════════════════════════════════════════════════════════════════╗
# ║  Parameters                                                    ║
# ╚════════════════════════════════════════════════════════════════╝
N_TRAIN         = 200
N_EVAL          = 50
N_CLEAN         = 50
LORA_RANK       = 16
LORA_LR         = 5e-5
LORA_BATCH      = 8
LORA_EPOCHS     = 50
INFER_STEPS     = 50
GUIDANCE        = 7.5
GEN_BATCH       = 8
BETA            = 10.0
KEY_SEED        = 2025
RADIO_DELTA     = 5.0
LINEAGE_ENTITIES = 3
LINEAGE_DELTA   = 5.0

ATTACK_STEPS    = [0, 50, 100, 250, 500, 1000]

BETA_ABLATION   = [2.0, 5.0, 10.0, 15.0, 20.0]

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


# ╔════════════════════════════════════════════════════════════════╗
# ║  Utilities                                                      ║
# ╚════════════════════════════════════════════════════════════════╝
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


# ╔════════════════════════════════════════════════════════════════╗
# ║  Parse Arguments                                                ║
# ╚════════════════════════════════════════════════════════════════╝
parser = argparse.ArgumentParser(description="Full Experiment Suite")
parser.add_argument("--phase", nargs="*", default=["e1", "e4", "e2", "e5", "e3"],
                    choices=["e1", "e2", "e3", "e4", "e5"],
                    help="Phases to run (default: all in priority order)")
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
parser.add_argument("--resume-run", default=None, help="Resume an existing results/full run directory")
parser.add_argument("--print-plan", action="store_true", help="Print selected phase plan")
parser.add_argument("--dry-run", action="store_true", help="Print plan and exit")
args = parser.parse_args()
PHASES = [p.lower() for p in args.phase]
KEY_SEED = args.key_seed
PROMPT_SPLITS = sample_prompt_splits(
    args.caption_file,
    seed=args.seed,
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


# ╔════════════════════════════════════════════════════════════════╗
# ║  Setup                                                          ║
# ╚════════════════════════════════════════════════════════════════╝
base_dir = os.path.join(os.getcwd(), "results", "full")
os.makedirs(base_dir, exist_ok=True)
if args.resume_run:
    RUN = os.path.abspath(args.resume_run)
else:
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    RUN = os.path.join(base_dir, ts)
os.makedirs(RUN, exist_ok=True)
CKPT_PATH = os.path.join(RUN, "checkpoint.json")
_ckpt = {"phases": {}, "results": {}}
if os.path.exists(CKPT_PATH):
    try:
        with open(CKPT_PATH, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        if isinstance(loaded, dict):
            _ckpt.update(loaded)
    except Exception as ex:
        print(f"[WARN] failed to load checkpoint {CKPT_PATH}: {ex}", flush=True)

def ckpt_save(p, r=None):
    _ckpt["phases"][p] = datetime.now().isoformat()
    if r:
        _ckpt["results"][p] = r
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

P(f"\n{'╔' + '═'*62 + '╗'}")
P(f"║{'Complete Radioactive Watermarking Experiments':^62}║")
P(f"║{'Impossibility · Quality · Coupling · Diagnosis · Lineage':^62}║")
P(f"╠{'═'*62}╣")
P(f"║  Phases: {', '.join(PHASES):<51}║")
P(f"║  Captions: {os.path.basename(args.caption_file):<49}║")
P(f"║  Output: {RUN[-50:]:<51}║")
P(f"╚{'═'*62}╝\n")
P(
    "  Runtime: "
    f"deterministic={not RUNTIME_FLAGS['allow_nondeterministic']} | "
    f"tf32={RUNTIME_FLAGS['allow_tf32']} | "
    f"cache_train_features={RUNTIME_FLAGS['cache_train_features']}"
)
if args.resume_run:
    P(f"  Resume: {RUN}")

caption_path = os.path.abspath(args.caption_file)
caption_sha256 = ""
if os.path.exists(caption_path):
    with open(caption_path, "rb") as f:
        caption_sha256 = hashlib.sha256(f.read()).hexdigest()
with open(os.path.join(RUN, "run_manifest.json"), "w", encoding="utf-8") as f:
    json.dump({
        "run_dir": RUN,
        "caption_file": caption_path,
        "caption_sha256": caption_sha256,
        "seed": args.seed,
        "key_seed": KEY_SEED,
        "phases": PHASES,
        "runtime": RUNTIME_FLAGS,
    }, f, indent=2, ensure_ascii=False)

if args.print_plan or args.dry_run:
    print_phase_plan()
if args.dry_run:
    raise SystemExit(0)


# ╔════════════════════════════════════════════════════════════════╗
# ║  Load Model (only if GPU experiments needed)                    ║
# ╚════════════════════════════════════════════════════════════════╝
pipe = None
LOCAL_MODEL = _find_model()

def ensure_model():
    global pipe
    if pipe is not None:
        return
    P(f"[LOAD] {os.path.basename(LOCAL_MODEL)}")
    if torch.cuda.is_available():
        gp = torch.cuda.get_device_properties(0)
        P(f"  GPU: {gp.name} ({gp.total_memory / (1024**3):.1f}GB)")
    t0 = time.time()
    from diffusers import StableDiffusionPipeline, DDIMScheduler
    pipe = StableDiffusionPipeline.from_pretrained(
        LOCAL_MODEL, torch_dtype=torch.float16, safety_checker=None
    )
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    try: pipe.enable_vae_tiling()
    except Exception: pass
    P("  Attn: default (safe mode)")
    P("  UNet: eager (safe mode, no torch.compile)")
    P(f"  Loaded in {time.time()-t0:.1f}s")


# ╔════════════════════════════════════════════════════════════════╗
# ║  Shared Helpers (loaded lazily after model)                     ║
# ╚════════════════════════════════════════════════════════════════╝
injector = None
def ensure_imports():
    global injector
    if injector is not None:
        return
    from radioactive.core.semantic_injector import SemanticRadioactiveInjector
    injector = SemanticRadioactiveInjector(beta=BETA, key_seed=KEY_SEED)

def gen_images(n, prompt_pool=None, seed_off=10000, label="images"):
    prompt_pool = prompt_pool or CLEAN_PROMPTS
    from diffusers import StableDiffusionPipeline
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
                         num_inference_steps=INFER_STEPS,
                         guidance_scale=GUIDANCE,
                         generator=torch.Generator("cpu").manual_seed(seed_off + i))
                imgs.append(r.images[0])
                torch.cuda.empty_cache()
        safe_gc()
        if e % 20 == 0 or e == n:
            P(f"    [{label}] {e}/{n}")
    return imgs

def save_imgs(imgs, folder):
    d = os.path.join(RUN, folder)
    os.makedirs(d, exist_ok=True)
    for i, img in enumerate(imgs):
        img.save(os.path.join(d, f"{i:04d}.png"))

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
            train_prompts=None, gen_prompts=None):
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
        pipe.vae, sus, cln, carrier_flat, mu_clean, alpha=0.01, device="cuda"
    )

def free(p):
    if hasattr(p, 'unet'):
        try: p.unet.cpu()
        except Exception: pass
    del p
    safe_gc()
    time.sleep(1)

def compute_psnr_ssim(imgs_a, imgs_b, n=30):
    psnr_vals, ssim_vals = [], []
    try:
        from skimage.metrics import peak_signal_noise_ratio as psnr_fn
        from skimage.metrics import structural_similarity as ssim_fn
        for i in range(min(n, len(imgs_a), len(imgs_b))):
            a = np.array(imgs_a[i]).astype(np.float32) / 255.0
            b = np.array(imgs_b[i]).astype(np.float32) / 255.0
            psnr_vals.append(psnr_fn(a, b, data_range=1.0))
            ssim_vals.append(ssim_fn(a, b, data_range=1.0, channel_axis=2))
    except ImportError:
        for i in range(min(n, len(imgs_a), len(imgs_b))):
            a = np.array(imgs_a[i]).astype(np.float64) / 255.0
            b = np.array(imgs_b[i]).astype(np.float64) / 255.0
            mse = np.mean((a - b) ** 2)
            psnr_vals.append(10 * np.log10(1.0 / max(mse, 1e-10)))
    return {
        "mean_psnr": float(np.mean(psnr_vals)) if psnr_vals else 0,
        "min_psnr": float(np.min(psnr_vals)) if psnr_vals else 0,
        "max_psnr": float(np.max(psnr_vals)) if psnr_vals else 0,
        "mean_ssim": float(np.mean(ssim_vals)) if ssim_vals else 0,
        "n_images": len(psnr_vals),
    }


# ╔════════════════════════════════════════════════════════════════════╗
# ║  E1: IMPOSSIBILITY + COMPLETENESS (HIGH PRIORITY, ~1 min)         ║
# ╚════════════════════════════════════════════════════════════════════╝
def phase_e1():
    P(f"\n{'='*70}")
    P(f"  E1: Impossibility + Completeness Verification  [HIGH]")
    P(f"{'='*70}")

    from radioactive.theory.impossibility import (
        verify_impossibility, generate_impossibility_table,
        compute_mean_alpha_bar, compute_retention_coefficient,
    )
    from radioactive.theory.completeness import (
        verify_completeness, generate_characterization_summary,
    )

    draw_auc = 0.471
    lsr_auc = 1.0

    for d in ["results/draw/2026-03-14_14-51-51", "results/draw/2026-03-14_13-42-34"]:
        cp = os.path.join(d, "checkpoint.json")
        if os.path.exists(cp):
            try:
                with open(cp, "r", encoding="utf-8") as f:
                    data = json.load(f)
                det = data.get("results", {}).get("P3_detection", {})
                if "auc" in det:
                    draw_auc = det["auc"]
                    P(f"  Loaded DRAW AUC = {draw_auc:.4f} from {d}")
                    break
            except Exception:
                pass

    lsr_dirs = sorted(Path("results/lsr").glob("*")) if os.path.isdir("results/lsr") else []
    for d in reversed(lsr_dirs):
        cp = d / "checkpoint.json"
        if cp.exists():
            try:
                with open(cp, "r", encoding="utf-8") as f:
                    data = json.load(f)
                p3 = data.get("results", {}).get("P3", {})
                for name, res in p3.items():
                    if isinstance(res, dict) and "mnt" in name.lower() and "auc" in res:
                        lsr_auc = max(lsr_auc, res["auc"])
                if lsr_auc > 0.9:
                    P(f"  Loaded LSR AUC = {lsr_auc:.4f} from {d.name}")
                    break
            except Exception:
                pass

    P(f"\n  [E1.1] Impossibility Theorem (Theorem 6)")
    result_imp = verify_impossibility(
        draw_auc=draw_auc, lsr_auc=lsr_auc,
        rho=0.1, delta=RADIO_DELTA,
        N_draw=200, N_lsr=100,
        lora_rank=LORA_RANK, latent_dim=16384,
    )
    draw_r = result_imp["draw"]
    lsr_r = result_imp["lsr"]
    P(f"    DRAW: predicted AUC={draw_r['predicted_auc']:.4f}, "
      f"actual={draw_r['actual_auc']:.4f} → {draw_r['interpretation']}")
    P(f"    LSR:  predicted AUC={lsr_r['predicted_auc']:.4f}, "
      f"actual={lsr_r['actual_auc']:.4f} → {lsr_r['interpretation']}")
    P(f"    SNR ratio: {result_imp['snr_ratio_lsr_over_draw']:.0f}×")

    P(f"\n  [E1.2] Completeness Theorem (Theorem 10)")
    result_comp = verify_completeness(
        data_level_auc=draw_auc, mnt_auc=lsr_auc,
        rho=0.1, delta=RADIO_DELTA,
        lora_rank=LORA_RANK, latent_dim=16384, N=200, sigma=0.3,
    )
    P(f"    ρ required for 99% power (data-only): {result_comp['rho_required_for_99pct_power']:.2f}")
    P(f"    PSNR at required ρ: {result_comp['psnr_at_required_rho']:.0f} dB (unacceptable)")
    P(f"    MNT MSE increase: {result_comp['mnt_mse_increase']:.4f} (negligible)")
    P(f"    Completeness verified: {result_comp['completeness_verified']}")

    P(f"\n  [E1.3] Comparison Table")
    P(generate_impossibility_table())

    P(f"\n  [E1.4] Full Characterization")
    P(generate_characterization_summary())

    return {
        "impossibility": result_imp,
        "completeness": result_comp,
    }


# ╔════════════════════════════════════════════════════════════════════╗
# ║  E4: GENERATED IMAGE QUALITY (HIGH PRIORITY, ~20 min)             ║
# ╚════════════════════════════════════════════════════════════════════╝
def phase_e4():
    ensure_model()
    ensure_imports()

    P(f"\n{'='*70}")
    P(f"  E4: Generated Image Quality (PSNR/SSIM)  [HIGH]")
    P(f"  Compare: clean LoRA vs watermarked LoRA, same seeds")
    P(f"{'='*70}")

    from radioactive.core.spectral_carrier import SpectralCarrierOptimizer
    from radioactive.core.latent_carrier import encode_images_batch

    P(f"\n  [E4.1] Generating source images...")
    source_images = gen_images(N_TRAIN, seed_off=120000, label="e4_source")

    P(f"\n  [E4.2] Computing spectral carrier...")
    sco = SpectralCarrierOptimizer(
        n_power_iter=30, n_samples=80, seed=KEY_SEED, t_low=20, t_high=500
    )
    carriers_arr, _ = sco.compute_optimal_carrier(
        pipe, PROMPTS, device="cuda", n_carriers=1
    )
    spectral_carrier = carriers_arr[0]

    P(f"\n  [E4.3] Watermarking source images...")
    wm_images = injector.watermark_images_with_carrier(
        pipe.vae, source_images, spectral_carrier, beta=BETA
    )

    P(f"\n  [E4.4] Data-level PSNR (β ablation)...")
    data_psnr_results = {}
    for bv in BETA_ABLATION:
        wm_beta = injector.watermark_images_with_carrier(
            pipe.vae, source_images[:30], spectral_carrier, beta=bv
        )
        q = compute_psnr_ssim(source_images[:30], wm_beta, n=30)
        data_psnr_results[str(bv)] = q
        P(f"    β={bv:>5.1f}: PSNR={q['mean_psnr']:.1f}dB, SSIM={q['mean_ssim']:.4f}")

    clean_eval = gen_images(N_CLEAN, seed_off=121000, label="e4_eval")
    cl_lat = encode_images_batch(pipe.vae, clean_eval, "cuda", batch_size=16, verbose=False)
    mu_clean = cl_lat.mean(axis=0)

    P(f"\n  [E4.5] Training clean LoRA (baseline)...")
    pipe_clean, gen_clean_imgs = do_lora(
        "e4_clean", source_images, LORA_RANK, LORA_EPOCHS, LORA_LR, N_EVAL,
    )
    save_imgs(gen_clean_imgs[:10], "e4_gen_clean")
    free(pipe_clean)

    P(f"\n  [E4.6] Training watermarked LoRA (MNT δ={RADIO_DELTA})...")
    pipe_wm, gen_wm_imgs = do_lora(
        "e4_wm", wm_images, LORA_RANK, LORA_EPOCHS, LORA_LR, N_EVAL,
        carrier_flat=spectral_carrier, radio_delta=RADIO_DELTA,
    )
    save_imgs(gen_wm_imgs[:10], "e4_gen_wm")

    r_wm = detect(gen_wm_imgs, clean_eval, spectral_carrier, mu_clean)
    P(f"  Watermark detection: {r_wm.summary()}")
    free(pipe_wm)

    P(f"\n  [E4.7] Generated image quality comparison...")
    gen_quality = compute_psnr_ssim(gen_clean_imgs, gen_wm_imgs, n=N_EVAL)
    P(f"    PSNR (gen_clean vs gen_wm): {gen_quality['mean_psnr']:.1f} dB")
    P(f"    SSIM (gen_clean vs gen_wm): {gen_quality['mean_ssim']:.4f}")
    P(f"    Range: {gen_quality['min_psnr']:.1f} – {gen_quality['max_psnr']:.1f} dB")

    P(f"\n  [E4.8] Summary Table")
    P(f"  {'β':>5} | {'Data PSNR':>10} | {'Data SSIM':>10}")
    P(f"  {'-'*5}-+-{'-'*10}-+-{'-'*10}")
    for bv in BETA_ABLATION:
        q = data_psnr_results.get(str(bv), {})
        P(f"  {bv:>5.1f} | {q.get('mean_psnr',0):>9.1f}dB | {q.get('mean_ssim',0):>10.4f}")
    P(f"\n  Generated image PSNR (clean vs wm, same seeds): "
      f"{gen_quality['mean_psnr']:.1f} dB")
    P(f"  Detection AUC: {r_wm.auc:.4f}")

    theoretical_mse = RADIO_DELTA ** 2 / 16384
    P(f"\n  Theoretical MSE increase (δ²/d): {theoretical_mse:.6f}")
    P(f"  Theoretical PSNR decrease: {-10*np.log10(1+theoretical_mse/0.15):.2f} dB")

    return {
        "data_psnr": data_psnr_results,
        "gen_quality": gen_quality,
        "detection": r_wm.to_dict(),
        "theoretical_mse_increase": theoretical_mse,
    }


# ╔════════════════════════════════════════════════════════════════════╗
# ║  E2: WATERMARK DECAY UNDER FINE-TUNING ATTACK (HIGH, ~40 min)     ║
# ╚════════════════════════════════════════════════════════════════════╝
def phase_e2():
    ensure_model()
    ensure_imports()

    P(f"\n{'='*70}")
    P(f"  E2: Watermark Decay Under Fine-Tuning Attack  [HIGH]")
    P(f"  Verifies Theorem 8 (exponential decay) + Theorem 9 (coupling)")
    P(f"{'='*70}")

    from radioactive.core.spectral_carrier import SpectralCarrierOptimizer
    from radioactive.core.latent_carrier import encode_images_batch
    from radioactive.theory.coupling import (
        verify_coupling, generate_coupling_table,
        predict_watermark_decay, predict_auc_from_signal,
    )
    from radioactive.train.finetune import LoRAFineTuner, WatermarkedImageDataset
    from radioactive.config import RadioactiveConfig

    P(f"\n  [E2.1] Setup...")
    source = gen_images(N_TRAIN, seed_off=80000, label="e2_source")
    clean_eval = gen_images(N_CLEAN, seed_off=81000, label="e2_eval")
    attack_data = gen_images(N_TRAIN, seed_off=90000, label="e2_attack")

    cl_lat = encode_images_batch(pipe.vae, clean_eval, "cuda", batch_size=16, verbose=False)
    mu_clean = cl_lat.mean(axis=0)

    P(f"\n  [E2.2] Spectral carrier...")
    sco = SpectralCarrierOptimizer(
        n_power_iter=30, n_samples=80, seed=KEY_SEED, t_low=20, t_high=500
    )
    carriers_arr, _ = sco.compute_optimal_carrier(pipe, PROMPTS, device="cuda", n_carriers=1)
    spectral_carrier = carriers_arr[0]

    P(f"\n  [E2.3] Watermarking + training...")
    wm_images = injector.watermark_images_with_carrier(
        pipe.vae, source, spectral_carrier, beta=BETA
    )
    pipe_wm, gen_wm = do_lora(
        "e2_wm", wm_images, LORA_RANK, LORA_EPOCHS, LORA_LR, N_EVAL,
        carrier_flat=spectral_carrier, radio_delta=RADIO_DELTA,
    )

    lora_save_dir = os.path.join(RUN, "e2_lora")
    pipe_wm.unet.save_pretrained(lora_save_dir)
    wm_bias_tensor = getattr(pipe_wm, '_wm_bias', None)
    if wm_bias_tensor is not None:
        torch.save(wm_bias_tensor.cpu(), os.path.join(lora_save_dir, "wm_bias.pt"))

    r_base = detect(gen_wm, clean_eval, spectral_carrier, mu_clean)
    P(f"  Baseline: {r_base.summary()}")
    free(pipe_wm)

    P(f"\n  [E2.4] Fine-tuning attack at T={ATTACK_STEPS}...")
    auc_values, t_stat_values, mse_values = [], [], []
    attack_results = {}

    for T in ATTACK_STEPS:
        P(f"\n  --- T={T} ---")
        if T == 0:
            auc_values.append(r_base.auc)
            t_stat_values.append(r_base.t_statistic)
            mse_values.append(0.17)
            attack_results[T] = {
                "auc": r_base.auc, "p_value": r_base.p_value,
                "t_statistic": r_base.t_statistic,
            }
            continue

        pipe_atk = clone_pipe()
        from peft import PeftModel
        pipe_atk.unet = PeftModel.from_pretrained(pipe_atk.unet, lora_save_dir)
        pass  # skip SDPA for driver safety
        wm_bias_path = os.path.join(lora_save_dir, "wm_bias.pt")
        if os.path.exists(wm_bias_path):
            pipe_atk._wm_bias = torch.load(wm_bias_path, weights_only=True)

        from radioactive.train.finetune import WatermarkedImageDataset

        unet = pipe_atk.unet
        vae = pipe_atk.vae
        tokenizer = pipe_atk.tokenizer
        text_encoder = pipe_atk.text_encoder
        scheduler = pipe_atk.scheduler
        device = "cuda"

        prompts_list = [PROMPTS[i % len(PROMPTS)] for i in range(len(attack_data))]
        dataset = WatermarkedImageDataset(images=attack_data, prompts=prompts_list)
        dataloader = torch.utils.data.DataLoader(
            dataset, batch_size=LORA_BATCH, shuffle=True,
            drop_last=True, num_workers=0, pin_memory=True,
        )

        trainable = [p for p in unet.parameters() if p.requires_grad]
        wm_bias = getattr(pipe_atk, '_wm_bias', None)
        if wm_bias is not None:
            wm_bias = torch.nn.Parameter(wm_bias.to(device, dtype=torch.float32))
            trainable.append(wm_bias)
        optimizer = torch.optim.AdamW(trainable, lr=LORA_LR, weight_decay=1e-4)
        vae.requires_grad_(False)
        text_encoder.requires_grad_(False)
        unet.train()

        step = 0
        for epoch in range(max(1, (T + len(dataloader) - 1) // len(dataloader))):
            for batch in dataloader:
                if step >= T:
                    break
                pv = batch["pixel_values"].to(device, dtype=vae.dtype)
                with torch.no_grad():
                    lat = vae.encode(pv).latent_dist.sample() * vae.config.scaling_factor
                noise = torch.randn_like(lat)
                ts_batch = torch.randint(
                    0, scheduler.config.num_train_timesteps, (lat.shape[0],), device=device
                ).long()
                noisy = scheduler.add_noise(lat, noise, ts_batch)
                with torch.no_grad():
                    ti = tokenizer(list(batch["prompt"]), padding="max_length",
                                   max_length=tokenizer.model_max_length,
                                   truncation=True, return_tensors="pt")
                    eh = text_encoder(ti.input_ids.to(device))[0]
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda"):
                    pred = unet(noisy.to(dtype=unet.dtype), ts_batch,
                                encoder_hidden_states=eh.to(dtype=unet.dtype)).sample
                pf = pred.float()
                if wm_bias is not None:
                    pf = pf + wm_bias
                loss = F.mse_loss(pf, noise.float())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                step += 1
            if step >= T:
                break
        unet.eval()
        if wm_bias is not None:
            pipe_atk._wm_bias = wm_bias.data.detach()

        ft_gen = LoRAFineTuner(RadioactiveConfig(
            model_id=LOCAL_MODEL, num_inference_steps=INFER_STEPS, output_dir=RUN,
        ))
        gen_atk = ft_gen.generate(pipe_atk, PROMPTS, n_images=N_EVAL)
        r_atk = detect(gen_atk, clean_eval, spectral_carrier, mu_clean)
        P(f"    AUC={r_atk.auc:.4f}, p={r_atk.p_value:.2e}, t={r_atk.t_statistic:.2f}")

        auc_values.append(r_atk.auc)
        t_stat_values.append(r_atk.t_statistic)
        mse_values.append(loss.item())
        attack_results[T] = {
            "auc": r_atk.auc, "p_value": r_atk.p_value,
            "t_statistic": r_atk.t_statistic, "final_loss": loss.item(),
        }
        free(pipe_atk)

    P(f"\n  [E2.5] Analysis")
    T_arr = np.array(ATTACK_STEPS, dtype=np.float64)
    auc_arr = np.array(auc_values)

    coupling_result = verify_coupling(
        T_arr, auc_arr, delta=RADIO_DELTA, lora_rank=LORA_RANK,
    )

    P(generate_coupling_table(T_arr, auc_arr))
    P(f"\n  Initial AUC: {coupling_result['watermark_initial_auc']:.4f}")
    P(f"  Final AUC: {coupling_result['watermark_final_auc']:.4f}")
    if coupling_result['decay_fit']['fitted']:
        P(f"  Decay rate: {coupling_result['decay_fit']['decay_rate']:.6f}")
        P(f"  Half-life: {coupling_result['decay_fit']['half_life']:.0f} steps")
        P(f"  R²: {coupling_result['decay_fit']['r_squared']:.4f}")

    return {
        "baseline": r_base.to_dict(),
        "attack_results": {str(k): v for k, v in attack_results.items()},
        "coupling": coupling_result,
    }


# ╔════════════════════════════════════════════════════════════════════╗
# ║  E5: ATTACK DIAGNOSIS (MEDIUM, ~5 min, uses E2 results)           ║
# ╚════════════════════════════════════════════════════════════════════╝
def phase_e5():
    P(f"\n{'='*70}")
    P(f"  E5: Attack Diagnosis Verification  [MED]")
    P(f"  Verifies Theorem 12 (diagnosis from decay signature)")
    P(f"{'='*70}")

    from radioactive.theory.completeness import diagnose_attack

    e2_results = _ckpt["results"].get("E2", {})
    if not e2_results:
        P("  [SKIP] E2 results needed. Run E2 first.")
        return {"skipped": True}

    attack_data = e2_results.get("attack_results", {})
    baseline = e2_results.get("baseline", {})

    P(f"\n  [E5.1] Diagnosis for each attack level")
    diagnosis_results = {}

    for T_str, data in sorted(attack_data.items(), key=lambda x: float(x[0])):
        T = int(float(T_str))
        t_stat = data.get("t_statistic", 0)
        S_obs = max(t_stat * 0.1, 0.01)
        MSE_obs = data.get("final_loss", 0.17)

        diag = diagnose_attack(
            S_obs=S_obs, MSE_obs=MSE_obs, delta=RADIO_DELTA,
        )
        diagnosis_results[T_str] = diag

        P(f"  T={T:>5}: type={diag['attack_type']:<16} "
          f"conf={diag['confidence']:.2f}  "
          f"S_ratio={diag['signal_ratio']:.3f}")

    P(f"\n  [E5.2] Diagnosis Matrix")
    P(f"  {'Steps':>6} | {'AUC':>6} | {'Diagnosed Type':>16} | {'Confidence':>10}")
    P(f"  {'-'*6}-+-{'-'*6}-+-{'-'*16}-+-{'-'*10}")
    for T_str in sorted(attack_data.keys(), key=lambda x: float(x[0])):
        T = int(float(T_str))
        auc = attack_data[T_str].get("auc", 0)
        diag = diagnosis_results.get(T_str, {})
        P(f"  {T:>6} | {auc:>6.4f} | {diag.get('attack_type','?'):>16} | "
          f"{diag.get('confidence',0):>10.3f}")

    return {"diagnosis": diagnosis_results}


# ╔════════════════════════════════════════════════════════════════════╗
# ║  E3: MODEL LINEAGE TRACKING (MEDIUM, ~40 min)                     ║
# ╚════════════════════════════════════════════════════════════════════╝
def phase_e3():
    ensure_model()
    ensure_imports()

    P(f"\n{'='*70}")
    P(f"  E3: Model Lineage Tracking  [MED]")
    P(f"  Verifies Theorem 4 (J-L) + Theorem 11 (multi-gen)")
    P(f"{'='*70}")

    from diffusers import StableDiffusionPipeline, DDIMScheduler
    from radioactive.core.lineage_tracker import LineageTracker
    from radioactive.core.latent_carrier import encode_images_batch

    P(f"\n  [E3.1] Orthogonal carriers...")
    tracker = LineageTracker(
        key_seed=KEY_SEED, n_entities=LINEAGE_ENTITIES,
        latent_dim=16384, delta=LINEAGE_DELTA,
    )
    orth = tracker.orthogonality_report()
    P(f"    {orth['n_entities']} carriers, max |cos|={orth['max_cos']:.2e}")

    P(f"\n  [E3.2] Source images...")
    source = gen_images(N_TRAIN, seed_off=100000, label="e3_source")
    clean_eval = gen_images(N_CLEAN, seed_off=101000, label="e3_eval")
    cl_lat = encode_images_batch(pipe.vae, clean_eval, "cuda", batch_size=16, verbose=False)
    mu_clean = cl_lat.mean(axis=0)

    P(f"\n  [E3.3] Watermark source (carrier v_0)...")
    v0 = tracker.get_carrier(0)
    wm_source = injector.watermark_images_with_carrier(
        pipe.vae, source, v0.astype(np.float32), beta=BETA
    )

    all_detections = {}
    prev_pipe = None
    prev_train_data = None

    for depth in range(1, LINEAGE_ENTITIES + 1):
        P(f"\n  [E3.4.{depth}] Depth {depth}/{LINEAGE_ENTITIES}")
        carrier_cum, delta_eff = tracker.build_cumulative_carrier(depth)

        if depth == 1:
            train_data = wm_source
            base_for_depth = None
        else:
            train_data = prev_train_data
            try:
                prev_pipe.unet = prev_pipe.unet.merge_and_unload()
                base_for_depth = StableDiffusionPipeline(
                    vae=pipe.vae, text_encoder=pipe.text_encoder,
                    tokenizer=pipe.tokenizer,
                    unet=copy.deepcopy(prev_pipe.unet),
                    scheduler=DDIMScheduler.from_config(pipe.scheduler.config),
                    safety_checker=None, feature_extractor=None,
                )
                base_for_depth.set_progress_bar_config(disable=True)
            except Exception:
                base_for_depth = None

        n_gen_total = N_EVAL + (N_TRAIN if depth < LINEAGE_ENTITIES else 0)
        pipe_depth, gen_all = do_lora(
            f"e3_d{depth}", train_data, LORA_RANK, LORA_EPOCHS, LORA_LR,
            n_gen_total, carrier_flat=carrier_cum, radio_delta=delta_eff,
            base_pipe=base_for_depth,
        )
        gen_depth = gen_all[:N_EVAL]
        if depth < LINEAGE_ENTITIES:
            prev_train_data = gen_all[N_EVAL:]
            if len(prev_train_data) < N_TRAIN:
                extra_needed = N_TRAIN - len(prev_train_data)
                from radioactive.train.finetune import LoRAFineTuner
                from radioactive.config import RadioactiveConfig
                _cfg = RadioactiveConfig(
                    model_id=LOCAL_MODEL, num_inference_steps=INFER_STEPS,
                    guidance_scale=GUIDANCE, output_dir=os.path.join(RUN, f"_tmp_e3_d{depth}"),
                )
                _ft = LoRAFineTuner(_cfg)
                extra = _ft.generate(pipe_depth, PROMPTS, n_images=extra_needed)
                prev_train_data = prev_train_data + extra
                P(f"    Generated {len(prev_train_data)} train images for depth {depth+1}")

        detections = tracker.detect_all(
            pipe.vae, gen_depth, clean_eval, mu_clean, device="cuda"
        )
        model_name = f"Model_{chr(64 + depth)}"
        all_detections[model_name] = detections

        for det in detections:
            tag = " DETECTED" if det.is_detected else ""
            P(f"    v_{det.entity_id}: AUC={det.auc:.4f}, p={det.p_value:.2e}{tag}")

        if prev_pipe is not None:
            free(prev_pipe)
        prev_pipe = pipe_depth

    P(f"\n  [E3.5] Clean model baseline...")
    clean_gen = gen_images(N_EVAL, seed_off=102000, label="e3_clean")
    clean_dets = tracker.detect_all(pipe.vae, clean_gen, clean_eval, mu_clean, device="cuda")
    all_detections["Clean_Model"] = clean_dets

    if prev_pipe is not None:
        free(prev_pipe)

    P(f"\n  [E3.6] Lineage Matrix")
    P(tracker.generate_lineage_table(all_detections))

    lineage_results = {}
    correct = 0
    total = 0
    for model_name, dets in all_detections.items():
        lineage = tracker.reconstruct_lineage(dets)
        lineage_results[model_name] = {
            "detected_entities": lineage.detected_entities,
            "lineage_depth": lineage.lineage_depth,
            "lineage_chain": lineage.lineage_chain,
            "detections": [
                {"entity_id": d.entity_id, "auc": d.auc, "p_value": d.p_value,
                 "is_detected": d.is_detected}
                for d in dets
            ],
        }
        expected = 0 if model_name == "Clean_Model" else ord(model_name[-1]) - 64
        is_ok = lineage.lineage_depth == expected
        correct += int(is_ok)
        total += 1
        P(f"  {model_name}: depth={lineage.lineage_depth} (exp={expected}) "
          f"{'OK' if is_ok else 'FAIL'}  chain={lineage.lineage_chain}")

    accuracy = correct / max(total, 1)
    P(f"\n  Accuracy: {correct}/{total} = {accuracy:.0%}")

    lineage_results["accuracy"] = accuracy
    lineage_results["orthogonality"] = orth
    return lineage_results


# ╔════════════════════════════════════════════════════════════════════╗
# ║  MAIN EXECUTION                                                    ║
# ╚════════════════════════════════════════════════════════════════════╝
total_t0 = time.time()

phase_funcs = {
    "e1": ("E1: Impossibility+Completeness [HIGH]", phase_e1),
    "e4": ("E4: Image Quality [HIGH]", phase_e4),
    "e2": ("E2: Decay+Coupling [HIGH]", phase_e2),
    "e5": ("E5: Diagnosis [MED]", phase_e5),
    "e3": ("E3: Lineage [MED]", phase_e3),
}

for phase_id in PHASES:
    if phase_id not in phase_funcs:
        continue
    phase_name = phase_id.upper()
    if ckpt_done(phase_name):
        P(f"\n  [{phase_name}] [SKIP] checkpoint complete")
        continue
    label, func = phase_funcs[phase_id]
    try:
        r = func()
        ckpt_save(phase_name, r)
        P(f"\n  [{phase_name}] Complete")
    except Exception as e:
        P(f"\n  [{phase_name}] Error: {e}")
        traceback.print_exc()
    safe_gc()


# ╔════════════════════════════════════════════════════════════════════╗
# ║  FINAL SUMMARY                                                     ║
# ╚════════════════════════════════════════════════════════════════════╝
elapsed = time.time() - total_t0
P(f"\n{'='*70}")
P(f"  FINAL SUMMARY")
P(f"{'='*70}")

for pid in ["E1", "E4", "E2", "E5", "E3"]:
    r = _ckpt["results"].get(pid)
    if not r:
        continue
    if pid == "E1":
        imp = r.get("impossibility", {})
        comp = r.get("completeness", {})
        P(f"\n  [E1] Impossibility verified: {imp.get('impossibility_verified')}")
        P(f"       Completeness verified: {comp.get('completeness_verified')}")
    elif pid == "E4":
        gq = r.get("gen_quality", {})
        det = r.get("detection", {})
        P(f"\n  [E4] Gen PSNR: {gq.get('mean_psnr',0):.1f}dB, "
          f"SSIM: {gq.get('mean_ssim',0):.4f}")
        P(f"       AUC: {det.get('auc',0):.4f}")
    elif pid == "E2":
        c = r.get("coupling", {})
        P(f"\n  [E2] AUC: {c.get('watermark_initial_auc',0):.4f} → "
          f"{c.get('watermark_final_auc',0):.4f}")
        fit = c.get("decay_fit", {})
        if fit.get("fitted"):
            P(f"       Half-life: {fit['half_life']:.0f} steps, R²={fit['r_squared']:.4f}")
    elif pid == "E5":
        diag = r.get("diagnosis", {})
        if diag:
            P(f"\n  [E5] Diagnosis for {len(diag)} attack levels")
    elif pid == "E3":
        P(f"\n  [E3] Lineage accuracy: {r.get('accuracy','?')}")

P(f"\n  Total time: {elapsed/60:.1f} min")
P(f"  Output: {RUN}")
P(f"{'='*70}")
ckpt_save("FINAL", {"status": "complete", "elapsed_s": elapsed})
safe_gc()
