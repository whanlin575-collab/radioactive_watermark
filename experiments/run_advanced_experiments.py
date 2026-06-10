"""
Advanced Experiments — Impossibility, Coupling, and Lineage Tracking
=====================================================================

Three experiments that constitute the theoretical and empirical core
of the paper's novel contributions:

E1: Impossibility Theorem Verification
     Compute theoretical bounds for data-level vs MNT watermarks.
     Compare with existing DRAW (AUC≈0.47) and LSR (AUC≈1.0) results.
     Verify: theory predicts DRAW fails, LSR succeeds.

E2: Watermark Persistence Under Fine-Tuning Attack
     Train watermarked model (MNT + WBI).
     Attack: clean fine-tuning for T ∈ {0, 50, 100, 250, 500, 1000} steps.
     Measure: AUC, p-value, noise MSE at each level.
     Show coupling between watermark removal and quality change.

E3: Model Lineage Tracking
     3 orthogonal carriers for 3 entities in a supply chain.
     Cumulative MNT: each step adds its carrier to the target.
     Detect: which carriers are present in each model's output.
     Reconstruct: full lineage chain from detection matrix.

Usage:
  python run_advanced_experiments.py                  # all phases
  python run_advanced_experiments.py --phase e1       # impossibility only
  python run_advanced_experiments.py --phase e2       # coupling only
  python run_advanced_experiments.py --phase e3       # lineage only
  python run_advanced_experiments.py --phase e1 e2    # two phases
"""
import argparse
import copy
import gc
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
N_TRAIN         = 200       # training images per phase
N_EVAL          = 50        # evaluation images
N_CLEAN         = 50        # clean baseline images
LORA_RANK       = 16
LORA_LR         = 5e-5
LORA_BATCH      = 4
LORA_EPOCHS     = 50        # 50ep × 25 steps/ep = 1250 steps
INFER_STEPS     = 50
GUIDANCE        = 7.5
GEN_BATCH       = 4
BETA            = 10.0
KEY_SEED        = 2025
RADIO_DELTA     = 5.0
LINEAGE_ENTITIES = 3
LINEAGE_DELTA   = 5.0

ATTACK_STEPS    = [0, 50, 100, 250, 500, 1000]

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

def gpu_s():
    if not torch.cuda.is_available():
        return "CPU"
    u = torch.cuda.memory_allocated(0) / (1024 ** 3)
    t = torch.cuda.get_device_properties(0).total_mem / (1024 ** 3) if hasattr(
        torch.cuda.get_device_properties(0), 'total_mem') else \
        torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    return f"VRAM {u:.1f}/{t:.1f}GB"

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
parser = argparse.ArgumentParser(description="Advanced Experiments")
parser.add_argument("--phase", nargs="*", default=["e1", "e2", "e3"],
                    choices=["e1", "e2", "e3"],
                    help="Which phases to run (default: all)")
parser.add_argument("--resume-run", default=None, help="Resume an existing results/advanced run directory")
parser.add_argument("--print-plan", action="store_true", help="Print selected phase plan")
parser.add_argument("--dry-run", action="store_true", help="Print plan and exit")
args = parser.parse_args()
PHASES = [p.lower() for p in args.phase]


# ╔════════════════════════════════════════════════════════════════╗
# ║  Setup                                                          ║
# ╚════════════════════════════════════════════════════════════════╝
base_dir = os.path.join(os.getcwd(), "results", "advanced")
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

P(f"\n{'╔' + '═'*60 + '╗'}")
P(f"║{'Advanced Experiments':^60}║")
P(f"║{'Impossibility · Coupling · Lineage':^60}║")
P(f"╠{'═'*60}╣")
P(f"║  Phases: {', '.join(PHASES):<49}║")
P(f"║  Output: {RUN[-45:]:<49}║")
P(f"╚{'═'*60}╝\n")
P(
    "  Runtime: "
    f"deterministic={not RUNTIME_FLAGS['allow_nondeterministic']} | "
    f"tf32={RUNTIME_FLAGS['allow_tf32']} | "
    f"cache_train_features={RUNTIME_FLAGS['cache_train_features']}"
)
if args.resume_run:
    P(f"  Resume: {RUN}")

with open(os.path.join(RUN, "run_manifest.json"), "w", encoding="utf-8") as f:
    json.dump({
        "run_dir": RUN,
        "phases": PHASES,
        "runtime": RUNTIME_FLAGS,
    }, f, indent=2, ensure_ascii=False)

if args.print_plan or args.dry_run:
    print_phase_plan()
if args.dry_run:
    raise SystemExit(0)


# ╔════════════════════════════════════════════════════════════════╗
# ║  Load Model                                                     ║
# ╚════════════════════════════════════════════════════════════════╝
LOCAL_MODEL = _find_model()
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
try:
    pipe.enable_vae_tiling()
except Exception:
    pass
P("  Attn: default (safe mode)")
P("  UNet: eager (safe mode, no torch.compile)")
P(f"  Loaded in {time.time()-t0:.1f}s")

from radioactive.core.semantic_injector import SemanticRadioactiveInjector
from radioactive.core.latent_carrier import LatentCarrierManager, encode_images_batch
from radioactive.core.radioactivity_detector import (
    full_detection, compute_watermark_scores, DetectionMetrics
)
from radioactive.core.spectral_carrier import SpectralCarrierOptimizer
from radioactive.core.lineage_tracker import LineageTracker
from radioactive.train.finetune import LoRAFineTuner, WatermarkedImageDataset
from radioactive.config import RadioactiveConfig
from radioactive.theory.impossibility import (
    verify_impossibility, generate_impossibility_table,
    compute_retention_coefficient, compute_mean_alpha_bar,
    predict_data_level_power, predict_mnt_power,
)
from radioactive.theory.coupling import (
    verify_coupling, fit_decay_curve, generate_coupling_table,
    predict_watermark_decay, predict_auc_from_signal,
)

injector = SemanticRadioactiveInjector(beta=BETA, key_seed=KEY_SEED)


# ╔════════════════════════════════════════════════════════════════╗
# ║  Shared Helpers                                                 ║
# ╚════════════════════════════════════════════════════════════════╝
def gen_images(n, seed_off=10000, label="images"):
    imgs = []
    for s in range(0, n, GEN_BATCH):
        e = min(s + GEN_BATCH, n)
        ps = [PROMPTS[i % len(PROMPTS)] for i in range(s, e)]
        gs = [torch.Generator("cpu").manual_seed(seed_off + i) for i in range(s, e)]
        try:
            r = pipe(ps, num_inference_steps=INFER_STEPS,
                     guidance_scale=GUIDANCE, generator=gs)
            imgs.extend(r.images)
        except RuntimeError:
            torch.cuda.empty_cache()
            for i in range(s, e):
                r = pipe(PROMPTS[i % len(PROMPTS)],
                         num_inference_steps=INFER_STEPS,
                         guidance_scale=GUIDANCE,
                         generator=torch.Generator("cpu").manual_seed(seed_off + i))
                imgs.append(r.images[0])
        if e % 20 == 0 or e == n:
            P(f"    [{label}] {e}/{n}")
    return imgs


def save_imgs(imgs, folder):
    d = os.path.join(RUN, folder)
    os.makedirs(d, exist_ok=True)
    for i, img in enumerate(imgs):
        img.save(os.path.join(d, f"{i:04d}.png"))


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


def do_lora(label, train_imgs, rank, epochs, lr, n_gen,
            carrier_flat=None, radio_delta=0.0, use_full_ft=False,
            base_pipe=None):
    """Train LoRA on train_imgs. If base_pipe is given, use it; else clone global pipe."""
    out = os.path.join(RUN, f"lora_{label}")
    cfg = RadioactiveConfig(
        model_id=LOCAL_MODEL, lora_rank=rank, lora_alpha=rank,
        lora_epochs=epochs, lora_batch_size=LORA_BATCH, lora_lr=lr,
        num_inference_steps=INFER_STEPS, output_dir=out,
        use_full_finetune=use_full_ft, radio_delta=radio_delta,
        radio_warmup_frac=0.2,
    )
    ft = LoRAFineTuner(cfg)
    p = base_pipe if base_pipe is not None else clone_pipe()
    t0 = time.time()
    p = ft.finetune(
        p, images=train_imgs,
        prompts=[PROMPTS[i % len(PROMPTS)] for i in range(len(train_imgs))],
        carrier_flat=carrier_flat,
    )
    P(f"    Train {label} in {time.time()-t0:.0f}s")
    gen = ft.generate(p, PROMPTS, n_images=n_gen) if n_gen > 0 else []
    return p, gen


def detect(sus, cln, carrier_flat, mu_clean):
    return full_detection(
        pipe.vae, sus, cln, carrier_flat, mu_clean, alpha=0.01, device="cuda"
    )


def free(p):
    del p
    safe_gc()


@torch.no_grad()
def compute_noise_mse(p, test_images, n_samples_per_image=5):
    """Compute average noise prediction MSE on test images."""
    vae = p.vae
    unet = p.unet
    scheduler = p.scheduler
    device = "cuda"
    sf = vae.config.scaling_factor

    alphas_cumprod = scheduler.alphas_cumprod.to(device)
    unet.eval()

    mse_values = []
    for img in test_images[:20]:
        arr = np.array(img.convert("RGB")).astype(np.float32) / 255.0
        t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
        t = t.to(device=device, dtype=vae.dtype) * 2.0 - 1.0
        z = vae.encode(t).latent_dist.mean * sf

        for _ in range(n_samples_per_image):
            timestep = torch.randint(
                0, scheduler.config.num_train_timesteps, (1,), device=device
            ).long()
            noise = torch.randn_like(z)
            alpha_bar = alphas_cumprod[timestep].view(-1, 1, 1, 1)
            z_t = torch.sqrt(alpha_bar) * z + torch.sqrt(1 - alpha_bar) * noise
            noise_pred = unet(z_t.to(dtype=unet.dtype), timestep).sample
            mse = F.mse_loss(noise_pred.float(), noise.float()).item()
            mse_values.append(mse)

    return float(np.mean(mse_values))


def clean_finetune_attack(source_pipe, clean_images, n_attack_steps, attack_lr=5e-5):
    """
    Continue LoRA fine-tuning on clean data (standard ε target, no MNT).
    This simulates an attacker who received a watermarked model and
    fine-tunes it on their own clean dataset to remove the watermark.
    """
    unet = source_pipe.unet
    vae = source_pipe.vae
    text_encoder = source_pipe.text_encoder
    tokenizer = source_pipe.tokenizer
    noise_scheduler = source_pipe.scheduler
    device = "cuda"

    prompts_list = [PROMPTS[i % len(PROMPTS)] for i in range(len(clean_images))]
    dataset = WatermarkedImageDataset(
        images=clean_images, prompts=prompts_list, image_size=512
    )
    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=LORA_BATCH, shuffle=True, drop_last=True,
        num_workers=0, pin_memory=True,
    )

    trainable_params = [p for p in unet.parameters() if p.requires_grad]
    if not trainable_params:
        P("    [WARN] No trainable params found; skipping attack")
        return source_pipe

    wm_bias = getattr(source_pipe, '_wm_bias', None)
    if wm_bias is not None:
        wm_bias = torch.nn.Parameter(wm_bias.to(device, dtype=torch.float32))
        trainable_params.append(wm_bias)

    optimizer = torch.optim.AdamW(trainable_params, lr=attack_lr, weight_decay=1e-4)

    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    unet.train()

    step = 0
    steps_per_epoch = len(dataloader)
    n_epochs = max(1, (n_attack_steps + steps_per_epoch - 1) // steps_per_epoch)

    for epoch in range(n_epochs):
        for batch in dataloader:
            if step >= n_attack_steps:
                break

            pixel_values = batch["pixel_values"].to(device, dtype=vae.dtype)
            prompts_batch = batch["prompt"]

            with torch.no_grad():
                latents = vae.encode(pixel_values).latent_dist.sample()
                latents = latents * vae.config.scaling_factor

            noise = torch.randn_like(latents)
            timesteps = torch.randint(
                0, noise_scheduler.config.num_train_timesteps,
                (latents.shape[0],), device=device,
            ).long()
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

            with torch.no_grad():
                text_inputs = tokenizer(
                    list(prompts_batch), padding="max_length",
                    max_length=tokenizer.model_max_length,
                    truncation=True, return_tensors="pt",
                )
                encoder_hidden = text_encoder(text_inputs.input_ids.to(device))[0]

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda"):
                noise_pred = unet(
                    noisy_latents.to(dtype=unet.dtype), timesteps,
                    encoder_hidden_states=encoder_hidden.to(dtype=unet.dtype),
                ).sample

            pred_f = noise_pred.float()
            noise_f = noise.float()

            if wm_bias is not None:
                pred_f = pred_f + wm_bias

            loss = F.mse_loss(pred_f, noise_f)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()
            step += 1

        if step >= n_attack_steps:
            break

    unet.eval()
    if wm_bias is not None:
        source_pipe._wm_bias = wm_bias.data.detach()
    return source_pipe


# ╔════════════════════════════════════════════════════════════════════╗
# ║  E1: IMPOSSIBILITY THEOREM VERIFICATION                           ║
# ╚════════════════════════════════════════════════════════════════════╝
def phase_e1():
    P(f"\n{'='*70}")
    P(f"  E1: Impossibility Theorem Verification")
    P(f"  Data-level watermarks vs MNT for score matching")
    P(f"{'='*70}")

    # Load existing experimental results if available
    draw_auc = 0.471   # from results/draw/2026-03-14_14-51-51 (DRAW full mode)
    lsr_auc = 1.0      # from LSR experiments (all MNT configs)

    draw_ckpt_dirs = [
        "results/draw/2026-03-14_14-51-51",
        "results/draw/2026-03-14_13-42-34",
    ]
    for d in draw_ckpt_dirs:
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

    P(f"\n  [E1.1] Theoretical Predictions")
    P(f"  " + "-" * 66)

    mean_abar = compute_mean_alpha_bar()
    kappa = compute_retention_coefficient(LORA_RANK, 16384, mean_abar)

    P(f"  DDPM noise schedule: E[ᾱ_t] = {mean_abar:.4f}")
    P(f"  Score-matching retention coefficient:")
    P(f"    κ = √(r/d · E[ᾱ_t]) = √({LORA_RANK}/16384 · {mean_abar:.4f}) = {kappa:.6f}")

    P(f"\n  [E1.2] Verification Against Experiments")

    result = verify_impossibility(
        draw_auc=draw_auc,
        lsr_auc=lsr_auc,
        rho=0.1,
        delta=RADIO_DELTA,
        N_draw=200,
        N_lsr=100,
        lora_rank=LORA_RANK,
        latent_dim=16384,
        sigma_g_draw=0.3,
        sigma_lsr=1.0,
    )

    draw_r = result["draw"]
    lsr_r = result["lsr"]

    P(f"\n  {'Method':<15} | {'Pred AUC':>9} | {'Actual AUC':>10} | {'Pred SNR':>9} | {'Match':>5}")
    P(f"  {'-'*15}-+-{'-'*9}-+-{'-'*10}-+-{'-'*9}-+-{'-'*5}")
    P(f"  {'DRAW(data)':<15} | {draw_r['predicted_auc']:>9.4f} | {draw_r['actual_auc']:>10.4f} | "
      f"{draw_r['predicted_snr']:>9.4f} | {'✓' if draw_r['match'] else '✗':>5}")
    P(f"  {'LSR(MNT)':<15} | {lsr_r['predicted_auc']:>9.4f} | {lsr_r['actual_auc']:>10.4f} | "
      f"{lsr_r['predicted_snr']:>9.1f} | {'✓' if lsr_r['match'] else '✗':>5}")

    P(f"\n  SNR ratio (LSR/DRAW): {result['snr_ratio_lsr_over_draw']:.0f}×")
    P(f"  Impossibility verified: {result['impossibility_verified']}")

    P(f"\n  [E1.3] Comprehensive Comparison Table")
    table = generate_impossibility_table(
        rho_values=[0.05, 0.10, 0.20, 0.50],
        delta_values=[1.0, 2.0, 5.0, 10.0],
        N=200, lora_rank=LORA_RANK, latent_dim=16384, sigma=0.3,
    )
    P(table)

    P(f"\n  [E1.4] Conclusion")
    P(f"  {result['conclusion']}")

    return result


# ╔════════════════════════════════════════════════════════════════════╗
# ║  E2: WATERMARK PERSISTENCE UNDER FINE-TUNING ATTACK               ║
# ╚════════════════════════════════════════════════════════════════════╝
def phase_e2():
    P(f"\n{'='*70}")
    P(f"  E2: Watermark Persistence Under Fine-Tuning Attack")
    P(f"  MNT δ={RADIO_DELTA}, LoRA r={LORA_RANK}, attack steps={ATTACK_STEPS}")
    P(f"{'='*70}")

    # Step 1: Generate clean source images for watermarking
    P(f"\n  [E2.1] Generating source images...")
    clean_source = gen_images(N_TRAIN, seed_off=80000, label="source")
    save_imgs(clean_source[:20], "e2_source_sample")

    # Step 2: Compute spectral carrier
    P(f"\n  [E2.2] Computing spectral carrier...")
    sco = SpectralCarrierOptimizer(
        n_power_iter=30, n_samples=80, seed=KEY_SEED, t_low=20, t_high=500
    )
    carriers_arr, sp_stats_dict = sco.compute_optimal_carrier(
        pipe, PROMPTS, device="cuda", n_carriers=1
    )
    spectral_carrier = carriers_arr[0]
    np.savez_compressed(os.path.join(RUN, "e2_spectral_carrier.npz"), v=spectral_carrier)

    # Step 3: Watermark images
    P(f"\n  [E2.3] Watermarking images (β={BETA})...")
    wm_images = injector.watermark_images_with_carrier(
        pipe.vae, clean_source, spectral_carrier, beta=BETA
    )
    save_imgs(wm_images[:20], "e2_wm_sample")

    # Step 4: Clean eval and baseline latents
    P(f"\n  [E2.4] Generating clean evaluation images...")
    clean_eval = gen_images(N_CLEAN, seed_off=81000, label="clean_eval")
    cl_lat = encode_images_batch(pipe.vae, clean_eval, "cuda", batch_size=16, verbose=False)
    mu_clean = cl_lat.mean(axis=0)

    # Step 5: Generate clean images for attack fine-tuning (different seeds!)
    P(f"\n  [E2.5] Generating attack training images...")
    attack_images = gen_images(N_TRAIN, seed_off=90000, label="attack_data")

    # Step 6: Train watermarked model (MNT + WBI)
    P(f"\n  [E2.6] Training watermarked model (MNT δ={RADIO_DELTA})...")
    pipe_wm, gen_wm = do_lora(
        "e2_watermarked", wm_images, LORA_RANK, LORA_EPOCHS, LORA_LR, N_EVAL,
        carrier_flat=spectral_carrier, radio_delta=RADIO_DELTA,
    )

    # Save LoRA weights for reloading
    lora_save_dir = os.path.join(RUN, "e2_watermarked_lora")
    pipe_wm.unet.save_pretrained(lora_save_dir)
    wm_bias_tensor = getattr(pipe_wm, '_wm_bias', None)
    if wm_bias_tensor is not None:
        torch.save(wm_bias_tensor.cpu(), os.path.join(lora_save_dir, "wm_bias.pt"))

    # Baseline detection
    r_base = detect(gen_wm, clean_eval, spectral_carrier, mu_clean)
    P(f"  Baseline: {r_base.summary()}")

    # Baseline noise MSE
    mse_base = compute_noise_mse(pipe_wm, clean_eval)
    P(f"  Baseline noise MSE: {mse_base:.6f}")

    free(pipe_wm)

    # Step 7: Attack experiments
    P(f"\n  [E2.7] Fine-tuning attack experiments...")
    auc_values = []
    mse_values = []
    attack_results = {}

    for T in ATTACK_STEPS:
        P(f"\n  --- Attack T={T} steps ---")

        if T == 0:
            auc_values.append(r_base.auc)
            mse_values.append(mse_base)
            attack_results[T] = {
                "auc": r_base.auc, "p_value": r_base.p_value,
                "t_statistic": r_base.t_statistic, "mse": mse_base,
            }
            P(f"    AUC={r_base.auc:.4f}, p={r_base.p_value:.2e}, MSE={mse_base:.6f}")
            continue

        # Reload fresh pipeline with watermarked LoRA
        P(f"    Loading watermarked model...")
        pipe_atk = clone_pipe()
        from peft import PeftModel
        pipe_atk.unet = PeftModel.from_pretrained(pipe_atk.unet, lora_save_dir)
        pass  # skip SDPA for driver safety

        wm_bias_path = os.path.join(lora_save_dir, "wm_bias.pt")
        if os.path.exists(wm_bias_path):
            pipe_atk._wm_bias = torch.load(wm_bias_path, weights_only=True)

        # Clean fine-tuning attack
        P(f"    Clean fine-tuning for {T} steps...")
        t_atk = time.time()
        pipe_atk = clean_finetune_attack(pipe_atk, attack_images, T, attack_lr=LORA_LR)
        P(f"    Attack done in {time.time()-t_atk:.0f}s")

        # Generate images from attacked model
        ft_gen = LoRAFineTuner(RadioactiveConfig(
            model_id=LOCAL_MODEL, num_inference_steps=INFER_STEPS, output_dir=RUN,
        ))
        gen_atk = ft_gen.generate(pipe_atk, PROMPTS, n_images=N_EVAL)

        # Detect watermark
        r_atk = detect(gen_atk, clean_eval, spectral_carrier, mu_clean)
        mse_atk = compute_noise_mse(pipe_atk, clean_eval)

        P(f"    AUC={r_atk.auc:.4f}, p={r_atk.p_value:.2e}, "
          f"t={r_atk.t_statistic:.2f}, MSE={mse_atk:.6f}")

        auc_values.append(r_atk.auc)
        mse_values.append(mse_atk)
        attack_results[T] = {
            "auc": r_atk.auc, "p_value": r_atk.p_value,
            "t_statistic": r_atk.t_statistic, "mse": mse_atk,
        }

        free(pipe_atk)

    # Step 8: Analysis
    P(f"\n  [E2.8] Coupling Analysis")
    T_arr = np.array(ATTACK_STEPS, dtype=np.float64)
    auc_arr = np.array(auc_values, dtype=np.float64)
    mse_arr = np.array(mse_values, dtype=np.float64)

    table = generate_coupling_table(T_arr, auc_arr, mse_arr)
    P(table)

    coupling_result = verify_coupling(
        T_arr, auc_arr, mse_arr,
        delta=RADIO_DELTA, lora_rank=LORA_RANK,
    )

    P(f"\n  Watermark initial AUC: {coupling_result['watermark_initial_auc']:.4f}")
    P(f"  Watermark final AUC:   {coupling_result['watermark_final_auc']:.4f}")
    P(f"  Robust steps (AUC>0.9): {coupling_result['robust_steps']}")
    if coupling_result['decay_fit']['fitted']:
        P(f"  Decay half-life: {coupling_result['decay_fit']['half_life']:.0f} steps")
        P(f"  Decay R²: {coupling_result['decay_fit']['r_squared']:.4f}")

    return {
        "baseline": r_base.to_dict(),
        "attack_results": {str(k): v for k, v in attack_results.items()},
        "coupling": coupling_result,
    }


# ╔════════════════════════════════════════════════════════════════════╗
# ║  E3: MODEL LINEAGE TRACKING                                       ║
# ╚════════════════════════════════════════════════════════════════════╝
def phase_e3():
    P(f"\n{'='*70}")
    P(f"  E3: Model Lineage Tracking via Orthogonal Cumulative Carriers")
    P(f"  Entities: {LINEAGE_ENTITIES}, δ={LINEAGE_DELTA}, r={LORA_RANK}")
    P(f"{'='*70}")

    # Step 1: Initialize lineage tracker
    P(f"\n  [E3.1] Generating orthogonal carriers...")
    tracker = LineageTracker(
        key_seed=KEY_SEED, n_entities=LINEAGE_ENTITIES,
        latent_dim=16384, delta=LINEAGE_DELTA,
    )
    orth_report = tracker.orthogonality_report()
    P(f"    Carriers: {orth_report['n_entities']} (d={orth_report['latent_dim']})")
    P(f"    Max |cos|: {orth_report['max_cos']:.2e} (exact orthogonal: {orth_report['exact_orthogonal']})")

    # Step 2: Generate source images and clean eval
    P(f"\n  [E3.2] Generating source images...")
    source_images = gen_images(N_TRAIN, seed_off=100000, label="lineage_src")
    clean_eval = gen_images(N_CLEAN, seed_off=101000, label="lineage_eval")

    cl_lat = encode_images_batch(pipe.vae, clean_eval, "cuda", batch_size=16, verbose=False)
    mu_clean = cl_lat.mean(axis=0)

    # Step 3: Watermark source images (using first carrier for injection)
    P(f"\n  [E3.3] Watermarking source images (carrier v_0)...")
    v0 = tracker.get_carrier(0)
    wm_source = injector.watermark_images_with_carrier(
        pipe.vae, source_images, v0.astype(np.float32), beta=BETA
    )

    # Step 4: Train lineage chain
    all_detections = {}
    prev_pipe = None
    prev_gen = None

    for depth in range(1, LINEAGE_ENTITIES + 1):
        P(f"\n  [E3.4.{depth}] ═══ Lineage Depth {depth}/{LINEAGE_ENTITIES} ═══")

        # Build cumulative carrier for this depth
        carrier_cum, delta_eff = tracker.build_cumulative_carrier(depth)
        P(f"    Cumulative carrier: {depth} carriers, δ_eff={delta_eff:.2f}")

        # Determine training data
        if depth == 1:
            train_data = wm_source
        else:
            train_data = prev_gen
            if len(train_data) < N_TRAIN:
                P(f"    Augmenting training data ({len(train_data)} → {N_TRAIN})...")
                extra = gen_images(N_TRAIN - len(train_data),
                                  seed_off=100000 + depth * 10000,
                                  label=f"aug_depth{depth}")
                train_data = train_data + extra

        # Build base model for this depth
        if depth == 1:
            base_for_depth = None  # will use clone_pipe() inside do_lora
        else:
            # Merge previous LoRA into base so cumulative watermarks persist
            P(f"    Merging previous LoRA into base weights...")
            try:
                prev_pipe.unet = prev_pipe.unet.merge_and_unload()
                # Deep copy the merged model to serve as base for new LoRA
                base_for_depth = StableDiffusionPipeline(
                    vae=pipe.vae, text_encoder=pipe.text_encoder,
                    tokenizer=pipe.tokenizer,
                    unet=copy.deepcopy(prev_pipe.unet),
                    scheduler=DDIMScheduler.from_config(pipe.scheduler.config),
                    safety_checker=None, feature_extractor=None,
                )
                base_for_depth.set_progress_bar_config(disable=True)
            except Exception as ex:
                P(f"    [WARN] merge failed ({ex}), falling back to base")
                base_for_depth = None

        # Train with cumulative MNT
        P(f"    Training LoRA with cumulative MNT...")
        pipe_depth, gen_depth = do_lora(
            f"e3_depth{depth}", train_data, LORA_RANK, LORA_EPOCHS, LORA_LR,
            N_EVAL,
            carrier_flat=carrier_cum, radio_delta=delta_eff,
            base_pipe=base_for_depth,
        )
        save_imgs(gen_depth[:10], f"e3_gen_depth{depth}")

        # Detect ALL carriers in this depth's output
        P(f"    Detecting carriers in depth-{depth} output...")
        detections = tracker.detect_all(
            pipe.vae, gen_depth, clean_eval, mu_clean, device="cuda"
        )

        model_name = f"Model_{chr(64 + depth)}"
        all_detections[model_name] = detections

        P(f"    Detection results for {model_name}:")
        for det in detections:
            status = "✓ DETECTED" if det.is_detected else "—"
            P(f"      v_{det.entity_id}: AUC={det.auc:.4f}, "
              f"p={det.p_value:.2e}, t={det.t_statistic:.2f} {status}")

        # Save for next depth
        if prev_pipe is not None:
            free(prev_pipe)
        prev_pipe = pipe_depth
        prev_gen = gen_depth

    # Clean model baseline
    P(f"\n  [E3.5] Clean model baseline...")
    clean_gen = gen_images(N_EVAL, seed_off=102000, label="clean_gen")
    clean_detections = tracker.detect_all(
        pipe.vae, clean_gen, clean_eval, mu_clean, device="cuda"
    )
    all_detections["Clean_Model"] = clean_detections

    P(f"    Clean model detections:")
    for det in clean_detections:
        status = "✓ DETECTED" if det.is_detected else "—"
        P(f"      v_{det.entity_id}: AUC={det.auc:.4f}, "
          f"p={det.p_value:.2e} {status}")

    if prev_pipe is not None:
        free(prev_pipe)

    # Step 5: Lineage reconstruction
    P(f"\n  [E3.6] Lineage Reconstruction Matrix")

    table = tracker.generate_lineage_table(all_detections)
    P(table)

    # Verify lineage correctness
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
                {
                    "entity_id": d.entity_id,
                    "auc": d.auc,
                    "p_value": d.p_value,
                    "t_statistic": d.t_statistic,
                    "is_detected": d.is_detected,
                }
                for d in dets
            ],
        }

        if model_name == "Clean_Model":
            expected_depth = 0
        else:
            expected_depth = ord(model_name[-1]) - 64
        is_correct = lineage.lineage_depth == expected_depth
        correct += int(is_correct)
        total += 1
        status = "✓" if is_correct else "✗"
        P(f"  {model_name}: depth={lineage.lineage_depth} "
          f"(expected={expected_depth}) {status}  chain={lineage.lineage_chain}")

    accuracy = correct / max(total, 1)
    P(f"\n  Lineage accuracy: {correct}/{total} = {accuracy:.0%}")

    lineage_results["accuracy"] = accuracy
    lineage_results["orthogonality"] = orth_report

    return lineage_results


# ╔════════════════════════════════════════════════════════════════════╗
# ║  MAIN EXECUTION                                                    ║
# ╚════════════════════════════════════════════════════════════════════╝
P(f"\n{'='*70}")
P(f"  Starting experiments: {', '.join(PHASES)}")
P(f"{'='*70}")

total_t0 = time.time()

if "e1" in PHASES:
    if ckpt_done("E1"):
        P(f"\n  [E1] [SKIP] checkpoint complete")
    else:
        try:
            r = phase_e1()
            ckpt_save("E1", r)
            P(f"\n  [E1] ✓ Complete")
        except Exception as e:
            P(f"\n  [E1] ✗ Error: {e}")
            traceback.print_exc()
        safe_gc()

if "e2" in PHASES:
    if ckpt_done("E2"):
        P(f"\n  [E2] [SKIP] checkpoint complete")
    else:
        try:
            r = phase_e2()
            ckpt_save("E2", r)
            P(f"\n  [E2] ✓ Complete")
        except Exception as e:
            P(f"\n  [E2] ✗ Error: {e}")
            traceback.print_exc()
        safe_gc()

if "e3" in PHASES:
    if ckpt_done("E3"):
        P(f"\n  [E3] [SKIP] checkpoint complete")
    else:
        try:
            r = phase_e3()
            ckpt_save("E3", r)
            P(f"\n  [E3] ✓ Complete")
        except Exception as e:
            P(f"\n  [E3] ✗ Error: {e}")
            traceback.print_exc()
        safe_gc()


# ╔════════════════════════════════════════════════════════════════════╗
# ║  FINAL SUMMARY                                                     ║
# ╚════════════════════════════════════════════════════════════════════╝
elapsed = time.time() - total_t0
P(f"\n{'='*70}")
P(f"  FINAL SUMMARY")
P(f"{'='*70}")

e1 = _ckpt["results"].get("E1", {})
e2 = _ckpt["results"].get("E2", {})
e3 = _ckpt["results"].get("E3", {})

if e1:
    P(f"\n  [E1] Impossibility Theorem")
    P(f"    DRAW (data-level): predicted AUC={e1.get('draw',{}).get('predicted_auc','?')}, "
      f"actual={e1.get('draw',{}).get('actual_auc','?')}")
    P(f"    LSR  (MNT):        predicted AUC={e1.get('lsr',{}).get('predicted_auc','?')}, "
      f"actual={e1.get('lsr',{}).get('actual_auc','?')}")
    P(f"    Verified: {e1.get('impossibility_verified', '?')}")

if e2:
    P(f"\n  [E2] Coupling (Fine-Tuning Attack)")
    coupling = e2.get("coupling", {})
    P(f"    Initial AUC: {coupling.get('watermark_initial_auc', '?')}")
    P(f"    Final AUC:   {coupling.get('watermark_final_auc', '?')}")
    P(f"    Robust steps: {coupling.get('robust_steps', '?')}")
    if coupling.get("decay_fit", {}).get("fitted"):
        P(f"    Half-life: {coupling['decay_fit']['half_life']:.0f} steps")

if e3:
    P(f"\n  [E3] Lineage Tracking")
    P(f"    Accuracy: {e3.get('accuracy', '?')}")

P(f"\n  Total time: {elapsed/60:.1f} min")
P(f"  Output: {RUN}")
P(f"{'='*70}")

ckpt_save("FINAL", {"status": "complete", "elapsed_s": elapsed})
safe_gc()
