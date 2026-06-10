"""
Cross-Operator Radioactive Watermarks for LDMs -- Benchmark
=============================================================

Core claim: Modified Noise Target (MNT) regularization with a
spectral carrier makes LDM fine-tuning provably radioactive across
ALL operators (LoRA, Full FT).

Phases:
  P1  Carrier optimization (time-weighted spectral)
  P2  Data injection + direct detection sanity check
  P3  Cross-operator radioactivity (THE key experiment)
  P4  Spectral vs random carrier comparison
  P5  Decay chain + half-life
  P6  FPR control (clean LoRA trials)
  P7  Multi-user ownership attribution
  P8  Delta ablation (MNT strength)
  P8R Refined delta ablation (low-value threshold scan)
  P9  Beta ablation + PSNR
  P9R Refined beta ablation (low-value threshold scan)
"""
import argparse, json, os, sys, time, gc, copy, traceback, hashlib
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(os.environ.get("RADIO_WORK_DIR", PROJECT_ROOT))
os.environ.update({"TRANSFORMERS_VERBOSITY": "error", "PYTHONUNBUFFERED": "1",
    "TORCHINDUCTOR_CACHE_DIR": os.path.join(os.path.expanduser("~"), ".ti_cache"),
    "TRITON_CACHE_DIR": os.path.join(os.path.expanduser("~"), ".triton_cache")})

if __name__ != "__main__":
    raise SystemExit(0)
from multiprocessing import freeze_support; freeze_support()

import numpy as np
import torch
from PIL import Image

from protocol_alignment import default_caption_file, prompt_batch, sample_prompt_splits

def _env_flag(name, default=False):
    raw = os.environ.get(name)
    if raw is None:
        return default
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def _configure_runtime_flags():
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

# ========================= MODE =========================
# "quick"  — fast iteration, ~40 min on RTX 5090  (1250 steps)
# "full"   — paper-ready, matches HMark/BitMark/Meintz 5000-step protocol
MODE = os.environ.get("BENCHMARK_MODE", "quick")

# ========================= PARAMS =========================
N_TRAIN, N_EVAL, N_CLEAN = 200, 100, 100
LORA_RANK = 16
LORA_LR = 5e-5
LORA_BATCH = 8
INFER_STEPS, GUIDANCE = 50, 7.5
GEN_BATCH = 8
BETA = 10.0
KEY_SEED = 2025
RADIO_DELTA = 5.0

# SOTA alignment: HMark/BitMark/Meintz all use 5000 training steps
# batch=8, N_train=200 → 25 steps/epoch → 200 epochs = 5000 steps
if MODE == "full":
    LORA_EPOCHS = 200   # 5000 steps — matches SOTA protocols
    N_USERS = 5
    DECAY_GENS = 3
    N_FPR = 10          # reliable FPR estimate (BitMark uses 10+)
else:
    LORA_EPOCHS = 50    # 1250 steps — quick validation
    N_USERS = 3
    DECAY_GENS = 2
    N_FPR = 3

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

def P(m): print(m, flush=True)
def gpu_s():
    if not torch.cuda.is_available(): return "CPU"
    u=torch.cuda.memory_allocated(0)/(1024**3); t=torch.cuda.get_device_properties(0).total_memory/(1024**3)
    return f"VRAM {u:.1f}/{t:.1f}GB ({100*u/t:.0f}%)"
def safe_gc():
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()


parser = argparse.ArgumentParser(description="Cross-operator radioactive watermark benchmark")
parser.add_argument(
    "--caption-file",
    default=os.environ.get("ALIGN_CAPTION_FILE", str(default_caption_file(os.getcwd()))),
    help="Path to COCO captions JSON used for prompt sampling",
)
parser.add_argument(
    "--seed",
    type=int,
    default=int(os.environ.get("ALIGN_SEED", "2025")),
    help="Deterministic seed for caption split sampling",
)
parser.add_argument(
    "--key-seed",
    type=int,
    default=int(os.environ.get("ALIGN_KEY_SEED", str(KEY_SEED))),
    help="Watermark/carrier key seed",
)
parser.add_argument(
    "--resume-run",
    default=os.environ.get("ALIGN_RESUME_RUN"),
    help="Existing results/lsr run directory to resume from",
)
parser.add_argument(
    "--only-phases",
    nargs="*",
    default=None,
    help="Only run selected phases, e.g. P8 P9",
)
parser.add_argument(
    "--skip-phases",
    nargs="*",
    default=None,
    help="Skip selected phases, e.g. P6 P7",
)
parser.add_argument(
    "--force-rerun-phases",
    nargs="*",
    default=None,
    help="Rerun selected phases even if checkpoint already marks them done",
)
parser.add_argument(
    "--print-plan",
    action="store_true",
    help="Print which phases will run or skip before execution",
)
parser.add_argument(
    "--dry-run",
    action="store_true",
    help="Print execution plan and exit before loading models",
)
cmd_args = parser.parse_args()
KEY_SEED = cmd_args.key_seed
ALL_PHASES = ["P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8", "P8R", "P9", "P9R"]


def _normalize_phase_args(values):
    out = set()
    for value in values or []:
        for token in str(value).replace(",", " ").split():
            token_u = token.strip().upper()
            if not token_u:
                continue
            if token_u not in ALL_PHASES:
                raise SystemExit(f"Unknown phase '{token}'. Valid phases: {', '.join(ALL_PHASES)}")
            out.add(token_u)
    return out


ONLY_PHASES = _normalize_phase_args(cmd_args.only_phases)
SKIP_PHASES = _normalize_phase_args(cmd_args.skip_phases)
FORCE_RERUN_PHASES = _normalize_phase_args(cmd_args.force_rerun_phases)
if ONLY_PHASES and SKIP_PHASES:
    overlap = sorted(ONLY_PHASES & SKIP_PHASES)
    if overlap:
        raise SystemExit(f"Phases cannot appear in both --only-phases and --skip-phases: {', '.join(overlap)}")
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

# ========================= CHECKPOINT =========================
base_dir = os.path.join(os.getcwd(), "results", "lsr")
os.makedirs(base_dir, exist_ok=True)
if cmd_args.resume_run:
    RUN = os.path.abspath(cmd_args.resume_run)
    os.makedirs(RUN, exist_ok=True)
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

def ckpt_done(p): return p in _ckpt["phases"]
def ckpt_save(p, r=None):
    _ckpt["phases"][p] = datetime.now().isoformat()
    if r: _ckpt["results"][p] = r
    with open(CKPT_PATH, "w") as f: json.dump(_ckpt, f, indent=2, default=str)
def ckpt_get(p): return _ckpt["results"].get(p, {})


def phase_decision(phase):
    if ONLY_PHASES and phase not in ONLY_PHASES:
        return "skip:not-selected"
    if phase in SKIP_PHASES:
        return "skip:explicit-skip"
    if phase in FORCE_RERUN_PHASES:
        return "run:force-rerun"
    if ckpt_done(phase):
        return "skip:checkpoint"
    return "run:pending"


def should_run_phase(phase):
    return phase_decision(phase).startswith("run:")


def _phase_reason_label(reason):
    return {
        "skip:not-selected": "[SKIP] filtered by --only-phases",
        "skip:explicit-skip": "[SKIP] filtered by --skip-phases",
        "skip:checkpoint": "[SKIP] checkpoint complete",
        "run:force-rerun": "[RUN] forced by --force-rerun-phases",
        "run:pending": "[RUN] pending",
    }.get(reason, reason)


def print_phase_plan():
    P("\n[PLAN] Phase execution")
    for phase in ALL_PHASES:
        P(f"  {phase}: {_phase_reason_label(phase_decision(phase))}")


def load_partial(name):
    partial_path = os.path.join(RUN, name)
    partial_results = {}
    if os.path.exists(partial_path):
        try:
            with open(partial_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                partial_results.update(loaded)
        except Exception as ex:
            P(f"  [WARN] failed to load {name}: {ex}")
    return partial_path, partial_results


def save_partial(path, payload):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)

P(f"\n{'='*70}")
P(f"  Watermark Bias Injection (WBI) for LDMs  [{MODE.upper()} MODE]")
P(f"  Protocol: {LORA_EPOCHS * (N_TRAIN//LORA_BATCH)} steps "
  f"(HMark/BitMark/Meintz: 5000)")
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
if ONLY_PHASES:
    P(f"  Only phases: {', '.join(sorted(ONLY_PHASES))}")
if SKIP_PHASES:
    P(f"  Skip phases: {', '.join(sorted(SKIP_PHASES))}")
if FORCE_RERUN_PHASES:
    P(f"  Force rerun: {', '.join(sorted(FORCE_RERUN_PHASES))}")
P(f"{'='*70}")

caption_path = os.path.abspath(cmd_args.caption_file)
caption_sha256 = ""
if os.path.exists(caption_path):
    with open(caption_path, "rb") as f:
        caption_sha256 = hashlib.sha256(f.read()).hexdigest()

run_manifest = {
    "mode": MODE,
    "run_dir": RUN,
    "caption_file": caption_path,
    "caption_sha256": caption_sha256,
    "seed": cmd_args.seed,
    "key_seed": KEY_SEED,
    "runtime": RUNTIME_FLAGS,
    "phase_filters": {
        "only": sorted(ONLY_PHASES),
        "skip": sorted(SKIP_PHASES),
        "force_rerun": sorted(FORCE_RERUN_PHASES),
    },
    "steps": {
        "epochs": LORA_EPOCHS,
        "steps_per_epoch": N_TRAIN // LORA_BATCH,
        "optimizer_steps": LORA_EPOCHS * (N_TRAIN // LORA_BATCH),
    },
}
with open(os.path.join(RUN, "run_manifest.json"), "w", encoding="utf-8") as f:
    json.dump(run_manifest, f, indent=2, ensure_ascii=False)

if cmd_args.print_plan or cmd_args.dry_run:
    print_phase_plan()
if cmd_args.dry_run:
    raise SystemExit(0)

# ========================= MODEL LOAD =========================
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

LOCAL_MODEL = _find_model()
P(f"\n[LOAD] {os.path.basename(LOCAL_MODEL)}")
if torch.cuda.is_available():
    gp=torch.cuda.get_device_properties(0)
    P(f"  GPU: {gp.name} ({gp.total_memory/(1024**3):.1f}GB)")

t0=time.time()
from diffusers import StableDiffusionPipeline, DDIMScheduler
pipe = StableDiffusionPipeline.from_pretrained(LOCAL_MODEL, torch_dtype=torch.float16, safety_checker=None)
pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
pipe = pipe.to("cuda"); pipe.set_progress_bar_config(disable=True)
try: pipe.enable_vae_tiling()
except: pass
P("  Attn: default (safe mode)")
P("  UNet: eager (safe mode, no torch.compile)")
P(f"  Loaded in {time.time()-t0:.1f}s | {gpu_s()}")
P(f"  Mode: {MODE} | Steps/epoch: {N_TRAIN//LORA_BATCH} | "
  f"Total steps: {LORA_EPOCHS * (N_TRAIN//LORA_BATCH)}")

# ========================= CORE IMPORTS =========================
from radioactive.core.semantic_injector import SemanticRadioactiveInjector
from radioactive.core.latent_carrier import LatentCarrierManager, encode_images_batch
from radioactive.core.radioactivity_detector import full_detection, ownership_attribution, compute_watermark_scores, DetectionMetrics, multi_carrier_detection
from radioactive.core.spectral_carrier import SpectralCarrierOptimizer, compute_halflife
from radioactive.train.finetune import LoRAFineTuner
from radioactive.config import RadioactiveConfig

injector = SemanticRadioactiveInjector(beta=BETA, key_seed=KEY_SEED)

# ========================= HELPERS =========================
def gen_clean(n, prompt_pool=None, seed_off=10000):
    prompt_pool = prompt_pool or CLEAN_PROMPTS
    imgs=[]
    for s in range(0,n,GEN_BATCH):
        e=min(s+GEN_BATCH,n)
        ps=prompt_batch(prompt_pool, s, e)
        gs=[torch.Generator("cpu").manual_seed(seed_off+i) for i in range(s,e)]
        try: r=pipe(ps,num_inference_steps=INFER_STEPS,guidance_scale=GUIDANCE,generator=gs); imgs.extend(r.images)
        except:
            for i in range(s,e):
                r=pipe(prompt_pool[i%len(prompt_pool)],num_inference_steps=INFER_STEPS,guidance_scale=GUIDANCE,generator=torch.Generator("cpu").manual_seed(seed_off+i))
                imgs.append(r.images[0])
        if e%20==0 or e==n: P(f"    clean {e}/{n}")
    return imgs

def save_imgs(imgs, folder):
    d=os.path.join(RUN,folder); os.makedirs(d,exist_ok=True)
    for i,img in enumerate(imgs): img.save(os.path.join(d,f"{i:04d}.png"))

def load_imgs(folder):
    d=os.path.join(RUN,folder)
    if not os.path.isdir(d): return []
    return [Image.open(os.path.join(d,f)).convert("RGB") for f in sorted(os.listdir(d)) if f.endswith(".png")]

def clone_pipe():
    src=pipe.unet._orig_mod if hasattr(pipe.unet,"_orig_mod") else pipe.unet
    p=StableDiffusionPipeline(vae=pipe.vae,text_encoder=pipe.text_encoder,tokenizer=pipe.tokenizer,
        unet=copy.deepcopy(src),scheduler=DDIMScheduler.from_config(pipe.scheduler.config),
        safety_checker=None,feature_extractor=None)
    p.set_progress_bar_config(disable=True); return p

def do_lora(label, train_imgs, rank, epochs, lr, n_gen,
            carrier_flat=None, radio_delta=0.0, use_full_ft=False,
            train_prompts=None, gen_prompts=None):
    train_prompts = list(train_prompts or TRAIN_PROMPTS)
    gen_prompts = list(gen_prompts or EVAL_PROMPTS)
    out=os.path.join(RUN,f"lora_{label}")
    cfg=RadioactiveConfig(model_id=LOCAL_MODEL,lora_rank=rank,lora_alpha=rank,
        lora_epochs=epochs,lora_batch_size=LORA_BATCH,lora_lr=lr,
        num_inference_steps=INFER_STEPS,output_dir=out,
        use_full_finetune=use_full_ft,radio_delta=radio_delta,
        radio_warmup_frac=0.2)
    ft=LoRAFineTuner(cfg); p=clone_pipe(); t0=time.time()
    p=ft.finetune(p,images=train_imgs,
        prompts=prompt_batch(train_prompts, 0, len(train_imgs)),
        carrier_flat=carrier_flat)
    P(f"    Train {label} in {time.time()-t0:.0f}s | {gpu_s()}")
    gen=ft.generate(p,gen_prompts,n_images=n_gen) if n_gen>0 else []
    return p,gen

def detect(sus, cln, carrier_flat, mu_clean):
    return full_detection(pipe.vae,sus,cln,carrier_flat,mu_clean,alpha=0.01,device="cuda")

def free(p): del p; safe_gc()

# ========================= P1: SPECTRAL CARRIER =========================
spectral_carrier = None
random_carrier = None
lcm = None
spectral_weights = None

def phase_1():
    global lcm, random_carrier, spectral_carrier, spectral_weights
    P(f"\n{'='*70}\n  P1: Time-Weighted Spectral Carrier Optimization\n{'='*70}")

    P("\n[1.1] Generate clean base images...")
    clean_base = gen_clean(N_TRAIN, prompt_pool=TRAIN_PROMPTS, seed_off=42)
    save_imgs(clean_base, "clean_base")

    P(f"\n[1.2] Watermark (random carrier, beta={BETA})...")
    wm_random = injector.watermark_images(pipe.vae, clean_base, user_id=0, beta=BETA)
    save_imgs(wm_random, "wm_random")

    P("\n[1.3] Clean eval images...")
    clean_eval = gen_clean(N_CLEAN, prompt_pool=CLEAN_PROMPTS, seed_off=50000)

    P("\n[1.4] Latent calibration...")
    wm_lat = encode_images_batch(pipe.vae, wm_random, "cuda", batch_size=16)
    cl_lat = encode_images_batch(pipe.vae, clean_eval, "cuda", batch_size=16)
    lcm = LatentCarrierManager()
    lcm.calibrate_clean(cl_lat)
    stats = lcm.calibrate_watermark_aware(wm_lat)
    lcm.save(os.path.join(RUN, "latent_carrier.npz"))
    random_carrier = injector.generate_carrier(0, (4,64,64)).flatten().numpy().astype(np.float64)

    P("\n[1.5] Time-weighted spectral carrier optimization...")
    sco = SpectralCarrierOptimizer(n_power_iter=30, n_samples=80, seed=KEY_SEED,
                                   t_low=20, t_high=500)
    carriers_arr, sp_stats = sco.compute_optimal_carrier(pipe, CARRIER_PROMPTS, device="cuda", n_carriers=1)
    spectral_carrier = carriers_arr[0]
    _, spectral_weights = sco._collect_grad_samples(pipe, CARRIER_PROMPTS, device="cuda")

    cos_align = float(np.dot(random_carrier, spectral_carrier) /
        (np.linalg.norm(random_carrier)*np.linalg.norm(spectral_carrier)+1e-12))
    P(f"  cos(random, spectral) = {cos_align:.4f}")

    P("\n[1.6] Direct detection sanity check...")
    r = detect(wm_random[:N_EVAL], clean_eval, random_carrier, lcm.mu_clean)
    P(f"  Direct (random carrier): {r.summary()}")

    np.savez_compressed(os.path.join(RUN,"spectral_carrier.npz"), v=spectral_carrier)
    return {"snr": stats.get("snr",0), "cos_align": cos_align,
            "direct": r.to_dict(), "spectral_stats": sp_stats}

if should_run_phase("P1"):
    try: ckpt_save("P1", phase_1())
    except Exception as e: P(f"[ERR] P1: {e}"); traceback.print_exc(); sys.exit(1)
else: P(_phase_reason_label(phase_decision("P1")))

if lcm is None:
    cp=os.path.join(RUN,"latent_carrier.npz")
    if os.path.exists(cp): lcm=LatentCarrierManager.load(cp)
if random_carrier is None:
    random_carrier = injector.generate_carrier(0,(4,64,64)).flatten().numpy().astype(np.float64)
if spectral_carrier is None:
    sp_path = os.path.join(RUN, "spectral_carrier.npz")
    if os.path.exists(sp_path): spectral_carrier = np.load(sp_path)["v"]
    else: spectral_carrier = random_carrier

PRIMARY_CARRIER = spectral_carrier

# ========================= P2: DATA INJECTION =========================
def phase_2():
    P(f"\n{'='*70}\n  P2: Data Injection Quality\n{'='*70}")
    clean_base = load_imgs("clean_base")
    if not clean_base: clean_base = gen_clean(N_TRAIN, prompt_pool=TRAIN_PROMPTS, seed_off=42)

    wm_spectral = injector.watermark_images_with_carrier(
        pipe.vae, clean_base, spectral_carrier, beta=BETA)
    save_imgs(wm_spectral, "wm_spectral")

    clean_eval = gen_clean(N_EVAL, prompt_pool=CLEAN_PROMPTS, seed_off=55000)
    r = detect(wm_spectral[:N_EVAL], clean_eval, spectral_carrier, lcm.mu_clean)
    P(f"  Direct (spectral carrier): {r.summary()}")

    psnr_vals = []
    try:
        from skimage.metrics import peak_signal_noise_ratio as psnr_fn
        for i in range(min(30,len(wm_spectral))):
            a=np.array(clean_base[i]).astype(np.float32)/255
            b=np.array(wm_spectral[i]).astype(np.float32)/255
            psnr_vals.append(psnr_fn(a,b,data_range=1.0))
        P(f"  PSNR = {np.mean(psnr_vals):.1f}dB")
    except ImportError:
        pass

    return {"direct_spectral": r.to_dict(),
            "psnr": float(np.mean(psnr_vals)) if psnr_vals else 0}

if should_run_phase("P2"):
    try: ckpt_save("P2", phase_2())
    except Exception as e: P(f"[ERR] P2: {e}"); traceback.print_exc()
else: P(_phase_reason_label(phase_decision("P2")))

# ========================= P3: CROSS-OPERATOR (KEY) =========================
def phase_3():
    P(f"\n{'='*70}\n  P3: Cross-Operator Radioactivity  [KEY EXPERIMENT]\n{'='*70}")
    P(f"  delta={RADIO_DELTA}, beta={BETA}, carrier=spectral (time-weighted)")

    wm_spectral = load_imgs("wm_spectral")
    if not wm_spectral:
        clean_base = load_imgs("clean_base")
        if not clean_base: clean_base = gen_clean(N_TRAIN, prompt_pool=TRAIN_PROMPTS, seed_off=42)
        wm_spectral = injector.watermark_images_with_carrier(
            pipe.vae, clean_base, spectral_carrier, beta=BETA)
    clean_eval = gen_clean(N_EVAL, prompt_pool=CLEAN_PROMPTS, seed_off=60000)

    experiments = [
        ("LoRA_r16_baseline",    16, LORA_EPOCHS, LORA_LR, None,             0.0,          False),
        ("LoRA_r16_mnt",         16, LORA_EPOCHS, LORA_LR, spectral_carrier, RADIO_DELTA,  False),
        ("LoRA_r4_mnt",           4, LORA_EPOCHS, LORA_LR, spectral_carrier, RADIO_DELTA,  False),
        ("LoRA_r64_mnt",         64, LORA_EPOCHS, LORA_LR, spectral_carrier, RADIO_DELTA,  False),
        ("FullFT_mnt",           16, LORA_EPOCHS, LORA_LR, spectral_carrier, RADIO_DELTA,  True),
    ]

    partial_path, results = load_partial("p3_partial.json")
    if results:
        P(f"  Resuming from {len(results)}/{len(experiments)} saved sub-experiments")
    for name, rank, epochs, lr, carrier, delta, full_ft in experiments:
        if name in results:
            P(f"\n  --- {name} --- [SKIP] cached")
            continue
        P(f"\n  --- {name} ---")
        try:
            p_ft, gen = do_lora(f"p3_{name}", wm_spectral, rank, epochs, lr, N_EVAL,
                carrier_flat=carrier, radio_delta=delta, use_full_ft=full_ft)
            free(p_ft)
            r = detect(gen, clean_eval, spectral_carrier, lcm.mu_clean)
            P(f"    {r.summary()}")
            results[name] = r.to_dict()
            results[name]["rank"] = rank
            results[name]["delta"] = delta
            results[name]["full_ft"] = full_ft
            save_partial(partial_path, results)
        except Exception as ex:
            P(f"    [ERR] {name}: {ex}")
            traceback.print_exc()
            safe_gc()

    P(f"\n  === Cross-Operator Comparison ===")
    P(f"  {'Operator':<22} | {'p-value':>12} | {'AUC':>6} | {'TPR@1%':>7} | {'t-stat':>7}")
    P(f"  {'-'*65}")
    for name in [e[0] for e in experiments]:
        if name not in results:
            P(f"  {name:<22} | {'FAILED':>12} |        |         |")
            continue
        d=results[name]
        P(f"  {name:<22} | {d['p_value']:>12.2e} | {d['auc']:>6.4f} | {d['tpr_at_fpr_001']:>6.1%} | {d['t_statistic']:>7.2f}")

    return results

if should_run_phase("P3"):
    try: ckpt_save("P3", phase_3())
    except Exception as e: P(f"[ERR] P3: {e}"); traceback.print_exc()
else: P(_phase_reason_label(phase_decision("P3")))

# ========================= P4: SPECTRAL vs RANDOM =========================
def phase_4():
    P(f"\n{'='*70}\n  P4: Spectral vs Random Carrier\n{'='*70}")
    wm_random = load_imgs("wm_random")
    wm_spectral = load_imgs("wm_spectral")
    clean_eval = gen_clean(N_EVAL, prompt_pool=CLEAN_PROMPTS, seed_off=65000)
    partial_path, results = load_partial("p4_partial.json")
    if results:
        P(f"  Resuming from {len(results)}/2 saved sub-experiments")

    if not wm_spectral or not wm_random:
        P("  [SKIP] need P1+P2 images"); return {}

    if "spectral" not in results:
        P("\n  LoRA + MNT on SPECTRAL wm data with SPECTRAL carrier...")
        p1, gen1 = do_lora("p4_spectral", wm_spectral, LORA_RANK, LORA_EPOCHS, LORA_LR, N_EVAL,
            carrier_flat=spectral_carrier, radio_delta=RADIO_DELTA)
        free(p1)
        r_sp = detect(gen1, clean_eval, spectral_carrier, lcm.mu_clean)
        P(f"    {r_sp.summary()}")
        results["spectral"] = r_sp.to_dict()
        save_partial(partial_path, results)
    else:
        P("\n  LoRA + MNT on SPECTRAL wm data with SPECTRAL carrier... [SKIP] cached")
        r_sp = results["spectral"]

    if "random" not in results:
        P("\n  LoRA + MNT on RANDOM wm data with RANDOM carrier...")
        p2, gen2 = do_lora("p4_random", wm_random, LORA_RANK, LORA_EPOCHS, LORA_LR, N_EVAL,
            carrier_flat=random_carrier, radio_delta=RADIO_DELTA)
        free(p2)
        r_rd = detect(gen2, clean_eval, random_carrier, lcm.mu_clean)
        P(f"    {r_rd.summary()}")
        results["random"] = r_rd.to_dict()
        save_partial(partial_path, results)
    else:
        P("\n  LoRA + MNT on RANDOM wm data with RANDOM carrier... [SKIP] cached")
        r_rd = results["random"]

    P(f"\n  Spectral: AUC={r_sp['auc']:.4f}  Random: AUC={r_rd['auc']:.4f}")
    return results

if should_run_phase("P4"):
    try: ckpt_save("P4", phase_4())
    except Exception as e: P(f"[ERR] P4: {e}"); traceback.print_exc()
else: P(_phase_reason_label(phase_decision("P4")))

# ========================= P5: DECAY + HALF-LIFE =========================
def phase_5():
    P(f"\n{'='*70}\n  P5: Decay Chain + Half-Life\n{'='*70}")
    wm_imgs = load_imgs("wm_spectral")
    if not wm_imgs: wm_imgs = load_imgs("wm_random")
    clean_eval = gen_clean(N_EVAL, prompt_pool=CLEAN_PROMPTS, seed_off=70000)
    partial_path, results = load_partial("p5_partial.json")
    if results:
        n_saved = sum(1 for k in results if k.startswith("G"))
        P(f"  Resuming from {n_saved}/{DECAY_GENS + 1} saved generations")
    signals = []; prev = wm_imgs
    for gi in range(DECAY_GENS + 1):
        gl = f"G{gi}"
        recompute_current = False
        if gl in results:
            P(f"\n  [{gl}] [SKIP] cached")
            signals.append(max(results[gl].get("t_statistic", 0.01), 0.01))
            if gi > 0:
                cached_prev = load_imgs(f"decay_gen_{gl}")
                if cached_prev:
                    prev = cached_prev
                else:
                    P(f"    [WARN] missing cached images for {gl}; recomputing remaining chain")
                    del results[gl]
                    save_partial(partial_path, results)
                    signals.pop()
                    recompute_current = True
            if not recompute_current:
                continue
        if gi == 0:
            P(f"\n  [{gl}] Direct watermarked images")
            r = detect(prev[:N_EVAL], clean_eval, PRIMARY_CARRIER, lcm.mu_clean)
        else:
            P(f"\n  [{gl}] LoRA+MNT on G{gi-1} -> Generate")
            p_ft, gen = do_lora(f"decay_{gl}", prev, LORA_RANK, LORA_EPOCHS, LORA_LR, N_EVAL,
                carrier_flat=PRIMARY_CARRIER, radio_delta=RADIO_DELTA)
            free(p_ft); r = detect(gen, clean_eval, PRIMARY_CARRIER, lcm.mu_clean); prev = gen
            save_imgs(gen, f"decay_gen_{gl}")
        P(f"    {r.summary()}")
        signals.append(max(r.t_statistic, 0.01)); results[gl] = r.to_dict()
        save_partial(partial_path, results)
    hl = compute_halflife(signals)
    P(f"\n  Half-Life: rho={hl['rho']:.4f}, k_half={hl['half_life']:.1f} gen, R2={hl['R2']:.4f}")
    results["halflife"] = hl
    save_partial(partial_path, results)
    return results

if should_run_phase("P5"):
    try: ckpt_save("P5", phase_5())
    except Exception as e: P(f"[ERR] P5: {e}"); traceback.print_exc()
else: P(_phase_reason_label(phase_decision("P5")))

# ========================= P6: FPR CONTROL =========================
def phase_6():
    P(f"\n{'='*70}\n  P6: FPR Control ({N_FPR} clean trials)\n{'='*70}")
    partial_path, partial_results = load_partial("p6_partial.json")
    if partial_results:
        P(f"  Resuming from {len(partial_results)}/{N_FPR} saved clean trials")

    for trial in range(N_FPR):
        trial_key = f"trial_{trial}"
        if trial_key in partial_results:
            P(f"\n  [Trial {trial+1}/{N_FPR}] [SKIP] cached")
            continue

        P(f"\n  [Trial {trial+1}/{N_FPR}]")
        ct = ce = gen = p_ft = None
        try:
            ct = gen_clean(N_TRAIN, prompt_pool=TRAIN_PROMPTS, seed_off=200000+trial*10000)
            ce = gen_clean(N_EVAL, prompt_pool=CLEAN_PROMPTS, seed_off=210000+trial*10000)
            p_ft, gen = do_lora(f"fpr_{trial}", ct, LORA_RANK, LORA_EPOCHS, LORA_LR, N_EVAL)
            r = detect(gen, ce, PRIMARY_CARRIER, lcm.mu_clean)
            trial_result = r.to_dict()
            partial_results[trial_key] = trial_result
            save_partial(partial_path, partial_results)
            P(f"    {r.summary()}")
        except Exception:
            # Persist finished trials before surfacing the traceback.
            save_partial(partial_path, partial_results)
            raise
        finally:
            if p_ft is not None:
                free(p_ft)
            del ct, ce, gen, p_ft
            safe_gc()

    results = [
        partial_results[f"trial_{trial}"]
        for trial in range(N_FPR)
        if f"trial_{trial}" in partial_results
    ]
    n_fp=sum(1 for d in results if d["p_value"]<0.01)
    P(f"\n  FPR: {n_fp}/{N_FPR} = {n_fp/max(len(results),1):.0%}")
    return {"trials":results,"n_fp":n_fp,"fpr":n_fp/max(len(results),1)}

if should_run_phase("P6"):
    try: ckpt_save("P6", phase_6())
    except Exception as e: P(f"[ERR] P6: {e}"); traceback.print_exc()
else: P(_phase_reason_label(phase_decision("P6")))

# ========================= P7: OWNERSHIP =========================
def phase_7():
    P(f"\n{'='*70}\n  P7: Multi-User Ownership Attribution\n{'='*70}")
    N_OT, N_OE = min(N_TRAIN,100), min(N_EVAL,50)
    clean_eval = gen_clean(N_OE, prompt_pool=CLEAN_PROMPTS, seed_off=300000)
    def carrier_for(uid):
        return injector.generate_carrier(uid,(4,64,64)).flatten().numpy().astype(np.float64)
    carriers = {uid: carrier_for(uid) for uid in range(N_USERS)}
    partial_path, results = load_partial("p7_partial.json")
    n_cached = sum(1 for k in results if k.startswith("owner_"))
    if n_cached:
        P(f"  Resuming from {n_cached}/{min(3, N_USERS)} saved owners")
    for owner in range(min(3, N_USERS)):
        owner_key = f"owner_{owner}"
        if owner_key in results:
            P(f"\n  === Owner: User {owner} === [SKIP] cached")
            continue
        P(f"\n  === Owner: User {owner} ===")
        cb = gen_clean(N_OT, prompt_pool=TRAIN_PROMPTS, seed_off=400000+owner*10000)
        wm = injector.watermark_images(pipe.vae, cb, user_id=owner, beta=BETA)
        carrier_u = carriers[owner]
        p_ft, gen = do_lora(f"owner_{owner}", wm, LORA_RANK, LORA_EPOCHS, LORA_LR, N_OE,
            carrier_flat=carrier_u, radio_delta=RADIO_DELTA)
        free(p_ft)
        attr = ownership_attribution(pipe.vae, gen, clean_eval, carriers, lcm.mu_clean, device="cuda")
        correct = (attr["attributed_user"] == owner)
        P(f"    Attributed: User {attr['attributed_user']} {'CORRECT' if correct else 'WRONG'}")
        for uid, m in attr["per_user"].items():
            tag = " ***" if uid == owner else ""
            P(f"      u{uid}: t={m.t_statistic:.2f}, p={m.p_value:.2e}{tag}")
        results[owner_key] = {"attributed": attr["attributed_user"], "correct": correct}
        save_partial(partial_path, results)
    owner_results = [v for k, v in results.items() if k.startswith("owner_") and isinstance(v, dict)]
    n_ok = sum(1 for v in owner_results if v.get("correct"))
    P(f"\n  Accuracy: {n_ok}/{len(owner_results)}")
    results["accuracy"] = n_ok / max(len(owner_results),1)
    save_partial(partial_path, results)
    return results

if should_run_phase("P7"):
    try: ckpt_save("P7", phase_7())
    except Exception as e: P(f"[ERR] P7: {e}"); traceback.print_exc()
else: P(_phase_reason_label(phase_decision("P7")))

# ========================= P8: LAMBDA ABLATION =========================
def phase_8():
    P(f"\n{'='*70}\n  P8: Delta Ablation (MNT Strength)\n{'='*70}")
    wm_spectral = load_imgs("wm_spectral")
    if not wm_spectral: P("  [SKIP] need P2 images"); return {}
    clean_eval = gen_clean(N_EVAL, prompt_pool=CLEAN_PROMPTS, seed_off=140000)
    deltas = [0.0, 1.0, 2.0, 5.0, 10.0, 20.0]
    partial_path, results = load_partial("p8_partial.json")
    if results:
        P(f"  Resuming from {len(results)}/{len(deltas)} saved deltas")
    for dv in deltas:
        delta_key = str(dv)
        if delta_key in results:
            P(f"\n  [delta={dv}] [SKIP] cached")
            continue
        P(f"\n  [delta={dv}]")
        p_ft, gen = do_lora(f"delta_{dv:.1f}", wm_spectral, LORA_RANK, LORA_EPOCHS, LORA_LR, N_EVAL,
            carrier_flat=spectral_carrier if dv > 0 else None, radio_delta=dv)
        free(p_ft)
        r = detect(gen, clean_eval, spectral_carrier, lcm.mu_clean)
        P(f"    {r.summary()}")
        results[delta_key] = r.to_dict()
        save_partial(partial_path, results)
    P(f"\n  === Delta Ablation ===")
    for dv in deltas:
        d=results.get(str(dv),{})
        mse_pred = dv**2 / 16384
        P(f"  delta={dv:>5.1f} | AUC={d.get('auc',0.5):.4f} | p={d.get('p_value',1):.2e} | "
          f"t={d.get('t_statistic',0):.2f} | MSE_pred={mse_pred:.6f}")
    return results

if should_run_phase("P8"):
    try: ckpt_save("P8", phase_8())
    except Exception as e: P(f"[ERR] P8: {e}"); traceback.print_exc()
else: P(_phase_reason_label(phase_decision("P8")))

# ========================= P8R: REFINED DELTA ABLATION =========================
def phase_8_refined():
    P(f"\n{'='*70}\n  P8R: Refined Delta Ablation (Low-Value Threshold Scan)\n{'='*70}")
    wm_spectral = load_imgs("wm_spectral")
    if not wm_spectral:
        P("  [SKIP] need P2 images")
        return {}
    clean_eval = gen_clean(N_EVAL, prompt_pool=CLEAN_PROMPTS, seed_off=141000)
    deltas = [0.05]
    partial_path, results = load_partial("p8_refined_partial.json")
    if results:
        P(f"  Resuming from {len(results)}/{len(deltas)} saved refined deltas")
    for dv in deltas:
        delta_key = str(dv)
        if delta_key in results:
            P(f"\n  [delta={dv}] [SKIP] cached")
            continue
        P(f"\n  [delta={dv}]")
        p_ft, gen = do_lora(
            f"delta_refined_{str(dv).replace('.', '_')}",
            wm_spectral,
            LORA_RANK,
            LORA_EPOCHS,
            LORA_LR,
            N_EVAL,
            carrier_flat=spectral_carrier if dv > 0 else None,
            radio_delta=dv,
        )
        free(p_ft)
        r = detect(gen, clean_eval, spectral_carrier, lcm.mu_clean)
        P(f"    {r.summary()}")
        results[delta_key] = r.to_dict()
        save_partial(partial_path, results)
    P(f"\n  === Refined Delta Ablation ===")
    for dv in deltas:
        d = results.get(str(dv), {})
        mse_pred = dv**2 / 16384
        P(
            f"  delta={dv:>5.2f} | AUC={d.get('auc',0.5):.4f} | "
            f"p={d.get('p_value',1):.2e} | t={d.get('t_statistic',0):.2f} | "
            f"MSE_pred={mse_pred:.6f}"
        )
    return results

if should_run_phase("P8R"):
    try: ckpt_save("P8R", phase_8_refined())
    except Exception as e: P(f"[ERR] P8R: {e}"); traceback.print_exc()
else: P(_phase_reason_label(phase_decision("P8R")))

# ========================= P9: BETA ABLATION =========================
def phase_9():
    P(f"\n{'='*70}\n  P9: Beta Ablation + PSNR\n{'='*70}")
    clean_base = load_imgs("clean_base")
    if not clean_base: clean_base = gen_clean(N_TRAIN, prompt_pool=TRAIN_PROMPTS, seed_off=42)
    clean_eval = gen_clean(N_EVAL, prompt_pool=CLEAN_PROMPTS, seed_off=150000)
    betas = [2.0, 5.0, 10.0, 15.0, 20.0]
    partial_path, results = load_partial("p9_partial.json")
    if results:
        P(f"  Resuming from {len(results)}/{len(betas)} saved betas")
    for bv in betas:
        beta_key = str(bv)
        if beta_key in results:
            P(f"\n  [beta={bv}] [SKIP] cached")
            continue
        P(f"\n  [beta={bv}]")
        wm = injector.watermark_images_with_carrier(pipe.vae, clean_base, PRIMARY_CARRIER, beta=bv)
        p_ft, gen = do_lora(f"beta_{bv:.1f}", wm, LORA_RANK, LORA_EPOCHS, LORA_LR, N_EVAL,
            carrier_flat=PRIMARY_CARRIER, radio_delta=RADIO_DELTA)
        free(p_ft)
        r = detect(gen, clean_eval, PRIMARY_CARRIER, lcm.mu_clean)
        P(f"    {r.summary()}")
        psnr_vals = []
        try:
            from skimage.metrics import peak_signal_noise_ratio as psnr_fn
            wm_s = injector.watermark_images_with_carrier(pipe.vae, clean_base[:30], PRIMARY_CARRIER, beta=bv)
            for i in range(min(30,len(wm_s))):
                a=np.array(clean_base[i]).astype(np.float32)/255
                b=np.array(wm_s[i]).astype(np.float32)/255
                psnr_vals.append(psnr_fn(a,b,data_range=1.0))
        except ImportError: pass
        mp = float(np.mean(psnr_vals)) if psnr_vals else 0
        d=r.to_dict(); d["psnr"]=mp
        results[beta_key] = d
        save_partial(partial_path, results)
    P(f"\n  === Beta Ablation ===")
    for bv in betas:
        d=results.get(str(bv),{})
        P(f"  beta={bv:>5.1f} | AUC={d.get('auc',0.5):.4f} | PSNR={d.get('psnr',0):.1f}dB | t={d.get('t_statistic',0):.2f}")
    return results

if should_run_phase("P9"):
    try: ckpt_save("P9", phase_9())
    except Exception as e: P(f"[ERR] P9: {e}"); traceback.print_exc()
else: P(_phase_reason_label(phase_decision("P9")))

# ========================= P9R: REFINED BETA ABLATION =========================
def phase_9_refined():
    P(f"\n{'='*70}\n  P9R: Refined Beta Ablation + PSNR (Low-Value Threshold Scan)\n{'='*70}")
    clean_base = load_imgs("clean_base")
    if not clean_base:
        clean_base = gen_clean(N_TRAIN, prompt_pool=TRAIN_PROMPTS, seed_off=42)
    clean_eval = gen_clean(N_EVAL, prompt_pool=CLEAN_PROMPTS, seed_off=151000)
    betas = [0.05]
    partial_path, results = load_partial("p9_refined_partial.json")
    if results:
        P(f"  Resuming from {len(results)}/{len(betas)} saved refined betas")
    for bv in betas:
        beta_key = str(bv)
        if beta_key in results:
            P(f"\n  [beta={bv}] [SKIP] cached")
            continue
        P(f"\n  [beta={bv}]")
        if bv > 0:
            wm = injector.watermark_images_with_carrier(pipe.vae, clean_base, PRIMARY_CARRIER, beta=bv)
        else:
            wm = clean_base
        p_ft, gen = do_lora(
            f"beta_refined_{str(bv).replace('.', '_')}",
            wm,
            LORA_RANK,
            LORA_EPOCHS,
            LORA_LR,
            N_EVAL,
            carrier_flat=PRIMARY_CARRIER if bv > 0 else None,
            radio_delta=RADIO_DELTA if bv > 0 else 0.0,
        )
        free(p_ft)
        r = detect(gen, clean_eval, PRIMARY_CARRIER, lcm.mu_clean)
        P(f"    {r.summary()}")
        psnr_vals = []
        try:
            from skimage.metrics import peak_signal_noise_ratio as psnr_fn
            if bv > 0:
                wm_s = injector.watermark_images_with_carrier(pipe.vae, clean_base[:30], PRIMARY_CARRIER, beta=bv)
            else:
                wm_s = clean_base[:30]
            for i in range(min(30, len(wm_s))):
                a = np.array(clean_base[i]).astype(np.float32) / 255
                b = np.array(wm_s[i]).astype(np.float32) / 255
                psnr_vals.append(psnr_fn(a, b, data_range=1.0))
        except ImportError:
            pass
        mp = float(np.mean(psnr_vals)) if psnr_vals else 0
        d = r.to_dict()
        d["psnr"] = mp
        results[beta_key] = d
        save_partial(partial_path, results)
    P(f"\n  === Refined Beta Ablation ===")
    for bv in betas:
        d = results.get(str(bv), {})
        P(
            f"  beta={bv:>5.2f} | AUC={d.get('auc',0.5):.4f} | "
            f"PSNR={d.get('psnr',0):.1f}dB | t={d.get('t_statistic',0):.2f}"
        )
    return results

if should_run_phase("P9R"):
    try: ckpt_save("P9R", phase_9_refined())
    except Exception as e: P(f"[ERR] P9R: {e}"); traceback.print_exc()
else: P(_phase_reason_label(phase_decision("P9R")))

# ========================= FINAL SUMMARY =========================
P(f"\n{'='*70}")
P(f"  FINAL SUMMARY")
P(f"{'='*70}")

p1=ckpt_get("P1"); p2=ckpt_get("P2"); p3=ckpt_get("P3"); p4=ckpt_get("P4")
p5=ckpt_get("P5"); p6=ckpt_get("P6"); p7=ckpt_get("P7"); p8=ckpt_get("P8")
p8r=ckpt_get("P8R"); p9=ckpt_get("P9"); p9r=ckpt_get("P9R")

if p1:
    dd=p1.get("direct",{})
    P(f"\n  [P1] Direct detection: AUC={dd.get('auc',0):.4f}, t={dd.get('t_statistic',0):.2f}")

if p3:
    P(f"\n  [P3] CROSS-OPERATOR RADIOACTIVITY (key result):")
    P(f"  {'Operator':<22} | {'AUC':>6} | {'t-stat':>7} | {'p-value':>12}")
    P(f"  {'-'*55}")
    for name, d in p3.items():
        if isinstance(d, dict) and "auc" in d:
            P(f"  {name:<22} | {d['auc']:>6.4f} | {d['t_statistic']:>7.2f} | {d['p_value']:>12.2e}")

if p4:
    sp=p4.get("spectral",{}); rd=p4.get("random",{})
    P(f"\n  [P4] Spectral AUC={sp.get('auc',0):.4f}  Random AUC={rd.get('auc',0):.4f}")

if p5:
    hl=p5.get("halflife",{})
    P(f"\n  [P5] Half-Life = {hl.get('half_life','?')} gen (rho={hl.get('rho',0):.4f})")

if p6:
    P(f"\n  [P6] FPR: {p6.get('n_fp',0)}/{N_FPR} = {p6.get('fpr',0):.0%}")

if p7:
    P(f"\n  [P7] Ownership accuracy: {p7.get('accuracy',0):.0%}")

if p8:
    P(f"\n  [P8] Delta ablation:")
    for k, d in p8.items():
        if isinstance(d, dict) and "auc" in d:
            P(f"    delta={k:>5} -> AUC={d['auc']:.4f}")

if p8r:
    P(f"\n  [P8R] Refined delta ablation:")
    for k, d in p8r.items():
        if isinstance(d, dict) and "auc" in d:
            P(f"    delta={k:>5} -> AUC={d['auc']:.4f}")

if p9:
    P(f"\n  [P9] Beta ablation:")
    for k, d in p9.items():
        if isinstance(d, dict) and "auc" in d:
            P(f"    beta={k:>5} -> AUC={d['auc']:.4f}, PSNR={d.get('psnr',0):.1f}dB")

if p9r:
    P(f"\n  [P9R] Refined beta ablation:")
    for k, d in p9r.items():
        if isinstance(d, dict) and "auc" in d:
            P(f"    beta={k:>5} -> AUC={d['auc']:.4f}, PSNR={d.get('psnr',0):.1f}dB")

P(f"\n{'='*70}")
P(f"  COMPLETE | Output: {RUN}")
P(f"{'='*70}")
ckpt_save("FINAL", {"status": "complete"})
safe_gc()
