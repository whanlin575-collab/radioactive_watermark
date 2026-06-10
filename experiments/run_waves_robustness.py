"""
WAVES-Style Robustness Evaluation for Training Data Provenance
================================================================

Migrates the WAVES benchmark (single-image watermark robustness) to
training-data-level radioactive provenance evaluation.

Core paradigm shift from WAVES:
  WAVES:   watermark_image → attack(image) → detect(attacked_image)
  Ours:    watermark(training_set) → attack(training_set) → finetune(attacked_set)
           → generate(model_outputs) → detect(provenance_signal)

This script tests whether the radioactive provenance signal survives
when an adversary corrupts the training data before fine-tuning.

Attack categories (faithful to WAVES paper Table 1):
  Distortions:   rotation, resizedcrop, erasing, brightness, contrast,
                 blurring, noise, compression  (8 types × multi-strength)
  Combinations:  Geo, Photo, Degradation, All
  Regeneration:  VAE recon (SD-VAE), Diffusion purification (SDEdit),
                 Rinse (multi-round SDEdit)
  Adversarial:   PGD embedding attack (L2/L∞ in SD-VAE latent space)

WAVES distortion strengths follow the original paper (Table 5):
  strength ∈ [0, 1] linearly maps to [param_low, param_high].

Usage:
  python run_waves_robustness.py --attack-group quick
  python run_waves_robustness.py --attack-group distortion
  python run_waves_robustness.py --attack-group all
  python run_waves_robustness.py --attacks Dist-JPEG Dist-Noise Regen-VAE
"""
from __future__ import annotations

import argparse
import copy
import gc
import io
import json
import os
import random
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
WAVES_ROOT = os.path.abspath(os.path.join(PROJECT_ROOT, "..", "baselines", "WAVES"))
if os.path.isdir(WAVES_ROOT):
    sys.path.insert(0, WAVES_ROOT)
    sys.path.insert(0, os.path.join(WAVES_ROOT, "adversarial"))
    sys.path.insert(0, os.path.join(WAVES_ROOT, "adversarial", "feature_extractors"))
    sys.path.insert(0, os.path.join(WAVES_ROOT, "regeneration"))
os.chdir(os.environ.get("RADIO_WORK_DIR", PROJECT_ROOT))
os.environ.update({"TRANSFORMERS_VERBOSITY": "error", "PYTHONUNBUFFERED": "1",
                    "WANDB_DISABLED": "true"})

if __name__ != "__main__":
    raise SystemExit(0)
from multiprocessing import freeze_support; freeze_support()

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image, ImageFilter, ImageEnhance
from protocol_alignment import default_caption_file, prompt_batch, sample_prompt_splits

HAVE_WAVES_DISTORTIONS = False
HAVE_WAVES_ADV = False
HAVE_WAVES_REGEN_VAE = False
WAVES_IMPORT_ERRORS: Dict[str, str] = {}

try:
    from distortions.distortions import (
        apply_distortion as waves_apply_distortion,
        relative_strength_to_absolute as waves_strength_to_absolute,
        distortion_strength_paras as waves_distortion_strength_paras,
    )
    HAVE_WAVES_DISTORTIONS = True
except Exception as ex:
    WAVES_IMPORT_ERRORS["distortions"] = repr(ex)

try:
    from adversarial.embedding import WarmupPGDEmbedding
    from adversarial.feature_extractors import ResNet18Embedding, ClipEmbedding, VAEEmbedding
    HAVE_WAVES_ADV = True
except Exception as ex:
    WAVES_IMPORT_ERRORS["adversarial"] = repr(ex)

try:
    import diffusers as _waves_diffusers
    if not hasattr(_waves_diffusers, "ReSDPipeline"):
        class _MissingReSDPipeline:
            @classmethod
            def from_pretrained(cls, *args, **kwargs):
                raise ImportError("WAVES ReSDPipeline is unavailable in current diffusers build")
        _waves_diffusers.ReSDPipeline = _MissingReSDPipeline
    from regen import VAEWMAttacker as WavesVAEWMAttacker
    HAVE_WAVES_REGEN_VAE = True
except Exception as ex:
    WAVES_IMPORT_ERRORS["regen_vae"] = repr(ex)

# ════════════════════════════════════════════════════════════════════
#  Protocol Parameters (aligned with LSR / HMark / BitMark)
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
BETA        = 3.0
KEY_SEED    = 2025
RADIO_DELTA = 5.0

def P(m): print(m, flush=True)
def safe_gc():
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()

def set_random_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


# ════════════════════════════════════════════════════════════════════
#  WAVES-Faithful Distortion Implementations
#  Reference: WAVES distortions/distortions.py (ICLR 2024)
# ════════════════════════════════════════════════════════════════════

# Strength parameter ranges (WAVES Table 5)
DISTORTION_STRENGTH_PARAMS = (
    dict(waves_distortion_strength_paras)
    if HAVE_WAVES_DISTORTIONS
    else {
        "rotation":      (0,  45),
        "resizedcrop":   (1,  0.5),
        "erasing":       (0,  0.25),
        "brightness":    (1,  2),
        "contrast":      (1,  2),
        "blurring":      (0,  20),
        "noise":         (0,  0.1),
        "compression":   (90, 10),
    }
)

def _relative_to_absolute(strength: float, distortion_type: str) -> float:
    """WAVES convention: strength ∈ [0,1] → [low, high]."""
    if HAVE_WAVES_DISTORTIONS:
        return float(waves_strength_to_absolute(strength, distortion_type))
    lo, hi = DISTORTION_STRENGTH_PARAMS[distortion_type]
    val = lo + strength * (hi - lo)
    return max(min(lo, hi), min(max(lo, hi), val))

def _img_to_tensor(img: Image.Image) -> torch.Tensor:
    return T.ToTensor()(img)

def _tensor_to_img(t: torch.Tensor) -> Image.Image:
    return T.ToPILImage()(t.clamp(0, 1))


def apply_single_distortion(img: Image.Image, dist_type: str,
                            strength: float, seed: int = 0) -> Image.Image:
    """Apply one WAVES distortion to a single PIL image.

    Prefer the official WAVES operator implementation when available; otherwise
    fall back to a local compatibility copy.
    """
    if HAVE_WAVES_DISTORTIONS:
        return waves_apply_distortion(
            [img],
            dist_type,
            strength=strength,
            distortion_seed=seed,
            same_operation=True,
            relative_strength=True,
            return_image=True,
        )[0]

    set_random_seed(seed)
    s = _relative_to_absolute(strength, dist_type)

    if dist_type == "rotation":
        return TF.rotate(img, float(s))

    elif dist_type == "resizedcrop":
        i, j, h, w = T.RandomResizedCrop.get_params(img, scale=(s, s), ratio=(1, 1))
        return TF.resized_crop(img, i, j, h, w, img.size)

    elif dist_type == "erasing":
        t = _img_to_tensor(img).unsqueeze(0)
        i, j, h, w, v = T.RandomErasing.get_params(t, scale=(s, s), ratio=(1, 1), value=[0])
        t = TF.erase(t, i, j, h, w, v)
        return _tensor_to_img(t.squeeze(0))

    elif dist_type == "brightness":
        return ImageEnhance.Brightness(img).enhance(s)

    elif dist_type == "contrast":
        return ImageEnhance.Contrast(img).enhance(s)

    elif dist_type == "blurring":
        ks = max(int(s), 1)
        return img.filter(ImageFilter.GaussianBlur(ks))

    elif dist_type == "noise":
        t = _img_to_tensor(img)
        t = (t + torch.randn_like(t) * s).clamp(0, 1)
        return _tensor_to_img(t)

    elif dist_type == "compression":
        q = max(1, int(s))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=q)
        buf.seek(0)
        return Image.open(buf).convert("RGB").copy()

    raise ValueError(f"Unknown distortion: {dist_type}")


def apply_distortion_batch(images: List[Image.Image], dist_type: str,
                           strength: float, seed: int = 42) -> List[Image.Image]:
    """Apply WAVES distortion to a batch of images."""
    if HAVE_WAVES_DISTORTIONS:
        return waves_apply_distortion(
            images,
            dist_type,
            strength=strength,
            distortion_seed=seed,
            same_operation=False,
            relative_strength=True,
            return_image=True,
        )
    return [apply_single_distortion(img, dist_type, strength, seed=seed + i)
            for i, img in enumerate(images)]


# ════════════════════════════════════════════════════════════════════
#  Combination Attacks (WAVES DistCom-*)
# ════════════════════════════════════════════════════════════════════

def apply_combo_geo(images: List[Image.Image], strength: float, seed: int = 42) -> List[Image.Image]:
    imgs = apply_distortion_batch(images, "rotation", strength, seed)
    imgs = apply_distortion_batch(imgs, "resizedcrop", strength, seed + 10000)
    return imgs

def apply_combo_photo(images: List[Image.Image], strength: float, seed: int = 42) -> List[Image.Image]:
    imgs = apply_distortion_batch(images, "brightness", strength, seed)
    imgs = apply_distortion_batch(imgs, "contrast", strength, seed + 10000)
    imgs = apply_distortion_batch(imgs, "blurring", strength, seed + 20000)
    return imgs

def apply_combo_deg(images: List[Image.Image], strength: float, seed: int = 42) -> List[Image.Image]:
    imgs = apply_distortion_batch(images, "compression", strength, seed)
    imgs = apply_distortion_batch(imgs, "noise", strength, seed + 10000)
    return imgs

def apply_combo_all(images: List[Image.Image], strength: float, seed: int = 42) -> List[Image.Image]:
    imgs = apply_combo_geo(images, strength, seed)
    imgs = apply_combo_photo(imgs, strength, seed + 30000)
    imgs = apply_combo_deg(imgs, strength, seed + 60000)
    return imgs


# ════════════════════════════════════════════════════════════════════
#  Regeneration Attacks (WAVES Regen-*)
# ════════════════════════════════════════════════════════════════════

def build_vae_regen(pipe):
    """Regen-VAE: prefer official WAVES compressai attacker."""
    def fn(images: List[Image.Image], **_kw) -> List[Image.Image]:
        if HAVE_WAVES_REGEN_VAE:
            try:
                attacker = WavesVAEWMAttacker("bmshj2018-factorized", strength=1, metric="mse", device=pipe.device)
                return [attacker.attack(img, pipe.device) for img in images]
            except Exception as ex:
                P(f"    [WARN] official WAVES Regen-VAE failed; fallback to local SD-VAE reconstruction: {ex}")
                safe_gc()

        tf = T.Compose([T.Resize(512), T.CenterCrop(512), T.ToTensor(),
                        T.Normalize([0.5]*3, [0.5]*3)])
        vae = pipe.vae
        out = []
        for img in images:
            t = tf(img).unsqueeze(0).to(vae.device, dtype=vae.dtype)
            with torch.no_grad():
                lat = vae.encode(t).latent_dist.sample() * vae.config.scaling_factor
                rec = vae.decode(lat / vae.config.scaling_factor).sample
            pix = ((rec.squeeze().permute(1,2,0).float().cpu().numpy() + 1) / 2 * 255)
            out.append(Image.fromarray(pix.clip(0, 255).astype(np.uint8)))
        return out
    return fn

def build_diffusion_purify(pipe, noise_step: int = 60):
    """Regen-Diff: SDEdit-style — add noise at timestep then denoise.

    Faithful to WAVES DiffWMAttacker: noise is added at a single timestep,
    denoising runs from that point forward.
    """
    from diffusers import DDIMScheduler

    def fn(images: List[Image.Image], **_kw) -> List[Image.Image]:
        vae = pipe.vae
        unet = pipe.unet
        scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
        scheduler.set_timesteps(50)

        head_start_step = 50 - max(noise_step // 20, 1)
        start_idx = max(head_start_step, 0)

        tf = T.Compose([T.Resize(512), T.CenterCrop(512), T.ToTensor(),
                        T.Normalize([0.5]*3, [0.5]*3)])

        # Build a dummy text embedding (empty prompt)
        with torch.no_grad():
            tok = pipe.tokenizer([""], padding="max_length",
                                  max_length=pipe.tokenizer.model_max_length,
                                  truncation=True, return_tensors="pt")
            empty_enc = pipe.text_encoder(tok.input_ids.to(vae.device))[0]
            # For classifier-free guidance, stack uncond + cond (both empty here)
            text_emb = torch.cat([empty_enc, empty_enc], dim=0)

        out = []
        for img in images:
            t = tf(img).unsqueeze(0).to(vae.device, dtype=vae.dtype)
            with torch.no_grad():
                lat = vae.encode(t).latent_dist.sample() * vae.config.scaling_factor

                noise = torch.randn_like(lat)
                ts_val = scheduler.timesteps[max(start_idx - 1, 0)]
                noised = scheduler.add_noise(lat, noise, ts_val)

                for ti in scheduler.timesteps[start_idx:]:
                    lat_in = torch.cat([noised, noised])
                    pred = unet(lat_in, ti, encoder_hidden_states=text_emb).sample
                    pred_uncond, pred_cond = pred.chunk(2)
                    pred = pred_uncond + GUIDANCE * (pred_cond - pred_uncond)
                    noised = scheduler.step(pred, ti, noised).prev_sample

                rec = vae.decode(noised / vae.config.scaling_factor).sample
            pix = ((rec.squeeze().permute(1,2,0).float().cpu().numpy() + 1) / 2 * 255)
            out.append(Image.fromarray(pix.clip(0, 255).astype(np.uint8)))
        return out
    return fn


# ════════════════════════════════════════════════════════════════════
#  Adversarial Embedding Attack (WAVES AdvEmb-*)
#  PGD in VAE latent space — adapted for training data provenance
# ════════════════════════════════════════════════════════════════════

def build_adv_vae_embed(pipe, eps_strength: int = 4, n_steps: int = 100, encoder: str = "klvae8"):
    """AdvEmb: prefer official WAVES PGD embedding attacker when available."""
    eps = eps_strength / 255.0
    alpha = 0.05 * eps

    def fn(images: List[Image.Image], **_kw) -> List[Image.Image]:
        if HAVE_WAVES_ADV:
            try:
                if encoder == "resnet18":
                    embedding_model = ResNet18Embedding("last")
                elif encoder == "clip":
                    embedding_model = ClipEmbedding()
                else:
                    embedding_model = VAEEmbedding("stabilityai/sd-vae-ft-mse")
                embedding_model = embedding_model.to(pipe.device)
                embedding_model.eval()

                attack = WarmupPGDEmbedding(
                    model=embedding_model,
                    eps=eps,
                    alpha=alpha,
                    steps=n_steps,
                    device=pipe.device,
                )
                tf = T.Compose([T.Resize(512), T.CenterCrop(512), T.ToTensor()])
                batch = torch.stack([tf(img) for img in images]).to(pipe.device)
                adv_images = attack.forward(batch)
                del embedding_model, attack
                safe_gc()
                return [_tensor_to_img(img.detach().cpu()) for img in adv_images]
            except Exception as ex:
                P(f"    [WARN] official WAVES AdvEmb-{encoder} failed; fallback to local SD-VAE PGD: {ex}")
                safe_gc()

        vae = pipe.vae
        tf = T.Compose([T.Resize(512), T.CenterCrop(512), T.ToTensor()])
        out = []
        for img in images:
            x = tf(img).unsqueeze(0).to(vae.device)

            with torch.no_grad():
                orig_lat = vae.encode(x.to(vae.dtype)).latent_dist.mean

            adv = x.clone().detach()
            adv = adv + torch.empty_like(adv).uniform_(-eps, eps)
            adv = adv.clamp(0, 1).detach()

            for _ in range(n_steps):
                adv.requires_grad_(True)
                lat = vae.encode(adv.to(vae.dtype)).latent_dist.mean
                loss = F.mse_loss(lat, orig_lat)
                grad = torch.autograd.grad(loss, adv, retain_graph=False)[0]
                adv = adv.detach() + alpha * grad.sign()
                delta = (adv - x).clamp(-eps, eps)
                adv = (x + delta).clamp(0, 1).detach()

            rec = _tensor_to_img(adv.squeeze(0).cpu())
            out.append(rec)
        return out
    return fn


# ════════════════════════════════════════════════════════════════════
#  Attack Registry
# ════════════════════════════════════════════════════════════════════

# (attack_name, strength_levels as list of (label, relative_strength))
ATTACK_CONFIGS: List[Tuple[str, str, List[Tuple[str, float]]]] = [
    # Distortion attacks — WAVES strength convention ∈ [0, 1]
    ("Dist-JPEG",       "compression",  [("q90", 0.0), ("q75", 0.19), ("q50", 0.5), ("q25", 0.81), ("q10", 1.0)]),
    ("Dist-Resize",     "resizedcrop",  [("s0.9", 0.2), ("s0.75", 0.5), ("s0.5", 1.0)]),
    ("Dist-Rotation",   "rotation",     [("d5", 0.11), ("d15", 0.33), ("d30", 0.67), ("d45", 1.0)]),
    ("Dist-Erase",      "erasing",      [("e5pct", 0.2), ("e15pct", 0.6), ("e25pct", 1.0)]),
    ("Dist-Bright",     "brightness",   [("f1.2", 0.2), ("f1.5", 0.5), ("f2.0", 1.0)]),
    ("Dist-Contrast",   "contrast",     [("f1.2", 0.2), ("f1.5", 0.5), ("f2.0", 1.0)]),
    ("Dist-Blur",       "blurring",     [("k2", 0.1), ("k5", 0.25), ("k10", 0.5), ("k20", 1.0)]),
    ("Dist-Noise",      "noise",        [("s0.01", 0.1), ("s0.02", 0.2), ("s0.05", 0.5), ("s0.1", 1.0)]),
]

COMBO_CONFIGS: List[Tuple[str, Callable, List[Tuple[str, float]]]] = [
    ("DistCom-Geo",   apply_combo_geo,   [("mild", 0.2), ("med", 0.5), ("strong", 1.0)]),
    ("DistCom-Photo", apply_combo_photo, [("mild", 0.2), ("med", 0.5), ("strong", 1.0)]),
    ("DistCom-Deg",   apply_combo_deg,   [("mild", 0.2), ("med", 0.5), ("strong", 1.0)]),
    ("DistCom-All",   apply_combo_all,   [("mild", 0.2), ("med", 0.5), ("strong", 1.0)]),
]

# Regeneration & adversarial configs (pipe-dependent, registered after model load)
REGEN_LEVELS = [("t20", 20), ("t40", 40), ("t60", 60), ("t80", 80)]
ADV_LEVELS   = [("eps2", 2), ("eps4", 4), ("eps8", 8)]
ADV_CONFIGS  = {
    "AdvEmbB-RN18": ("resnet18", ADV_LEVELS),
    "AdvEmbB-CLIP": ("clip", ADV_LEVELS),
    "AdvEmbG-KLVAE8": ("klvae8", ADV_LEVELS),
}

ATTACK_GROUPS = {
    "quick":       ["Dist-JPEG", "Dist-Noise", "Dist-Rotation", "Dist-Blur", "DistCom-All", "Regen-VAE"],
    "distortion":  [c[0] for c in ATTACK_CONFIGS],
    "combination": [c[0] for c in COMBO_CONFIGS],
    "regeneration":["Regen-VAE", "Regen-Diff", "Rinse-2xVAE", "Rinse-4xVAE"],
    "adversarial": ["AdvEmbB-RN18", "AdvEmbB-CLIP", "AdvEmbG-KLVAE8"],
    "all":         [c[0] for c in ATTACK_CONFIGS] + [c[0] for c in COMBO_CONFIGS] +
                   ["Regen-VAE", "Regen-Diff", "Rinse-2xVAE", "Rinse-4xVAE",
                    "AdvEmbB-RN18", "AdvEmbB-CLIP", "AdvEmbG-KLVAE8"],
}


# ════════════════════════════════════════════════════════════════════
#  CLI
# ════════════════════════════════════════════════════════════════════
parser = argparse.ArgumentParser(description="WAVES-style robustness: training-data provenance")
parser.add_argument("--caption-file", default=os.environ.get("ALIGN_CAPTION_FILE",
                    str(default_caption_file(os.getcwd()))))
parser.add_argument("--seed", type=int, default=int(os.environ.get("ALIGN_SEED", "2025")))
parser.add_argument("--key-seed", type=int, default=KEY_SEED)
parser.add_argument("--attack-group", default="quick", choices=list(ATTACK_GROUPS.keys()))
parser.add_argument("--attacks", nargs="*", default=None)
parser.add_argument("--resume-run", default=None)
parser.add_argument("--lora-epochs", type=int, default=LORA_EPOCHS)
parser.add_argument("--beta", type=float, default=BETA, help="LSR latent watermark strength; beta=3 is residual-Pareto selected")
parser.add_argument("--strength-limit", type=int, default=99)
args = parser.parse_args()
LORA_EPOCHS = args.lora_epochs
BETA = args.beta

SELECTED_ATTACKS = args.attacks if args.attacks else ATTACK_GROUPS[args.attack_group]

# ════════════════════════════════════════════════════════════════════
#  Setup directories + checkpointing
# ════════════════════════════════════════════════════════════════════
PROMPT_SPLITS = sample_prompt_splits(
    args.caption_file, seed=args.seed,
    train_count=N_TRAIN, eval_count=N_EVAL, clean_count=N_CLEAN,
    carrier_count=max(N_TRAIN, 128))

base_dir = os.path.join(os.getcwd(), "results", "waves_robustness")
os.makedirs(base_dir, exist_ok=True)
RUN = os.path.abspath(args.resume_run) if args.resume_run else os.path.join(base_dir, datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
os.makedirs(RUN, exist_ok=True)

CKPT_PATH = os.path.join(RUN, "checkpoint.json")
_ckpt: Dict[str, Any] = {"phases": {}, "results": {}, "params": {
    "N_TRAIN": N_TRAIN, "N_EVAL": N_EVAL, "LORA_RANK": LORA_RANK,
    "LORA_EPOCHS": LORA_EPOCHS, "RADIO_DELTA": RADIO_DELTA,
    "BETA": BETA, "KEY_SEED": args.key_seed,
    "selected_attacks": SELECTED_ATTACKS,
}}
if os.path.exists(CKPT_PATH):
    try:
        with open(CKPT_PATH, "r") as f:
            _ckpt.update(json.load(f))
    except Exception:
        pass

def ckpt_done(p): return p in _ckpt["phases"]
def ckpt_save(p, r=None):
    _ckpt["phases"][p] = datetime.now().isoformat()
    if r: _ckpt["results"][p] = r
    with open(CKPT_PATH, "w") as f: json.dump(_ckpt, f, indent=2, default=str)
def ckpt_get(p): return _ckpt["results"].get(p, {})

P(f"\n{'='*72}")
P(f"  WAVES Robustness — Training-Data Provenance Evaluation")
P(f"  Attacks : {', '.join(SELECTED_ATTACKS)}")
P(f"  Output  : {RUN}")
P(f"{'='*72}\n")


# ════════════════════════════════════════════════════════════════════
#  Load Model
# ════════════════════════════════════════════════════════════════════
def _find_model():
    env_val = os.environ.get("RADIO_MODEL_DIR")
    if env_val and os.path.isdir(env_val) and os.path.isdir(os.path.join(env_val, "vae")):
        return os.path.abspath(env_val)
    for n in ["stable-diffusion-v1-4", "stable-diffusion-v1-5-main", "stable-diffusion-2-1-base"]:
        p = os.path.join(os.getcwd(), "model", n)
        if os.path.isdir(p) and os.path.isdir(os.path.join(p, "vae")): return p
    return "runwayml/stable-diffusion-v1-5"

LOCAL_MODEL = _find_model()
P(f"[LOAD] {os.path.basename(LOCAL_MODEL)}")

from diffusers import StableDiffusionPipeline, DDIMScheduler
pipe = StableDiffusionPipeline.from_pretrained(LOCAL_MODEL, torch_dtype=torch.float16, safety_checker=None)
pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
pipe = pipe.to("cuda"); pipe.set_progress_bar_config(disable=True)
try: pipe.enable_vae_tiling()
except: pass

from radioactive.core.semantic_injector import SemanticRadioactiveInjector
from radioactive.core.latent_carrier import LatentCarrierManager, encode_images_batch
from radioactive.core.radioactivity_detector import full_detection
from radioactive.core.spectral_carrier import SpectralCarrierOptimizer
from radioactive.train.finetune import LoRAFineTuner
from radioactive.config import RadioactiveConfig

injector = SemanticRadioactiveInjector(beta=BETA, key_seed=args.key_seed)


# ════════════════════════════════════════════════════════════════════
#  Phase 0: Prepare watermarked training data + carrier
# ════════════════════════════════════════════════════════════════════
phase = "P0_prepare"
if not ckpt_done(phase):
    P("\n[Phase 0] Prepare carrier + watermarked training data + clean eval")
    t0 = time.time()

    P("  [0.1] Generate clean base images...")
    clean_base = []
    for s in range(0, N_TRAIN, GEN_BATCH):
        e = min(s + GEN_BATCH, N_TRAIN)
        ps = prompt_batch(PROMPT_SPLITS.train, s, e)
        gs = [torch.Generator("cpu").manual_seed(42 + i) for i in range(s, e)]
        r = pipe(ps, num_inference_steps=INFER_STEPS, guidance_scale=GUIDANCE, generator=gs)
        clean_base.extend(r.images)
        if e % 50 == 0 or e == N_TRAIN: P(f"    {e}/{N_TRAIN}")
    os.makedirs(os.path.join(RUN, "clean_base"), exist_ok=True)
    for i, img in enumerate(clean_base): img.save(os.path.join(RUN, "clean_base", f"{i:04d}.png"))

    P("  [0.2] Spectral carrier optimization...")
    sco = SpectralCarrierOptimizer(n_power_iter=30, n_samples=80, seed=args.key_seed, t_low=20, t_high=500)
    carriers_arr, _ = sco.compute_optimal_carrier(pipe, PROMPT_SPLITS.carrier, device="cuda", n_carriers=1)
    spectral_carrier = carriers_arr[0]
    np.savez_compressed(os.path.join(RUN, "spectral_carrier.npz"), v=spectral_carrier)

    P("  [0.3] Watermark injection...")
    wm_spectral = injector.watermark_images_with_carrier(
        pipe.vae,
        clean_base,
        spectral_carrier,
        beta=BETA,
        residual_preserve=True,
    )
    os.makedirs(os.path.join(RUN, "wm_spectral"), exist_ok=True)
    for i, img in enumerate(wm_spectral): img.save(os.path.join(RUN, "wm_spectral", f"{i:04d}.png"))

    P("  [0.4] Clean eval images...")
    clean_eval = []
    for s in range(0, N_CLEAN, GEN_BATCH):
        e = min(s + GEN_BATCH, N_CLEAN)
        ps = prompt_batch(PROMPT_SPLITS.clean, s, e)
        gs = [torch.Generator("cpu").manual_seed(60000 + i) for i in range(s, e)]
        r = pipe(ps, num_inference_steps=INFER_STEPS, guidance_scale=GUIDANCE, generator=gs)
        clean_eval.extend(r.images)
    os.makedirs(os.path.join(RUN, "clean_eval"), exist_ok=True)
    for i, img in enumerate(clean_eval): img.save(os.path.join(RUN, "clean_eval", f"{i:04d}.png"))

    P("  [0.5] Calibrate detector...")
    cl_lat = encode_images_batch(pipe.vae, clean_eval, "cuda", batch_size=16)
    lcm = LatentCarrierManager(); lcm.calibrate_clean(cl_lat)
    lcm.save(os.path.join(RUN, "latent_carrier.npz"))

    P("  [0.6] Baseline detection (pre-attack sanity)...")
    r_base = full_detection(pipe.vae, wm_spectral[:N_EVAL], clean_eval,
                            spectral_carrier, lcm.mu_clean, alpha=0.01, device="cuda")
    P(f"    Direct: {r_base.summary()}")
    ckpt_save(phase, {"duration_sec": time.time() - t0, "direct_detection": r_base.to_dict()})
else:
    P("\n[Phase 0] [SKIP] cached")

# Reload saved artifacts
spectral_carrier = np.load(os.path.join(RUN, "spectral_carrier.npz"))["v"]
lcm = LatentCarrierManager.load(os.path.join(RUN, "latent_carrier.npz"))

def load_imgs(folder):
    d = os.path.join(RUN, folder)
    if not os.path.isdir(d): return []
    return [Image.open(os.path.join(d, f)).convert("RGB")
            for f in sorted(os.listdir(d)) if f.endswith(".png")]

wm_spectral = load_imgs("wm_spectral")
clean_eval  = load_imgs("clean_eval")
clean_base  = load_imgs("clean_base")
P(f"  Loaded: {len(wm_spectral)} wm / {len(clean_eval)} eval / {len(clean_base)} base")


# ════════════════════════════════════════════════════════════════════
#  Build pipe-dependent attacks
# ════════════════════════════════════════════════════════════════════
_vae_regen_fn = build_vae_regen(pipe)

REGEN_REGISTRY: Dict[str, List[Tuple[str, Callable]]] = {
    "Regen-VAE": [("default", _vae_regen_fn)],
    "Rinse-2xVAE": [("default", lambda imgs: _vae_regen_fn(_vae_regen_fn(imgs)))],
    "Rinse-4xVAE": [("default", lambda imgs: _vae_regen_fn(_vae_regen_fn(_vae_regen_fn(_vae_regen_fn(imgs)))))],
}

for label, ns in REGEN_LEVELS:
    fn = build_diffusion_purify(pipe, noise_step=ns)
    REGEN_REGISTRY.setdefault("Regen-Diff", []).append((label, fn))

for attack_name, (encoder, levels) in ADV_CONFIGS.items():
    for label, eps in levels:
        fn = build_adv_vae_embed(pipe, eps_strength=eps, n_steps=80, encoder=encoder)
        REGEN_REGISTRY.setdefault(attack_name, []).append((label, fn))


# ════════════════════════════════════════════════════════════════════
#  Core helpers: clone pipe, LoRA train, detect
# ════════════════════════════════════════════════════════════════════
def clone_pipe():
    src = pipe.unet._orig_mod if hasattr(pipe.unet, "_orig_mod") else pipe.unet
    p = StableDiffusionPipeline(
        vae=pipe.vae, text_encoder=pipe.text_encoder, tokenizer=pipe.tokenizer,
        unet=copy.deepcopy(src), scheduler=DDIMScheduler.from_config(pipe.scheduler.config),
        safety_checker=None, feature_extractor=None)
    p.set_progress_bar_config(disable=True)
    return p

def do_lora_and_detect(label: str, train_imgs: List[Image.Image]) -> Dict[str, Any]:
    out_dir = os.path.join(RUN, f"lora_{label}")
    cfg = RadioactiveConfig(
        model_id=LOCAL_MODEL, lora_rank=LORA_RANK, lora_alpha=LORA_RANK,
        lora_epochs=LORA_EPOCHS, lora_batch_size=LORA_BATCH, lora_lr=LORA_LR,
        num_inference_steps=INFER_STEPS, output_dir=out_dir,
        radio_delta=RADIO_DELTA, radio_warmup_frac=0.2)
    ft = LoRAFineTuner(cfg)
    p = clone_pipe()
    t0 = time.time()
    p = ft.finetune(p, images=train_imgs,
                    prompts=prompt_batch(PROMPT_SPLITS.train, 0, len(train_imgs)),
                    carrier_flat=spectral_carrier)
    train_sec = time.time() - t0
    P(f"    LoRA trained {train_sec:.0f}s")
    gen = ft.generate(p, PROMPT_SPLITS.eval, n_images=N_EVAL)
    del p; safe_gc()
    r = full_detection(pipe.vae, gen, clean_eval, spectral_carrier, lcm.mu_clean,
                       alpha=0.01, device="cuda")
    return {**r.to_dict(), "train_sec": train_sec}


def compute_quality(orig: List[Image.Image], atk: List[Image.Image]) -> Dict[str, float]:
    n = min(len(orig), len(atk), 50)
    psnr_vals = []
    for i in range(n):
        a = np.array(orig[i].resize((512,512))).astype(np.float32) / 255.0
        b = np.array(atk[i].resize((512,512))).astype(np.float32) / 255.0
        mse = np.mean((a - b) ** 2)
        psnr_vals.append(10 * np.log10(1.0 / max(mse, 1e-10)))
    result: Dict[str, float] = {"psnr_mean": float(np.mean(psnr_vals)), "psnr_std": float(np.std(psnr_vals))}
    try:
        import lpips as lpips_lib
        loss_fn = lpips_lib.LPIPS(net='alex').to("cuda")
        tf_lp = T.Compose([T.Resize(256), T.CenterCrop(256), T.ToTensor()])
        lp_vals = []
        for i in range(n):
            t1 = tf_lp(orig[i]).unsqueeze(0).to("cuda") * 2 - 1
            t2 = tf_lp(atk[i]).unsqueeze(0).to("cuda") * 2 - 1
            with torch.no_grad(): lp_vals.append(loss_fn(t1, t2).item())
        result["lpips_mean"] = float(np.mean(lp_vals))
        result["lpips_std"] = float(np.std(lp_vals))
        del loss_fn; safe_gc()
    except Exception as e:
        P(f"    [WARN] LPIPS: {e}")
        result["lpips_mean"] = -1
    return result


# ════════════════════════════════════════════════════════════════════
#  Phase 1: No-attack baseline
# ════════════════════════════════════════════════════════════════════
phase = "P1_baseline"
if not ckpt_done(phase):
    P("\n[Phase 1] No-attack baseline: LoRA on original WM data → detect")
    baseline_result = do_lora_and_detect("baseline_no_attack", wm_spectral)
    P(f"  Baseline: AUC={baseline_result['auc']:.4f} TPR@1%={baseline_result['tpr_at_fpr_001']:.2%} t={baseline_result['t_statistic']:.2f}")
    ckpt_save(phase, baseline_result)
else:
    P("\n[Phase 1] [SKIP] cached")
    baseline_result = ckpt_get(phase)


# ════════════════════════════════════════════════════════════════════
#  Phase 2: Attack sweep
# ════════════════════════════════════════════════════════════════════
P(f"\n{'='*72}")
P(f"  Phase 2: Attack Sweep ({len(SELECTED_ATTACKS)} families)")
P(f"{'='*72}")

all_results: Dict[str, Any] = {}

def run_one_attack(full_key: str, attack_fn: Callable, label: str,
                   strength_label: str, strength_val: float,
                   attack_name: str):
    """Execute one attack variant: distort → LoRA → detect."""
    phase_key = f"ATK_{full_key}"
    if ckpt_done(phase_key):
        P(f"    [{full_key}] [SKIP] cached")
        cached = ckpt_get(phase_key)
        if cached and "error" not in cached:
            all_results[full_key] = cached
        return

    P(f"\n    [{full_key}] Attacking {len(wm_spectral)} training images...")
    t0 = time.time()
    try:
        attacked_imgs = attack_fn(wm_spectral)
        atk_sec = time.time() - t0
        P(f"      Applied in {atk_sec:.1f}s")

        quality = compute_quality(wm_spectral, attacked_imgs)
        P(f"      Quality: PSNR={quality['psnr_mean']:.1f}dB LPIPS={quality.get('lpips_mean',-1):.4f}")

        detection = do_lora_and_detect(full_key, attacked_imgs)
        P(f"      Detection: AUC={detection['auc']:.4f} TPR@1%={detection['tpr_at_fpr_001']:.2%} t={detection['t_statistic']:.2f}")

        result = {
            "attack": attack_name, "variant": strength_label, "strength_val": strength_val,
            "quality": quality, "detection": detection, "attack_sec": atk_sec,
        }
        all_results[full_key] = result
        ckpt_save(phase_key, result)
        del attacked_imgs; safe_gc()
    except Exception as e:
        P(f"      [ERR] {full_key}: {e}")
        traceback.print_exc()
        ckpt_save(phase_key, {"error": str(e)})
        safe_gc()


# Distortion attacks
for atk_name, dist_type, levels in ATTACK_CONFIGS:
    if atk_name not in SELECTED_ATTACKS:
        continue
    P(f"\n  ══ {atk_name} ({len(levels)} levels) ══")
    for idx, (label, strength) in enumerate(levels):
        if idx > args.strength_limit:
            continue
        key = f"{atk_name}__{label}"
        fn = lambda imgs, _dt=dist_type, _s=strength: apply_distortion_batch(imgs, _dt, _s)
        run_one_attack(key, fn, label, label, strength, atk_name)

# Combination attacks
for atk_name, combo_fn, levels in COMBO_CONFIGS:
    if atk_name not in SELECTED_ATTACKS:
        continue
    P(f"\n  ══ {atk_name} ({len(levels)} levels) ══")
    for idx, (label, strength) in enumerate(levels):
        if idx > args.strength_limit:
            continue
        key = f"{atk_name}__{label}"
        fn = lambda imgs, _cfn=combo_fn, _s=strength: _cfn(imgs, _s)
        run_one_attack(key, fn, label, label, strength, atk_name)

# Regeneration + Adversarial attacks
for atk_name in ["Regen-VAE", "Regen-Diff", "Rinse-2xVAE", "Rinse-4xVAE"] + list(ADV_CONFIGS.keys()):
    if atk_name not in SELECTED_ATTACKS:
        continue
    if atk_name not in REGEN_REGISTRY:
        P(f"\n  [WARN] {atk_name} not registered, skipping")
        continue
    entries = REGEN_REGISTRY[atk_name]
    P(f"\n  ══ {atk_name} ({len(entries)} variants) ══")
    for idx, (label, fn) in enumerate(entries):
        if idx > args.strength_limit:
            continue
        key = f"{atk_name}__{label}"
        run_one_attack(key, fn, label, label, float(idx), atk_name)


# ════════════════════════════════════════════════════════════════════
#  Phase 3: Summary
# ════════════════════════════════════════════════════════════════════
P(f"\n\n{'='*90}")
P(f"  WAVES Robustness Leaderboard — Training Data Provenance (LSR)")
P(f"{'='*90}")

P(f"\n  {'Attack':<24} | {'Var':<8} | {'AUC':>6} | {'TPR@1%':>7} | {'t-stat':>7} | {'PSNR':>6} | {'LPIPS':>6}")
P(f"  {'-'*24}-+-{'-'*8}-+-{'-'*6}-+-{'-'*7}-+-{'-'*7}-+-{'-'*6}-+-{'-'*6}")

if baseline_result:
    P(f"  {'No_attack (baseline)':<24} | {'—':<8} | {baseline_result.get('auc',0):>6.4f} | "
      f"{baseline_result.get('tpr_at_fpr_001',0):>6.2%} | {baseline_result.get('t_statistic',0):>7.2f} | {'∞':>6} | {'0':>6}")

for key in sorted(all_results.keys(),
                   key=lambda k: all_results[k].get("detection",{}).get("auc",0),
                   reverse=True):
    r = all_results[key]
    if "error" in r: continue
    d, q = r.get("detection", {}), r.get("quality", {})
    lp = f"{q.get('lpips_mean',0):.4f}" if q.get('lpips_mean', -1) >= 0 else "n/a"
    P(f"  {r.get('attack',''):<24} | {r.get('variant',''):<8} | {d.get('auc',0):>6.4f} | "
      f"{d.get('tpr_at_fpr_001',0):>6.2%} | {d.get('t_statistic',0):>7.2f} | "
      f"{q.get('psnr_mean',0):>6.1f} | {lp:>6}")

summary_path = os.path.join(RUN, "waves_results.json")
with open(summary_path, "w") as f:
    json.dump({"baseline": baseline_result, "attacks": all_results,
               "params": _ckpt["params"]}, f, indent=2, default=str)
P(f"\n  Results → {summary_path}")
P(f"\n[DONE] WAVES robustness evaluation complete")
