"""
Tree-Ring Radioactive Comparison (vs LSR fair-comparison protocol)
==================================================================

Threat-model alignment with LSR: data-level provenance via fine-tune.
  1. Tree-Ring author uses the OFFICIAL injection (Fourier ring in initial latent)
     to generate N watermarked images.
  2. Adversary fine-tunes a pre-trained SD via LoRA on these N images
     (no watermarking-aware loss; same LoRA hyperparams as LSR P3).
  3. Detector runs Tree-Ring's OFFICIAL detection (DDIM-invert + Fourier ring
     check) on adversary-generated images vs vanilla generations.

Why this matters: Tree-Ring's published threat model is single-image inference,
NOT model-level provenance. Reporting AUC under our shared "fine-tune attack"
protocol shows that radioactive provenance methods (LSR) survive where
inference-time methods (Tree-Ring) do not.

Outputs:
  results/baseline_radioactive/tree_ring/<ts>/
    ├── checkpoint.json       per-phase metrics
    ├── manifest.json         frozen config
    ├── wm_train/             N=200 Tree-Ring-watermarked training images
    ├── attacker_gen/         N_GEN=100 attacker model generations
    ├── clean_gen/            N_CLEAN=100 vanilla generations
    └── lora_weights/         attacker's LoRA weights
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from PIL import Image
from sklearn import metrics as sk_metrics

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "baselines", "tree-ring-watermark-main"))
os.chdir(os.environ.get("RADIO_WORK_DIR", PROJECT_ROOT))
os.environ.update({"TRANSFORMERS_VERBOSITY": "error", "PYTHONUNBUFFERED": "1", "WANDB_DISABLED": "true"})

# Compatibility shim: Tree-Ring's official code imports `CLIPFeatureExtractor`
# from transformers, but newer transformers renamed it to CLIPImageProcessor.
import transformers
if not hasattr(transformers, "CLIPFeatureExtractor"):
    transformers.CLIPFeatureExtractor = transformers.CLIPImageProcessor


def P(msg: str) -> None:
    print(msg, flush=True)


# ──────────────────────────────────────────────────────────
#  Args
# ──────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Tree-Ring radioactive comparison")
parser.add_argument("--caption-file", default=os.environ.get("ALIGN_CAPTION_FILE"))
parser.add_argument("--seed", type=int, default=int(os.environ.get("ALIGN_SEED", "2025")))
parser.add_argument("--n-train", type=int, default=200)
parser.add_argument("--n-gen", type=int, default=100)
parser.add_argument("--n-clean", type=int, default=100)
parser.add_argument("--lora-rank", type=int, default=16)
parser.add_argument("--lora-epochs", type=int, default=200)
parser.add_argument("--lora-lr", type=float, default=5e-5)
parser.add_argument("--lora-batch", type=int, default=8)
parser.add_argument("--w-channel", type=int, default=3)
parser.add_argument("--w-radius", type=int, default=10)
parser.add_argument("--w-pattern", default="ring")
parser.add_argument("--w-seed", type=int, default=999999)
parser.add_argument("--num-inference-steps", type=int, default=50)
parser.add_argument("--guidance-scale", type=float, default=7.5)
parser.add_argument("--resume-run", default=None)
cmd = parser.parse_args()


# ──────────────────────────────────────────────────────────
#  Output dir
# ──────────────────────────────────────────────────────────
WORK = Path(os.environ.get("RADIO_WORK_DIR", PROJECT_ROOT))
results_root = WORK / "results" / "baseline_radioactive" / "tree_ring"
results_root.mkdir(parents=True, exist_ok=True)
RUN = Path(cmd.resume_run) if cmd.resume_run else results_root / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
RUN.mkdir(parents=True, exist_ok=True)
ckpt_path = RUN / "checkpoint.json"
ckpt: Dict[str, Any] = {"phases": {}, "results": {}}
if ckpt_path.exists():
    try:
        ckpt = json.loads(ckpt_path.read_text())
    except Exception:
        pass


def ckpt_save(phase: str, payload: Dict[str, Any]) -> None:
    ckpt["phases"][phase] = datetime.now().isoformat()
    ckpt["results"][phase] = payload
    ckpt_path.write_text(json.dumps(ckpt, indent=2, default=str))


def ckpt_done(phase: str) -> bool:
    return phase in ckpt["phases"]


# ──────────────────────────────────────────────────────────
#  Resolve model
# ──────────────────────────────────────────────────────────
def find_model() -> str:
    env_val = os.environ.get("RADIO_MODEL_DIR")
    if env_val and Path(env_val).is_dir() and (Path(env_val) / "vae").is_dir():
        return str(Path(env_val).resolve())
    for n in ["stable-diffusion-v1-5-main", "stable-diffusion-v1-4", "stable-diffusion-2-1-base"]:
        p = Path(PROJECT_ROOT) / "model" / n
        if (p / "vae").is_dir():
            return str(p)
    return "runwayml/stable-diffusion-v1-5"


MODEL = find_model()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

P(f"\n{'='*72}")
P(f"  Tree-Ring radioactive comparison")
P(f"  model    : {MODEL}")
P(f"  output   : {RUN}")
P(f"  N_train  : {cmd.n_train}    N_gen: {cmd.n_gen}    N_clean: {cmd.n_clean}")
P(f"  LoRA     : rank={cmd.lora_rank} lr={cmd.lora_lr} ep={cmd.lora_epochs} batch={cmd.lora_batch}")
P(f"  Tree-Ring: w_channel={cmd.w_channel} w_radius={cmd.w_radius} pattern={cmd.w_pattern}")
P(f"{'='*72}\n")


# ──────────────────────────────────────────────────────────
#  Prompt splits
# ──────────────────────────────────────────────────────────
from protocol_alignment import default_caption_file, sample_prompt_splits
caption_file = cmd.caption_file or str(default_caption_file(PROJECT_ROOT))
splits = sample_prompt_splits(
    caption_file,
    seed=cmd.seed,
    train_count=cmd.n_train,
    eval_count=cmd.n_gen,
    clean_count=cmd.n_clean,
    carrier_count=128,
)


# ──────────────────────────────────────────────────────────
#  Load Tree-Ring inversable pipeline
# ──────────────────────────────────────────────────────────
from diffusers import DDIMScheduler, DPMSolverMultistepScheduler
from inverse_stable_diffusion import InversableStableDiffusionPipeline
from optim_utils import (
    set_random_seed,
    get_watermarking_pattern,
    get_watermarking_mask,
    inject_watermark,
    transform_img,
)


def load_pipe():
    """Load a stock StableDiffusionPipeline, then wrap into Tree-Ring's
    InversableStableDiffusionPipeline by re-using its components.
    Avoids the new-diffusers / Tree-Ring positional-arg mismatch in
    ModifiedStableDiffusionPipeline.__init__."""
    from diffusers import StableDiffusionPipeline as _SDP
    scheduler = DPMSolverMultistepScheduler.from_pretrained(MODEL, subfolder="scheduler")
    base = _SDP.from_pretrained(
        MODEL, scheduler=scheduler, torch_dtype=torch.float16, safety_checker=None
    )
    pipe = InversableStableDiffusionPipeline(
        vae=base.vae,
        text_encoder=base.text_encoder,
        tokenizer=base.tokenizer,
        unet=base.unet,
        scheduler=base.scheduler,
        safety_checker=None,
        feature_extractor=getattr(base, "feature_extractor", None),
        image_encoder=getattr(base, "image_encoder", None),
        requires_safety_checker=False,
    )
    pipe = pipe.to(DEVICE)
    pipe.set_progress_bar_config(disable=True)
    try:
        pipe.vae.enable_tiling()
    except Exception:
        pass
    return pipe


t0 = time.time()
pipe = load_pipe()
P(f"[load] pipe in {time.time()-t0:.1f}s")


# Build args namespace expected by Tree-Ring helpers
class _A:
    pass


tr_args = _A()
tr_args.w_seed = cmd.w_seed
tr_args.w_channel = cmd.w_channel
tr_args.w_pattern = cmd.w_pattern
tr_args.w_mask_shape = "circle"
tr_args.w_radius = cmd.w_radius
tr_args.w_measurement = "l1_complex"
tr_args.w_injection = "complex"
tr_args.w_pattern_const = 0


# Pre-compute fixed gt_patch and mask
gt_patch = get_watermarking_pattern(pipe, tr_args, DEVICE)
# Mask shape uses init_latents shape; we use a dummy latent to construct it
dummy_latents = pipe.get_random_latents()
WM_MASK = get_watermarking_mask(dummy_latents, tr_args, DEVICE)
del dummy_latents
P(f"[setup] gt_patch shape={tuple(gt_patch.shape)}  mask sum={int(WM_MASK.sum().item())}")


# ──────────────────────────────────────────────────────────
#  Phase 1: Generate Tree-Ring watermarked training images
# ──────────────────────────────────────────────────────────
def gen_tree_ring_image(prompt: str, seed: int) -> Image.Image:
    set_random_seed(seed)
    init_lat = pipe.get_random_latents()
    init_lat_w = inject_watermark(init_lat, WM_MASK, gt_patch, tr_args)
    out = pipe(
        prompt,
        num_images_per_prompt=1,
        guidance_scale=cmd.guidance_scale,
        num_inference_steps=cmd.num_inference_steps,
        latents=init_lat_w,
        height=512,
        width=512,
    )
    return out.images[0]


def gen_clean_image(prompt: str, seed: int) -> Image.Image:
    set_random_seed(seed)
    init_lat = pipe.get_random_latents()
    out = pipe(
        prompt,
        num_images_per_prompt=1,
        guidance_scale=cmd.guidance_scale,
        num_inference_steps=cmd.num_inference_steps,
        latents=init_lat,
        height=512,
        width=512,
    )
    return out.images[0]


wm_train_dir = RUN / "wm_train"
wm_train_dir.mkdir(exist_ok=True)
phase = "P1_inject_wm_train"
if not ckpt_done(phase):
    P(f"\n[Phase 1] Generate {cmd.n_train} Tree-Ring-watermarked training images...")
    t = time.time()
    for i, prompt in enumerate(splits.train):
        out_path = wm_train_dir / f"{i:04d}.png"
        if out_path.exists():
            continue
        img = gen_tree_ring_image(prompt, cmd.seed + i)
        img.save(out_path)
        if (i + 1) % 25 == 0 or (i + 1) == len(splits.train):
            P(f"  [wm_train] {i+1}/{cmd.n_train}  ({time.time()-t:.0f}s)")
    ckpt_save(phase, {"n": cmd.n_train, "duration_sec": time.time() - t})
else:
    P(f"\n[Phase 1] [SKIP] cached ({ckpt['results'][phase].get('n')} images)")


# ──────────────────────────────────────────────────────────
#  Phase 2: Self-detection sanity check (Tree-Ring on its own wm images)
# ──────────────────────────────────────────────────────────
@torch.inference_mode()
def detect_tree_ring(images: List[Image.Image]) -> List[float]:
    """Return per-image L1 distance to gt_patch (lower = more wm-like)."""
    text_embeddings = pipe.get_text_embedding("")
    distances: List[float] = []
    for img in images:
        img_t = transform_img(img).unsqueeze(0).to(text_embeddings.dtype).to(DEVICE)
        lat = pipe.get_image_latents(img_t, sample=False)
        rev = pipe.forward_diffusion(
            latents=lat,
            text_embeddings=text_embeddings,
            guidance_scale=1,
            num_inference_steps=cmd.num_inference_steps,
        )
        rev_fft = torch.fft.fftshift(torch.fft.fft2(rev), dim=(-1, -2))
        d = torch.abs(rev_fft[WM_MASK] - gt_patch[WM_MASK]).mean().item()
        distances.append(float(d))
    return distances


def auc_tpr(no_w: List[float], w: List[float]) -> Dict[str, float]:
    # Tree-Ring uses NEGATIVE distance as the "watermarked" score
    preds = [-x for x in no_w] + [-x for x in w]
    labels = [0] * len(no_w) + [1] * len(w)
    fpr, tpr, _ = sk_metrics.roc_curve(labels, preds, pos_label=1)
    auc = sk_metrics.auc(fpr, tpr)
    tpr_at_1 = float(tpr[np.where(fpr < 0.01)[0][-1]]) if any(fpr < 0.01) else 0.0
    tpr_at_5 = float(tpr[np.where(fpr < 0.05)[0][-1]]) if any(fpr < 0.05) else 0.0
    return {
        "auc": float(auc),
        "tpr_at_fpr_001": tpr_at_1,
        "tpr_at_fpr_005": tpr_at_5,
        "no_w_mean": float(np.mean(no_w)),
        "no_w_std": float(np.std(no_w)),
        "w_mean": float(np.mean(w)),
        "w_std": float(np.std(w)),
    }


phase = "P2_sanity_check"
clean_train_dir = RUN / "clean_train"
clean_train_dir.mkdir(exist_ok=True)
if not ckpt_done(phase):
    P(f"\n[Phase 2] Sanity check: detect Tree-Ring on its own wm images")
    n_sanity = min(50, cmd.n_train)
    P(f"  generating {n_sanity} matched no-w images for AUC pair...")
    t = time.time()
    for i in range(n_sanity):
        out_path = clean_train_dir / f"{i:04d}.png"
        if out_path.exists():
            continue
        img = gen_clean_image(splits.train[i], cmd.seed + i)
        img.save(out_path)
    no_w_imgs = [Image.open(clean_train_dir / f"{i:04d}.png").convert("RGB") for i in range(n_sanity)]
    w_imgs = [Image.open(wm_train_dir / f"{i:04d}.png").convert("RGB") for i in range(n_sanity)]
    P(f"  [detect] inverting {n_sanity} no-w + {n_sanity} w images...")
    no_w_d = detect_tree_ring(no_w_imgs)
    w_d = detect_tree_ring(w_imgs)
    sanity = auc_tpr(no_w_d, w_d)
    P(f"  Sanity AUC={sanity['auc']:.4f} TPR@1%={sanity['tpr_at_fpr_001']:.2%}")
    P(f"  duration {time.time()-t:.0f}s")
    ckpt_save(phase, sanity)
else:
    P(f"\n[Phase 2] [SKIP] cached AUC={ckpt['results'][phase]['auc']:.4f}")


# ──────────────────────────────────────────────────────────
#  Phase 3: LoRA fine-tune attacker on wm_train images
# ──────────────────────────────────────────────────────────
phase = "P3_attacker_finetune"
attacker_lora_dir = RUN / "attacker_lora"
attacker_lora_dir.mkdir(exist_ok=True)
if not ckpt_done(phase):
    P(f"\n[Phase 3] LoRA fine-tune attacker on {cmd.n_train} wm images")
    P(f"  rank={cmd.lora_rank} lr={cmd.lora_lr} epochs={cmd.lora_epochs} batch={cmd.lora_batch}")
    from radioactive.config import RadioactiveConfig
    from radioactive.train.finetune import LoRAFineTuner
    from experiments.sota_common import clone_pipe

    ft_cfg = RadioactiveConfig(
        model_id=MODEL,
        num_inference_steps=cmd.num_inference_steps,
        guidance_scale=cmd.guidance_scale,
        image_size=512,
        lora_rank=cmd.lora_rank,
        lora_alpha=cmd.lora_rank,
        lora_lr=cmd.lora_lr,
        lora_epochs=cmd.lora_epochs,
        lora_batch_size=cmd.lora_batch,
        radio_delta=0.0,           # attacker is unaware of carrier
        prompts=splits.train,
        device=DEVICE,
        output_dir=str(attacker_lora_dir),
    )
    ft = LoRAFineTuner(ft_cfg)
    ft_pipe = clone_pipe(pipe)
    t = time.time()
    attacker_pipe = ft.finetune(
        pipe=ft_pipe,
        image_dir=str(wm_train_dir),
        prompts=splits.train,
        carrier_flat=None,
    )
    train_sec = time.time() - t
    # Save LoRA weights
    try:
        attacker_pipe.unet.save_pretrained(str(attacker_lora_dir / "lora"))
    except Exception as ex:
        P(f"  [warn] save unet: {ex}")
    ckpt_save(phase, {"train_sec": train_sec, "n_train": cmd.n_train})
else:
    P(f"\n[Phase 3] [SKIP] cached")
    # Need to reload attacker pipe
    from radioactive.config import RadioactiveConfig
    from radioactive.train.finetune import LoRAFineTuner
    from experiments.sota_common import clone_pipe

    ft_cfg = RadioactiveConfig(
        model_id=MODEL,
        lora_rank=cmd.lora_rank,
        lora_alpha=cmd.lora_rank,
        lora_lr=cmd.lora_lr,
        lora_epochs=cmd.lora_epochs,
        lora_batch_size=cmd.lora_batch,
        radio_delta=0.0,
        prompts=splits.train,
        device=DEVICE,
    )
    ft = LoRAFineTuner(ft_cfg)
    ft_pipe = clone_pipe(pipe)
    attacker_pipe = ft.finetune(
        pipe=ft_pipe,
        image_dir=str(wm_train_dir),
        prompts=splits.train,
        carrier_flat=None,
    )


# ──────────────────────────────────────────────────────────
#  Phase 4: Generate attacker images and clean images
# ──────────────────────────────────────────────────────────
from experiments.safe_pipe import harden_for_inference
harden_for_inference(attacker_pipe)
harden_for_inference(pipe)
P("  [dtype] attacker_pipe and pipe hardened (fp16 + safe VAE decode)")

phase = "P4_attacker_generate"
attacker_gen_dir = RUN / "attacker_gen"
clean_gen_dir = RUN / "clean_gen"
attacker_gen_dir.mkdir(exist_ok=True)
clean_gen_dir.mkdir(exist_ok=True)


def gen_with_random_latents(_pipe, prompts, n, seed_off, out_dir: Path):
    target_dtype = getattr(_pipe, 'dtype', torch.float16)
    if hasattr(_pipe, 'unet'):
        target_dtype = _pipe.unet.dtype
    for i, prompt in enumerate(prompts[:n]):
        out_path = out_dir / f"{i:04d}.png"
        if out_path.exists():
            continue
        set_random_seed(seed_off + i)
        try:
            init_lat = _pipe.get_random_latents()
        except Exception:
            init_lat = torch.randn(1, 4, 64, 64, dtype=target_dtype, device=DEVICE)
        init_lat = init_lat.to(dtype=target_dtype, device=DEVICE)
        out = _pipe(
            prompt,
            num_images_per_prompt=1,
            guidance_scale=cmd.guidance_scale,
            num_inference_steps=cmd.num_inference_steps,
            latents=init_lat,
            height=512,
            width=512,
        )
        out.images[0].save(out_path)
        if (i + 1) % 25 == 0 or (i + 1) == n:
            P(f"  [{out_dir.name}] {i+1}/{n}")


if not ckpt_done(phase):
    P(f"\n[Phase 4] Generate {cmd.n_gen} attacker images + {cmd.n_clean} clean (vanilla) images")
    t = time.time()
    P("  generating attacker images...")
    gen_with_random_latents(attacker_pipe, splits.eval, cmd.n_gen, seed_off=cmd.seed + 50000, out_dir=attacker_gen_dir)
    P("  generating clean images (from vanilla pipe)...")
    gen_with_random_latents(pipe, splits.clean, cmd.n_clean, seed_off=cmd.seed + 60000, out_dir=clean_gen_dir)
    ckpt_save(phase, {"duration_sec": time.time() - t, "n_gen": cmd.n_gen, "n_clean": cmd.n_clean})
else:
    P(f"\n[Phase 4] [SKIP] cached")


# Free attacker pipe to save VRAM during inversion
del attacker_pipe
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()


# ──────────────────────────────────────────────────────────
#  Phase 5: Detect on attacker images (KEY EXPERIMENT)
# ──────────────────────────────────────────────────────────
phase = "P5_radioactive_detect"
if not ckpt_done(phase):
    P(f"\n[Phase 5] DDIM-invert + Fourier-ring check on attacker vs clean images")
    t = time.time()
    attacker_imgs = [Image.open(attacker_gen_dir / f"{i:04d}.png").convert("RGB") for i in range(cmd.n_gen)]
    clean_imgs = [Image.open(clean_gen_dir / f"{i:04d}.png").convert("RGB") for i in range(cmd.n_clean)]
    P(f"  inverting {len(clean_imgs)} clean + {len(attacker_imgs)} attacker images...")
    no_w_d = detect_tree_ring(clean_imgs)
    w_d = detect_tree_ring(attacker_imgs)
    res = auc_tpr(no_w_d, w_d)
    res["duration_sec"] = time.time() - t
    P(f"  Radioactive AUC={res['auc']:.4f}  TPR@1%FPR={res['tpr_at_fpr_001']:.2%}  TPR@5%FPR={res['tpr_at_fpr_005']:.2%}")
    P(f"  no_w_mean={res['no_w_mean']:.4f} w_mean={res['w_mean']:.4f}")
    ckpt_save(phase, res)
else:
    P(f"\n[Phase 5] [SKIP] cached AUC={ckpt['results'][phase]['auc']:.4f}")


# ──────────────────────────────────────────────────────────
#  Manifest and final summary
# ──────────────────────────────────────────────────────────
manifest = {
    "experiment": "tree_ring_radioactive",
    "model_id": MODEL,
    "config": vars(cmd),
    "caption_file": str(Path(caption_file).resolve()),
    "caption_sha256": hashlib.sha256(Path(caption_file).read_bytes()).hexdigest() if Path(caption_file).is_file() else "",
    "started_at": datetime.now().isoformat(),
}
(RUN / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str))


P(f"\n{'='*72}")
P(f"  FINAL SUMMARY — Tree-Ring Radioactive Comparison")
P(f"{'='*72}")
sanity = ckpt["results"].get("P2_sanity_check", {})
radio = ckpt["results"].get("P5_radioactive_detect", {})
P(f"  Sanity   (Tree-Ring on Tree-Ring outputs): AUC={sanity.get('auc', 0):.4f}  TPR@1%={sanity.get('tpr_at_fpr_001', 0):.2%}")
P(f"  Radioactive (Tree-Ring on adversary gen): AUC={radio.get('auc', 0):.4f}  TPR@1%={radio.get('tpr_at_fpr_001', 0):.2%}  TPR@5%={radio.get('tpr_at_fpr_005', 0):.2%}")
P(f"{'='*72}\n")
