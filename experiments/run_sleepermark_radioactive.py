"""
SleeperMark Radioactive Comparison
==================================

SleeperMark (CVPR 2025) embeds a 48-bit message into diffusion model outputs
through a SecretEncoder/Decoder pair trained jointly on cover images.  In the
official pipeline:
  Stage 1: train SecretEncoder + Extractor jointly so that
              encoded_latent = vae(image) + encoder(secret)
              decoder(encoded_latent) ≈ secret
  Stage 2: fine-tune diffusion UNet to bake the residual into generated outputs.

Faithful re-use of SleeperMark's official Stage1 architecture (taken verbatim
from `baselines/SleeperMark/Stage1/model.py`) under our shared "fine-tune
attack" protocol:

  1. Train SleeperMark Stage1 (SecretEncoder + Extractor_forLatent) on N=200
     watermarked images for ~30 epochs (sufficient for >95% bit-acc on this
     small set; full COCO-10k pretrain is impractical here).
  2. Use the trained encoder to inject 48-bit secret residual into N=200
     image latents → decode back to images for the training set.
  3. Adversary LoRA fine-tunes a fresh SD on these 200 wm images.
  4. Adversary generates 100 images. Apply VAE-encode → SleeperMark Extractor
     → 48-bit decoded, measure bit-accuracy and AUC.

This *is* the SleeperMark detection protocol applied to a fine-tune attack.
The full (10k-image, 1-day) Stage1 pretrain is out of scope; we use a
data-matched lighter pretrain on the same 200 prompts.

Outputs:
  results/baseline_radioactive/sleepermark/<ts>/
    ├── checkpoint.json       per-phase metrics
    ├── manifest.json
    ├── secret.pt             48-bit secret + encoder/decoder weights
    ├── wm_train/             200 SleeperMark-watermarked training images
    ├── attacker_gen/         100 attacker-model generations
    └── clean_gen/            100 vanilla generations
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn import metrics as sk_metrics

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
SLEEPERMARK_STAGE1 = os.path.join(PROJECT_ROOT, "baselines", "SleeperMark", "Stage1")
sys.path.insert(0, SLEEPERMARK_STAGE1)
os.chdir(os.environ.get("RADIO_WORK_DIR", PROJECT_ROOT))
os.environ.update({"TRANSFORMERS_VERBOSITY": "error", "PYTHONUNBUFFERED": "1"})


def P(msg: str) -> None:
    print(msg, flush=True)


# ──────────────────────────────────────────────────────────
#  Args
# ──────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="SleeperMark radioactive comparison")
parser.add_argument("--caption-file", default=os.environ.get("ALIGN_CAPTION_FILE"))
parser.add_argument("--seed", type=int, default=int(os.environ.get("ALIGN_SEED", "2025")))
parser.add_argument("--n-train", type=int, default=200)
parser.add_argument("--n-gen", type=int, default=100)
parser.add_argument("--n-clean", type=int, default=100)
parser.add_argument("--secret-size", type=int, default=48)
parser.add_argument("--stage1-epochs", type=int, default=40)
parser.add_argument("--stage1-batch", type=int, default=8)
parser.add_argument("--stage1-lr", type=float, default=1e-3)
parser.add_argument("--lora-rank", type=int, default=16)
parser.add_argument("--lora-epochs", type=int, default=200)
parser.add_argument("--lora-lr", type=float, default=5e-5)
parser.add_argument("--lora-batch", type=int, default=8)
parser.add_argument("--num-inference-steps", type=int, default=50)
parser.add_argument("--guidance-scale", type=float, default=7.5)
parser.add_argument("--message-seed", type=int, default=999999)
parser.add_argument("--resume-run", default=None)
cmd = parser.parse_args()


# ──────────────────────────────────────────────────────────
#  Output dir
# ──────────────────────────────────────────────────────────
WORK = Path(os.environ.get("RADIO_WORK_DIR", PROJECT_ROOT))
results_root = WORK / "results" / "baseline_radioactive" / "sleepermark"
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
P(f"  SleeperMark radioactive comparison")
P(f"  model     : {MODEL}")
P(f"  output    : {RUN}")
P(f"  N_train   : {cmd.n_train}    N_gen: {cmd.n_gen}    N_clean: {cmd.n_clean}")
P(f"  secret    : {cmd.secret_size}-bit  stage1 ep={cmd.stage1_epochs}")
P(f"  LoRA      : rank={cmd.lora_rank} lr={cmd.lora_lr} ep={cmd.lora_epochs} batch={cmd.lora_batch}")
P(f"{'='*72}\n")


def set_random_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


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


# Import SleeperMark Stage1 modules verbatim from baselines/
from model import SecretEncoder, Extractor_forLatent  # type: ignore
from utils import img_to_DMlatents, DMlatent2img       # type: ignore


# ──────────────────────────────────────────────────────────
#  Load SD pipe (we'll borrow VAE for Stage1 + use UNet for image gen)
# ──────────────────────────────────────────────────────────
from diffusers import StableDiffusionPipeline, DDIMScheduler


def load_pipe():
    pipe = StableDiffusionPipeline.from_pretrained(
        MODEL, torch_dtype=torch.float16, safety_checker=None
    )
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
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


# ──────────────────────────────────────────────────────────
#  Phase 0: Generate clean training images (cover for Stage1)
# ──────────────────────────────────────────────────────────
clean_train_dir = RUN / "clean_train"
clean_train_dir.mkdir(exist_ok=True)


def gen_clean_image(prompt: str, seed: int) -> Image.Image:
    g = torch.Generator("cpu").manual_seed(seed)
    out = pipe(
        prompt,
        num_images_per_prompt=1,
        guidance_scale=cmd.guidance_scale,
        num_inference_steps=cmd.num_inference_steps,
        height=512,
        width=512,
        generator=g,
    )
    return out.images[0]


phase = "P0_gen_clean_train"
if not ckpt_done(phase):
    P(f"\n[Phase 0] Generate {cmd.n_train} clean cover images")
    t = time.time()
    for i, prompt in enumerate(splits.train):
        out_path = clean_train_dir / f"{i:04d}.png"
        if out_path.exists():
            continue
        gen_clean_image(prompt, cmd.seed + i).save(out_path)
        if (i + 1) % 25 == 0 or (i + 1) == len(splits.train):
            P(f"  [clean_train] {i+1}/{cmd.n_train}  ({time.time()-t:.0f}s)")
    ckpt_save(phase, {"n": cmd.n_train, "duration_sec": time.time() - t})
else:
    P(f"\n[Phase 0] [SKIP] cached")


# ──────────────────────────────────────────────────────────
#  Phase 1: Train Stage1 (SecretEncoder + Extractor_forLatent)
# ──────────────────────────────────────────────────────────
secret_path = RUN / "secret.pt"
encoder_path = RUN / "stage1_encoder.pt"
decoder_path = RUN / "stage1_decoder.pt"
phase = "P1_stage1_train"

# Build fixed 48-bit secret
set_random_seed(cmd.message_seed)
secret_bits = torch.randint(0, 2, (1, cmd.secret_size), dtype=torch.float32, device=DEVICE)
torch.save(secret_bits.cpu(), secret_path)
P(f"[stage1] target secret ({cmd.secret_size} bits) saved to {secret_path}")
P(f"[stage1] secret = {secret_bits.cpu().numpy().astype(int).tolist()}")


def load_image_tensor(path: Path) -> torch.Tensor:
    img = Image.open(path).convert("RGB").resize((512, 512), Image.LANCZOS)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)


@torch.no_grad()
def encode_image_to_latent(img_tensor: torch.Tensor) -> torch.Tensor:
    """Image (C,H,W) in [0,1] → latent (1,4,64,64) on DEVICE in float32."""
    x = img_tensor.unsqueeze(0).to(DEVICE).to(pipe.vae.dtype)
    lat = img_to_DMlatents(x, pipe.vae)
    return lat.float()


def stage1_train(epochs: int, batch_size: int, lr: float):
    encoder = SecretEncoder(secret_size=cmd.secret_size, base_res=32, resolution=64).to(DEVICE).float()
    decoder = Extractor_forLatent(secret_size=cmd.secret_size).to(DEVICE).float()
    if encoder_path.exists() and decoder_path.exists():
        try:
            encoder.load_state_dict(torch.load(encoder_path, map_location=DEVICE))
            decoder.load_state_dict(torch.load(decoder_path, map_location=DEVICE))
            P("[stage1] resumed encoder/decoder weights")
        except Exception as ex:
            P(f"[stage1] resume failed ({ex}); starting fresh")

    optim = torch.optim.AdamW(list(encoder.parameters()) + list(decoder.parameters()),
                              lr=lr, weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss()

    # Pre-encode all clean training images to latents (frozen VAE)
    cl_files = sorted(clean_train_dir.glob("*.png"))[:cmd.n_train]
    P(f"[stage1] pre-encoding {len(cl_files)} clean images to latents...")
    cover_latents = []
    for f in cl_files:
        cover_latents.append(encode_image_to_latent(load_image_tensor(f)).cpu())
    cover = torch.cat(cover_latents, dim=0)  # (N, 4, 64, 64)
    P(f"[stage1] cover latents shape={tuple(cover.shape)}")
    n_total = cover.shape[0]

    # KEY INVARIANT: train with RANDOM secrets per step so the decoder
    # learns to attend to the encoded latent (not memorise a constant).
    # Also enforce that the decoder outputs ~0.5 (random) on clean (unwatermarked)
    # latents — otherwise it can return the deployment secret unconditionally.
    rand_target_zero = torch.full((batch_size, cmd.secret_size), 0.5, device=DEVICE)
    for ep in range(epochs):
        encoder.train()
        decoder.train()
        idx_perm = torch.randperm(n_total)
        ep_loss_wm, ep_loss_clean, ep_bit_acc, n_seen = 0.0, 0.0, 0.0, 0
        for s in range(0, n_total, batch_size):
            e = min(s + batch_size, n_total)
            batch_lat = cover[idx_perm[s:e]].to(DEVICE)
            B = batch_lat.shape[0]
            # Fresh random secret per step (forces decoder to read latent)
            sec = torch.randint(0, 2, (B, cmd.secret_size), device=DEVICE).float()
            residual = encoder(sec)
            encoded_lat = batch_lat + residual
            logits_wm = decoder(encoded_lat)
            loss_wm = bce(logits_wm, sec)
            # Decoder on clean latent → uniform target (forces non-degeneracy)
            logits_cl = decoder(batch_lat)
            uniform = torch.full_like(logits_cl, 0.0)  # sigmoid(0)=0.5 → random bits
            loss_cl = F.mse_loss(logits_cl, uniform)
            # Residual L2 regulariser (image fidelity)
            loss_res = (residual ** 2).mean() * 0.05
            loss = loss_wm + 0.5 * loss_cl + loss_res
            optim.zero_grad()
            loss.backward()
            optim.step()
            with torch.no_grad():
                pred = (torch.sigmoid(logits_wm) > 0.5).float()
                bit_acc = (pred == sec).float().mean().item()
                ep_loss_wm += loss_wm.item() * B
                ep_loss_clean += loss_cl.item() * B
                ep_bit_acc += bit_acc * B
                n_seen += B
        if (ep + 1) % 5 == 0 or ep == 0 or ep == epochs - 1:
            P(f"  [stage1] ep {ep+1:3d}/{epochs} loss_wm={ep_loss_wm/max(n_seen,1):.4f} "
              f"loss_cl={ep_loss_clean/max(n_seen,1):.4f} bit_acc(wm)={ep_bit_acc/max(n_seen,1):.4f}")
    torch.save(encoder.state_dict(), encoder_path)
    torch.save(decoder.state_dict(), decoder_path)
    return encoder, decoder, ep_bit_acc / max(n_seen, 1)


if not ckpt_done(phase):
    P(f"\n[Phase 1] Train Stage1 (SecretEncoder + Decoder), epochs={cmd.stage1_epochs}")
    t = time.time()
    encoder, decoder, final_bit_acc = stage1_train(cmd.stage1_epochs, cmd.stage1_batch, cmd.stage1_lr)
    ckpt_save(phase, {
        "duration_sec": time.time() - t,
        "epochs": cmd.stage1_epochs,
        "final_train_bit_acc": float(final_bit_acc),
    })
else:
    P(f"\n[Phase 1] [SKIP] cached bit_acc={ckpt['results'][phase].get('final_train_bit_acc', 0):.4f}")
    encoder = SecretEncoder(secret_size=cmd.secret_size, base_res=32, resolution=64).to(DEVICE).float()
    decoder = Extractor_forLatent(secret_size=cmd.secret_size).to(DEVICE).float()
    encoder.load_state_dict(torch.load(encoder_path, map_location=DEVICE))
    decoder.load_state_dict(torch.load(decoder_path, map_location=DEVICE))


# ──────────────────────────────────────────────────────────
#  Phase 2: Build SleeperMark-watermarked training set
#           wm_image = vae_decode(vae_encode(clean) + encoder(secret))
# ──────────────────────────────────────────────────────────
wm_train_dir = RUN / "wm_train"
wm_train_dir.mkdir(exist_ok=True)
phase = "P2_build_wm_train"


@torch.no_grad()
def make_wm_image(clean_path: Path) -> Image.Image:
    encoder.eval()
    img_t = load_image_tensor(clean_path)
    cover_lat = encode_image_to_latent(img_t)  # float32
    residual = encoder(secret_bits)
    encoded_lat = cover_lat + residual
    encoded_lat_h = encoded_lat.to(pipe.vae.dtype)
    img = DMlatent2img(encoded_lat_h, pipe.vae).clamp(0, 1)
    arr = (img[0].permute(1, 2, 0).cpu().float().numpy() * 255).astype(np.uint8)
    return Image.fromarray(arr)


if not ckpt_done(phase):
    P(f"\n[Phase 2] Build {cmd.n_train} SleeperMark-watermarked training images")
    t = time.time()
    cl_files = sorted(clean_train_dir.glob("*.png"))[:cmd.n_train]
    for i, cf in enumerate(cl_files):
        out_p = wm_train_dir / cf.name
        if out_p.exists():
            continue
        make_wm_image(cf).save(out_p)
        if (i + 1) % 25 == 0 or (i + 1) == len(cl_files):
            P(f"  [wm_train] {i+1}/{len(cl_files)}  ({time.time()-t:.0f}s)")
    ckpt_save(phase, {"n": cmd.n_train, "duration_sec": time.time() - t})
else:
    P(f"\n[Phase 2] [SKIP] cached")


# ──────────────────────────────────────────────────────────
#  Phase 3: Sanity check Stage1 on the wm_train set
# ──────────────────────────────────────────────────────────
@torch.no_grad()
def decode_secret(image_path: Path) -> np.ndarray:
    decoder.eval()
    img_t = load_image_tensor(image_path)
    lat = encode_image_to_latent(img_t)
    logits = decoder(lat)
    pred = (torch.sigmoid(logits) > 0.5).float()
    return pred[0].cpu().numpy().astype(np.int32)


def bit_acc_against_secret(decoded_bits: np.ndarray) -> float:
    target = secret_bits[0].cpu().numpy().astype(np.int32)
    return float((decoded_bits == target).mean())


phase = "P3_sanity_check"
if not ckpt_done(phase):
    P("\n[Phase 3] Sanity: decode secret from wm_train + clean_train")
    wm_files = sorted(wm_train_dir.glob("*.png"))
    cl_files = sorted(clean_train_dir.glob("*.png"))
    n_check = min(50, len(wm_files), len(cl_files))
    bits_wm = np.stack([decode_secret(p) for p in wm_files[:n_check]], axis=0)
    bits_cl = np.stack([decode_secret(p) for p in cl_files[:n_check]], axis=0)
    target = secret_bits[0].cpu().numpy().astype(np.int32)
    bit_acc_wm = float((bits_wm == target).mean())
    bit_acc_cl = float((bits_cl == target).mean())
    # AUC: per-image mean bit-agreement vs target
    score_wm = (bits_wm == target).mean(axis=1).tolist()
    score_cl = (bits_cl == target).mean(axis=1).tolist()
    preds = score_cl + score_wm
    labels = [0] * len(score_cl) + [1] * len(score_wm)
    fpr, tpr, _ = sk_metrics.roc_curve(labels, preds, pos_label=1)
    auc = float(sk_metrics.auc(fpr, tpr))
    tpr_at_1 = float(tpr[np.where(fpr < 0.01)[0][-1]]) if any(fpr < 0.01) else 0.0
    P(f"  wm_train  bit_acc={bit_acc_wm:.4f}  clean bit_acc={bit_acc_cl:.4f}  "
      f"AUC={auc:.4f}  TPR@1%={tpr_at_1:.2%}")
    ckpt_save(phase, {
        "wm_bit_acc": bit_acc_wm, "clean_bit_acc": bit_acc_cl,
        "auc": auc, "tpr_at_fpr_001": tpr_at_1,
    })
else:
    P(f"\n[Phase 3] [SKIP] cached AUC={ckpt['results'][phase]['auc']:.4f}")


# ──────────────────────────────────────────────────────────
#  Phase 4: LoRA fine-tune attacker on SleeperMark wm_train
# ──────────────────────────────────────────────────────────
phase = "P4_attacker_finetune"
attacker_lora_dir = RUN / "attacker_lora"
attacker_lora_dir.mkdir(exist_ok=True)
if not ckpt_done(phase):
    P(f"\n[Phase 4] LoRA fine-tune attacker on {cmd.n_train} SleeperMark-wm images")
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
        radio_delta=0.0,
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
    try:
        attacker_pipe.unet.save_pretrained(str(attacker_lora_dir / "lora"))
    except Exception as ex:
        P(f"  [warn] save unet: {ex}")
    ckpt_save(phase, {"train_sec": train_sec, "n_train": cmd.n_train})
else:
    P(f"\n[Phase 4] [SKIP] cached")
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
#  Phase 5: Generate attacker / clean images
# ──────────────────────────────────────────────────────────
from experiments.safe_pipe import harden_for_inference
harden_for_inference(attacker_pipe)
harden_for_inference(pipe)
P("  [dtype] attacker_pipe and pipe hardened (fp16 + safe VAE decode)")

phase = "P5_attacker_generate"
attacker_gen_dir = RUN / "attacker_gen"
clean_gen_dir = RUN / "clean_gen"
attacker_gen_dir.mkdir(exist_ok=True)
clean_gen_dir.mkdir(exist_ok=True)


def gen_with_pipe(_pipe, prompts: List[str], n: int, seed_off: int, out_dir: Path) -> None:
    target_dtype = _pipe.unet.dtype if hasattr(_pipe, 'unet') else torch.float16
    for i, prompt in enumerate(prompts[:n]):
        out_p = out_dir / f"{i:04d}.png"
        if out_p.exists():
            continue
        g = torch.Generator("cpu").manual_seed(seed_off + i)
        lat = torch.randn(1, 4, 64, 64, generator=g, dtype=target_dtype, device="cpu")
        lat = lat.to(device=_pipe.device)
        out = _pipe(
            prompt,
            num_images_per_prompt=1,
            guidance_scale=cmd.guidance_scale,
            num_inference_steps=cmd.num_inference_steps,
            height=512,
            width=512,
            latents=lat,
        )
        out.images[0].save(out_p)
        if (i + 1) % 25 == 0 or (i + 1) == n:
            P(f"  [{out_dir.name}] {i+1}/{n}")


if not ckpt_done(phase):
    P(f"\n[Phase 5] Generate {cmd.n_gen} attacker + {cmd.n_clean} vanilla images")
    t = time.time()
    P("  attacker generations...")
    gen_with_pipe(attacker_pipe, splits.eval, cmd.n_gen, cmd.seed + 50000, attacker_gen_dir)
    P("  vanilla generations...")
    gen_with_pipe(pipe, splits.clean, cmd.n_clean, cmd.seed + 60000, clean_gen_dir)
    ckpt_save(phase, {"duration_sec": time.time() - t})
else:
    P(f"\n[Phase 5] [SKIP] cached")

# Free attacker
del attacker_pipe
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()


# ──────────────────────────────────────────────────────────
#  Phase 6: Decode SleeperMark secret from attacker images
# ──────────────────────────────────────────────────────────
phase = "P6_radioactive_decode"
if not ckpt_done(phase):
    P("\n[Phase 6] Decode 48-bit secret from attacker / clean images")
    attacker_files = sorted(attacker_gen_dir.glob("*.png"))[:cmd.n_gen]
    clean_files = sorted(clean_gen_dir.glob("*.png"))[:cmd.n_clean]
    bits_atk = np.stack([decode_secret(p) for p in attacker_files], axis=0)
    bits_cln = np.stack([decode_secret(p) for p in clean_files], axis=0)
    target = secret_bits[0].cpu().numpy().astype(np.int32)
    score_atk = (bits_atk == target).mean(axis=1).tolist()
    score_cln = (bits_cln == target).mean(axis=1).tolist()
    bit_acc_atk = float((bits_atk == target).mean())
    bit_acc_cln = float((bits_cln == target).mean())
    preds = score_cln + score_atk
    labels = [0] * len(score_cln) + [1] * len(score_atk)
    fpr, tpr, _ = sk_metrics.roc_curve(labels, preds, pos_label=1)
    auc = float(sk_metrics.auc(fpr, tpr))
    tpr_at_1 = float(tpr[np.where(fpr < 0.01)[0][-1]]) if any(fpr < 0.01) else 0.0
    tpr_at_5 = float(tpr[np.where(fpr < 0.05)[0][-1]]) if any(fpr < 0.05) else 0.0
    res = {
        "auc": auc,
        "tpr_at_fpr_001": tpr_at_1,
        "tpr_at_fpr_005": tpr_at_5,
        "attacker_bit_acc_mean": bit_acc_atk,
        "clean_bit_acc_mean": bit_acc_cln,
        "attacker_score_mean": float(np.mean(score_atk)),
        "clean_score_mean": float(np.mean(score_cln)),
    }
    P(f"  attacker mean bit_acc = {bit_acc_atk:.4f}    clean = {bit_acc_cln:.4f}")
    P(f"  Radioactive AUC = {auc:.4f}    TPR@1%FPR = {tpr_at_1:.2%}    TPR@5%FPR = {tpr_at_5:.2%}")
    ckpt_save(phase, res)
else:
    P(f"\n[Phase 6] [SKIP] cached AUC={ckpt['results'][phase]['auc']:.4f}")


manifest = {
    "experiment": "sleepermark_radioactive",
    "model_id": MODEL,
    "config": vars(cmd),
    "caption_file": str(Path(caption_file).resolve()),
    "caption_sha256": hashlib.sha256(Path(caption_file).read_bytes()).hexdigest() if Path(caption_file).is_file() else "",
    "started_at": datetime.now().isoformat(),
    "protocol_note": (
        "Stage1 (encoder+decoder) trained on N=200 prompt-generated cover images "
        "for `--stage1-epochs` epochs (lighter than the official COCO-10k pretrain). "
        "Stage2 LoRA fine-tune attacker uses same hyperparams as LSR P3."
    ),
}
(RUN / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str))


P(f"\n{'='*72}")
P(f"  FINAL SUMMARY — SleeperMark Radioactive Comparison")
P(f"{'='*72}")
sanity = ckpt["results"].get("P3_sanity_check", {})
radio = ckpt["results"].get("P6_radioactive_decode", {})
P(f"  Sanity (Stage1 on its own wm images): bit_acc={sanity.get('wm_bit_acc', 0):.4f}  AUC={sanity.get('auc', 0):.4f}")
P(f"  Radioactive (Stage1 on adversary gen): bit_acc={radio.get('attacker_bit_acc_mean', 0):.4f}  AUC={radio.get('auc', 0):.4f}  TPR@1%={radio.get('tpr_at_fpr_001', 0):.2%}")
P(f"{'='*72}\n")
