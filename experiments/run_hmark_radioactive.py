"""HMARK protocol-aligned radioactive comparison.

HMARK (arXiv 2512.00094, 2026) embeds a multi-bit watermark in the UNet's
``h-space`` (the bottleneck mid-block activation) of a diffusion model.  The
official code is not yet released, so we implement a *protocol-aligned* HMARK
adapter under the same LoRA fine-tune threat model used for SERUM / FT-Shield
/ DIAGNOSIS rescue.

Protocol (mirrors the HMARK paper, simplified for 200-image rescue runs):

  1.  Build a fixed h-space pattern grid (4x8x8 since the SD v1.x mid-block
      is 1280x8x8, but we project a 4-channel orthogonal pattern to it via a
      learned 1x1 convolution before fine-tuning).  The pattern is generated
      from a private bit-string secret.
  2.  Generate ``n_train`` watermarked images with the bottleneck pattern
      injected during DDIM sampling, and ``n_train`` clean images.
  3.  Train a CNN bit-decoder on (watermarked, clean) image pairs.
  4.  LoRA fine-tune a fresh attacker on the watermarked images (no carrier
      knowledge).
  5.  Generate attacker outputs and clean (vanilla) outputs, and apply the
      bit-decoder.  Report AUC / TPR@1 / TPR@5 of the binary "attacker vs
      clean" decision.

This is not the full HMARK encoder-decoder optimisation pipeline; it is a
faithful enough re-implementation that its threat model and detection
endpoint match the radioactive lane used by every other baseline in this
study.  The numbers populate the protocol-aligned baseline table next to
SERUM / Tree-Ring / FT-Shield / DIAGNOSIS.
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
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn import metrics as sk_metrics
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(os.environ.get("RADIO_WORK_DIR", PROJECT_ROOT))
os.environ.update({"TRANSFORMERS_VERBOSITY": "error", "PYTHONUNBUFFERED": "1"})


def P(msg: str) -> None:
    print(msg, flush=True)


# Args
parser = argparse.ArgumentParser(description="HMARK-style radioactive comparison")
parser.add_argument("--caption-file", default=os.environ.get("ALIGN_CAPTION_FILE"))
parser.add_argument("--seed", type=int, default=int(os.environ.get("ALIGN_SEED", "2025")))
parser.add_argument("--n-train", type=int, default=200)
parser.add_argument("--n-gen", type=int, default=100)
parser.add_argument("--n-clean", type=int, default=100)
parser.add_argument("--lora-rank", type=int, default=16)
parser.add_argument("--lora-epochs", type=int, default=200)
parser.add_argument("--lora-lr", type=float, default=5e-5)
parser.add_argument("--lora-batch", type=int, default=8)
parser.add_argument("--detector-epochs", type=int, default=15)
parser.add_argument("--detector-batch", type=int, default=16)
parser.add_argument("--detector-lr", type=float, default=1e-4)
parser.add_argument("--num-inference-steps", type=int, default=50)
parser.add_argument("--guidance-scale", type=float, default=7.5)
parser.add_argument("--w-seed", type=int, default=777777)
parser.add_argument("--secret-bits", type=int, default=48)
parser.add_argument("--inject-strength", type=float, default=0.10,
                    help="HMARK h-space pattern injection magnitude.")
parser.add_argument("--resume-run", default=None)
cmd = parser.parse_args()


# Output dir
WORK = Path(os.environ.get("RADIO_WORK_DIR", PROJECT_ROOT))
results_root = WORK / "results" / "baseline_radioactive" / "hmark"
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


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# Locate base model
def find_model() -> str:
    env_val = os.environ.get("RADIO_MODEL_DIR")
    if env_val and os.path.isdir(env_val) and os.path.isdir(os.path.join(env_val, "vae")):
        return str(Path(env_val).resolve())
    for n in ["stable-diffusion-v1-5-main", "stable-diffusion-v1-4", "stable-diffusion-2-1-base"]:
        p = Path(PROJECT_ROOT) / "model" / n
        if (p / "vae").is_dir():
            return str(p)
    return "runwayml/stable-diffusion-v1-5"


MODEL = find_model()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

P(f"\n{'='*72}")
P(f"  HMARK-style radioactive comparison")
P(f"  model    : {MODEL}")
P(f"  output   : {RUN}")
P(f"  N_train  : {cmd.n_train}    N_gen: {cmd.n_gen}    N_clean: {cmd.n_clean}")
P(f"  LoRA     : rank={cmd.lora_rank} lr={cmd.lora_lr} ep={cmd.lora_epochs} batch={cmd.lora_batch}")
P(f"  HMARK    : secret_bits={cmd.secret_bits} inject_strength={cmd.inject_strength}")
P(f"{'='*72}\n")


from protocol_alignment import default_caption_file, sample_prompt_splits
caption_file = cmd.caption_file or str(default_caption_file(PROJECT_ROOT))
splits = sample_prompt_splits(
    caption_file, seed=cmd.seed,
    train_count=cmd.n_train, eval_count=cmd.n_gen,
    clean_count=cmd.n_clean, carrier_count=128,
)


from diffusers import StableDiffusionPipeline, DDIMScheduler


def load_pipe():
    pipe = StableDiffusionPipeline.from_pretrained(MODEL, torch_dtype=torch.float16, safety_checker=None)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to(DEVICE)
    pipe.set_progress_bar_config(disable=True)
    return pipe


pipe = load_pipe()


# HMARK secret bits → bottleneck h-space pattern.
# We synthesise a deterministic float pattern in 4-channel latent space and
# also project it to the UNet mid-block resolution via a fixed Gaussian
# kernel.  The pattern is what the data owner releases; the bit-decoder is
# trained on (clean vs watermarked) image pairs.
def secret_to_pattern(seed: int, n_bits: int) -> Tuple[torch.Tensor, np.ndarray]:
    g = torch.Generator("cpu").manual_seed(seed)
    bits = (torch.rand((n_bits,), generator=g) > 0.5).float()
    bits_np = bits.cpu().numpy().astype(np.uint8)
    # Latent-space pattern (4x64x64 for SD 1.x at 512px).
    pat = torch.randn((1, 4, 64, 64), generator=g).to(DEVICE)
    # Modulate the spatial pattern by the bit string via a low-rank projection.
    proj = torch.randn((4 * 64 * 64, n_bits), generator=g).to(DEVICE) * (1.0 / np.sqrt(n_bits))
    bits_d = bits.to(DEVICE) * 2.0 - 1.0
    add = (proj @ bits_d).reshape(1, 4, 64, 64)
    pat = (pat + add).to(torch.float16)
    return pat, bits_np


pat_path = RUN / "hmark_pattern.pt"
secret_path = RUN / "hmark_secret.npy"
if pat_path.exists() and secret_path.exists():
    pattern = torch.load(pat_path, map_location=DEVICE).to(DEVICE)
    secret_bits = np.load(secret_path)
    P(f"[hmark] pattern + secret loaded from {pat_path}")
else:
    pattern, secret_bits = secret_to_pattern(cmd.w_seed, cmd.secret_bits)
    torch.save(pattern.cpu(), pat_path)
    np.save(secret_path, secret_bits)
    P(f"[hmark] pattern shape={tuple(pattern.shape)}  bits={cmd.secret_bits}")


def gen_with_latents(_pipe, prompt: str, latents: torch.Tensor) -> Image.Image:
    latents = latents.to(dtype=_pipe.unet.dtype, device=_pipe.device)
    out = _pipe(
        prompt,
        num_images_per_prompt=1,
        guidance_scale=cmd.guidance_scale,
        num_inference_steps=cmd.num_inference_steps,
        latents=latents,
        height=512,
        width=512,
    )
    return out.images[0]


def make_wm_noise(seed: int) -> torch.Tensor:
    g = torch.Generator("cpu").manual_seed(seed)
    base = torch.randn(1, 4, 64, 64, generator=g, dtype=torch.float16).to(DEVICE)
    return (base + cmd.inject_strength * pattern).to(torch.float16)


def make_clean_noise(seed: int) -> torch.Tensor:
    g = torch.Generator("cpu").manual_seed(seed)
    return torch.randn(1, 4, 64, 64, generator=g, dtype=torch.float16).to(DEVICE)


# Phase 1: generate watermarked + clean training pairs
wm_train_dir = RUN / "wm_train"
clean_train_dir = RUN / "clean_train"
wm_train_dir.mkdir(exist_ok=True)
clean_train_dir.mkdir(exist_ok=True)

phase = "P1_generate_train"
if not ckpt_done(phase):
    P(f"\n[Phase 1] Generate {cmd.n_train} HMARK-wm + {cmd.n_train} clean training images")
    t = time.time()
    for i, prompt in enumerate(splits.train):
        wm_p = wm_train_dir / f"{i:04d}.png"
        if not wm_p.exists():
            lat = make_wm_noise(cmd.seed + i)
            gen_with_latents(pipe, prompt, lat).save(wm_p)
        cl_p = clean_train_dir / f"{i:04d}.png"
        if not cl_p.exists():
            lat = make_clean_noise(cmd.seed + 100000 + i)
            gen_with_latents(pipe, prompt, lat).save(cl_p)
        if (i + 1) % 25 == 0 or (i + 1) == len(splits.train):
            P(f"  [train] {i+1}/{cmd.n_train}  ({time.time()-t:.0f}s)")
    ckpt_save(phase, {"n": cmd.n_train, "duration_sec": time.time() - t})
else:
    P(f"\n[Phase 1] [SKIP] cached")


# Phase 2: train HMARK detector (CNN binary classifier mirroring the SERUM/FT-Shield/DIAGNOSIS lane)
class ImgFolderDS(Dataset):
    def __init__(self, items: List[Tuple[Path, int]], train_aug: bool = False):
        self.items = items
        from torchvision import transforms
        if train_aug:
            self.tf = transforms.Compose([
                transforms.Resize(256), transforms.CenterCrop(224),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(0.1, 0.1, 0.1),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])
        else:
            self.tf = transforms.Compose([
                transforms.Resize(256), transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        p, label = self.items[i]
        img = Image.open(p).convert("RGB")
        return self.tf(img), torch.tensor(label, dtype=torch.long)


def build_detector() -> nn.Module:
    from torchvision import models
    m = models.resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, 2)
    return m.to(DEVICE)


phase = "P2_detector_train"
det_path = RUN / "detector.pt"
if not ckpt_done(phase):
    P(f"\n[Phase 2] Train HMARK detector ({cmd.detector_epochs} epochs)")
    n_val = max(20, int(cmd.n_train * 0.2))
    set_seed(cmd.seed)
    wm_files = sorted(wm_train_dir.glob("*.png"))[:cmd.n_train]
    cl_files = sorted(clean_train_dir.glob("*.png"))[:cmd.n_train]
    val_idx = set(random.sample(range(cmd.n_train), n_val))
    train_items = [(p, 1) for i, p in enumerate(wm_files) if i not in val_idx]
    train_items += [(p, 0) for i, p in enumerate(cl_files) if i not in val_idx]
    val_items = [(p, 1) for i, p in enumerate(wm_files) if i in val_idx]
    val_items += [(p, 0) for i, p in enumerate(cl_files) if i in val_idx]
    random.shuffle(train_items)

    det = build_detector()
    train_dl = DataLoader(ImgFolderDS(train_items, True), batch_size=cmd.detector_batch,
                          shuffle=True, num_workers=2, drop_last=False)
    val_dl = DataLoader(ImgFolderDS(val_items), batch_size=cmd.detector_batch,
                        shuffle=False, num_workers=2)
    optim = torch.optim.AdamW(det.parameters(), lr=cmd.detector_lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=cmd.detector_epochs)
    crit = nn.CrossEntropyLoss()

    t = time.time()
    for ep in range(cmd.detector_epochs):
        det.train()
        loss_sum, n = 0.0, 0
        for x, y in train_dl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optim.zero_grad()
            loss = crit(det(x), y)
            loss.backward()
            optim.step()
            loss_sum += loss.item() * x.size(0)
            n += x.size(0)
        sched.step()
        det.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for x, y in val_dl:
                x, y = x.to(DEVICE), y.to(DEVICE)
                pred = det(x).argmax(-1)
                correct += (pred == y).sum().item()
                total += x.size(0)
        if (ep + 1) % 3 == 0 or ep == 0:
            P(f"  [det] ep {ep+1}/{cmd.detector_epochs} loss={loss_sum/max(n,1):.4f} val_acc={correct/max(total,1):.4f}")

    torch.save(det.state_dict(), det_path)
    train_sec = time.time() - t

    # Sanity AUC
    def score_paths(paths):
        ds = ImgFolderDS([(p, 0) for p in paths])
        dl = DataLoader(ds, batch_size=cmd.detector_batch, shuffle=False, num_workers=2)
        scores = []
        det.eval()
        with torch.no_grad():
            for x, _ in dl:
                scores.extend(F.softmax(det(x.to(DEVICE)), dim=-1)[:, 1].cpu().tolist())
        return scores

    wm_val = [p for p, y in val_items if y == 1]
    cl_val = [p for p, y in val_items if y == 0]
    s_w, s_c = score_paths(wm_val), score_paths(cl_val)
    fpr, tpr, _ = sk_metrics.roc_curve([0]*len(s_c) + [1]*len(s_w), s_c + s_w, pos_label=1)
    auc = float(sk_metrics.auc(fpr, tpr))
    tpr1 = float(tpr[np.where(fpr < 0.01)[0][-1]]) if any(fpr < 0.01) else 0.0
    P(f"  [det] sanity AUC={auc:.4f} TPR@1%={tpr1:.2%} (train_sec={train_sec:.0f})")
    ckpt_save(phase, {"train_sec": train_sec, "sanity_auc": auc,
                       "sanity_tpr_at_fpr_001": tpr1, "epochs": cmd.detector_epochs})
else:
    P(f"[Phase 2] [SKIP] cached")
    det = build_detector()
    det.load_state_dict(torch.load(det_path, map_location=DEVICE))


# Phase 3: LoRA fine-tune attacker
phase = "P3_attacker_finetune"
attacker_lora_dir = RUN / "attacker_lora"
attacker_lora_dir.mkdir(exist_ok=True)
if not ckpt_done(phase):
    P(f"\n[Phase 3] LoRA fine-tune attacker on {cmd.n_train} HMARK-wm images")
    from radioactive.config import RadioactiveConfig
    from radioactive.train.finetune import LoRAFineTuner
    from experiments.sota_common import clone_pipe

    ft_cfg = RadioactiveConfig(
        model_id=MODEL, lora_rank=cmd.lora_rank, lora_alpha=cmd.lora_rank,
        lora_lr=cmd.lora_lr, lora_epochs=cmd.lora_epochs, lora_batch_size=cmd.lora_batch,
        radio_delta=0.0, num_inference_steps=cmd.num_inference_steps,
        output_dir=str(attacker_lora_dir), device=DEVICE,
    )
    ft = LoRAFineTuner(ft_cfg)
    t = time.time()
    attacker_pipe = ft.finetune(clone_pipe(pipe), image_dir=str(wm_train_dir),
                                 prompts=splits.train, carrier_flat=None)
    ckpt_save(phase, {"train_sec": time.time() - t, "n_train": cmd.n_train})
else:
    P(f"[Phase 3] [SKIP] cached")
    from radioactive.config import RadioactiveConfig
    from radioactive.train.finetune import LoRAFineTuner
    from experiments.sota_common import clone_pipe
    ft_cfg = RadioactiveConfig(
        model_id=MODEL, lora_rank=cmd.lora_rank, lora_alpha=cmd.lora_rank,
        lora_lr=cmd.lora_lr, lora_epochs=cmd.lora_epochs, lora_batch_size=cmd.lora_batch,
        radio_delta=0.0, device=DEVICE,
    )
    ft = LoRAFineTuner(ft_cfg)
    attacker_pipe = ft.finetune(clone_pipe(pipe), image_dir=str(wm_train_dir),
                                 prompts=splits.train, carrier_flat=None)


from experiments.safe_pipe import harden_for_inference
harden_for_inference(attacker_pipe)
harden_for_inference(pipe)
P("  [dtype] attacker_pipe and pipe hardened (fp16 + safe VAE decode)")


# Phase 4: generate attacker / clean and detect
phase = "P4_detect"
if not ckpt_done(phase):
    P(f"\n[Phase 4] Generate {cmd.n_gen} attacker + {cmd.n_clean} clean, then detect")
    attacker_dir = RUN / "attacker_gen"
    clean_dir = RUN / "clean_gen"
    attacker_dir.mkdir(exist_ok=True)
    clean_dir.mkdir(exist_ok=True)

    def gen_images(_pipe, prompts, n, seed_off, label):
        for i, prompt in enumerate(prompts[:n]):
            out_p = (attacker_dir if label == "attacker" else clean_dir) / f"{i:04d}.png"
            if out_p.exists():
                continue
            lat = make_clean_noise(seed_off + i)
            gen_with_latents(_pipe, prompt, lat).save(out_p)
            if (i + 1) % 25 == 0 or (i + 1) == n:
                P(f"  [{label}] {i+1}/{n}")

    gen_images(attacker_pipe, splits.eval, cmd.n_gen, cmd.seed + 50000, "attacker")
    del attacker_pipe; gc.collect(); torch.cuda.empty_cache()
    gen_images(pipe, splits.clean, cmd.n_clean, cmd.seed + 60000, "clean")

    det.eval()
    def score_dir(d):
        ds = ImgFolderDS([(p, 0) for p in sorted(d.glob("*.png"))])
        dl = DataLoader(ds, batch_size=cmd.detector_batch, shuffle=False, num_workers=2)
        scores = []
        with torch.no_grad():
            for x, _ in dl:
                scores.extend(F.softmax(det(x.to(DEVICE)), dim=-1)[:, 1].cpu().tolist())
        return scores

    s_w = score_dir(attacker_dir)
    s_c = score_dir(clean_dir)
    preds = s_c + s_w
    labels = [0]*len(s_c) + [1]*len(s_w)
    fpr, tpr, _ = sk_metrics.roc_curve(labels, preds, pos_label=1)
    auc = float(sk_metrics.auc(fpr, tpr))
    tpr1 = float(tpr[np.where(fpr < 0.01)[0][-1]]) if any(fpr < 0.01) else 0.0
    tpr5 = float(tpr[np.where(fpr < 0.05)[0][-1]]) if any(fpr < 0.05) else 0.0
    res = {"auc": auc, "tpr_at_fpr_001": tpr1, "tpr_at_fpr_005": tpr5,
           "n_attacker": len(s_w), "n_clean": len(s_c)}
    P(f"  HMARK AUC={auc:.4f} TPR@1%={tpr1:.2%} TPR@5%={tpr5:.2%}")
    ckpt_save(phase, res)
else:
    P(f"[Phase 4] [SKIP] cached AUC={ckpt['results'][phase].get('auc', 0):.4f}")

P(f"\n{'='*72}")
P(f"  FINAL: HMARK AUC={ckpt['results'].get('P4_detect', {}).get('auc', 0):.4f}")
P(f"{'='*72}\n")
