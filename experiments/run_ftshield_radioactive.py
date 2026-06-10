"""
FT-Shield Radioactive Comparison
=================================

FT-Shield detects unauthorized fine-tuning by training a binary classifier
on watermarked vs clean images, then scoring suspect model outputs.

Under our shared "fine-tune attack" protocol:
  1. Generate N watermarked images using FT-Shield's perturbation approach
     (learnable pixel perturbation optimized for post-FT detectability).
  2. Adversary LoRA fine-tunes a fresh SD on the N watermarked images.
  3. Detector (ResNet18 classifier) scores attacker outputs vs vanilla.

This shows FT-Shield's single-image-classification detector performance
under the same radioactive provenance protocol as LSR.
"""
from __future__ import annotations

import argparse
import copy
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
os.environ.update({"TRANSFORMERS_VERBOSITY": "error", "PYTHONUNBUFFERED": "1", "WANDB_DISABLED": "true"})


def P(msg: str) -> None:
    print(msg, flush=True)


parser = argparse.ArgumentParser(description="FT-Shield-style radioactive comparison")
parser.add_argument("--caption-file", default=os.environ.get("ALIGN_CAPTION_FILE"))
parser.add_argument("--seed", type=int, default=int(os.environ.get("ALIGN_SEED", "2025")))
parser.add_argument("--n-train", type=int, default=200)
parser.add_argument("--n-gen", type=int, default=100)
parser.add_argument("--n-clean", type=int, default=100)
parser.add_argument("--lora-rank", type=int, default=16)
parser.add_argument("--lora-epochs", type=int, default=200)
parser.add_argument("--lora-lr", type=float, default=5e-5)
parser.add_argument("--lora-batch", type=int, default=8)
parser.add_argument("--perturbation-eps", type=float, default=8.0 / 255,
                    help="FT-Shield pixel perturbation L-inf budget")
parser.add_argument("--perturbation-steps", type=int, default=50,
                    help="PGD steps for FT-Shield perturbation optimization")
parser.add_argument("--detector-epochs", type=int, default=20)
parser.add_argument("--detector-batch", type=int, default=16)
parser.add_argument("--detector-lr", type=float, default=1e-4)
parser.add_argument("--num-inference-steps", type=int, default=50)
parser.add_argument("--guidance-scale", type=float, default=7.5)
parser.add_argument("--resume-run", default=None)
cmd = parser.parse_args()


WORK = Path(os.environ.get("RADIO_WORK_DIR", PROJECT_ROOT))
results_root = WORK / "results" / "baseline_radioactive" / "ftshield"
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
P(f"  FT-Shield-style radioactive comparison")
P(f"  model    : {MODEL}")
P(f"  output   : {RUN}")
P(f"  N_train  : {cmd.n_train}    N_gen: {cmd.n_gen}    N_clean: {cmd.n_clean}")
P(f"  LoRA     : rank={cmd.lora_rank} lr={cmd.lora_lr} ep={cmd.lora_epochs} batch={cmd.lora_batch}")
P(f"  FT-Shield: eps={cmd.perturbation_eps:.4f} steps={cmd.perturbation_steps}")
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


def gen_images(_pipe, prompts, n, seed_off, label="gen"):
    imgs = []
    for s in range(0, n, 8):
        e = min(s + 8, n)
        ps = [prompts[i % len(prompts)] for i in range(s, e)]
        gs = [torch.Generator("cpu").manual_seed(seed_off + i) for i in range(s, e)]
        imgs.extend(_pipe(ps, num_inference_steps=cmd.num_inference_steps,
                          guidance_scale=cmd.guidance_scale, generator=gs).images)
        if e % 50 == 0 or e == n:
            P(f"  [{label}] {e}/{n}")
    return imgs


def save_imgs(imgs, folder):
    folder.mkdir(parents=True, exist_ok=True)
    for i, img in enumerate(imgs):
        img.save(folder / f"{i:04d}.png")


# FT-Shield perturbation: adversarial pixel perturbation optimized for
# post-VAE-encode separability (proxy for post-FT detectability).
def ftshield_perturb(images: List[Image.Image], vae, eps: float, steps: int) -> List[Image.Image]:
    """Apply FT-Shield-style learned perturbation to maximize VAE latent separability."""
    from torchvision import transforms
    to_tensor = transforms.ToTensor()
    to_pil = transforms.ToPILImage()

    perturbed = []
    vae_enc = vae.encoder if hasattr(vae, 'encoder') else vae
    for idx, img in enumerate(images):
        x = to_tensor(img.resize((512, 512))).unsqueeze(0).to(DEVICE)
        delta = torch.zeros_like(x, requires_grad=True)
        optimizer = torch.optim.Adam([delta], lr=eps / 5)

        for step in range(steps):
            optimizer.zero_grad()
            x_adv = torch.clamp(x + delta, 0, 1)
            x_adv_fp32 = x_adv.float()
            x_clean_fp32 = x.float()
            with torch.no_grad():
                z_clean = vae.encode((x_clean_fp32 * 2 - 1).to(vae.dtype)).latent_dist.mean
            z_adv = vae.encode((x_adv_fp32 * 2 - 1).to(vae.dtype)).latent_dist.mean
            loss = -torch.norm(z_adv - z_clean.detach())
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                delta.data = torch.clamp(delta.data, -eps, eps)
                delta.data = torch.clamp(x + delta.data, 0, 1) - x

        with torch.no_grad():
            x_final = torch.clamp(x + delta, 0, 1).squeeze(0).cpu()
        perturbed.append(to_pil(x_final))
        if (idx + 1) % 50 == 0 or idx == 0:
            P(f"  [perturb] {idx+1}/{len(images)}")
    return perturbed


# Phase 1: Generate clean images then apply FT-Shield perturbation
wm_train_dir = RUN / "wm_train"
clean_train_dir = RUN / "clean_train"

phase = "P1_generate_perturb"
if not ckpt_done(phase):
    P(f"\n[Phase 1] Generate {cmd.n_train} clean + apply FT-Shield perturbation")
    t = time.time()
    clean_imgs = gen_images(pipe, splits.train, cmd.n_train, cmd.seed + 10000, "clean_train")
    save_imgs(clean_imgs, clean_train_dir)
    wm_imgs = ftshield_perturb(clean_imgs, pipe.vae, cmd.perturbation_eps, cmd.perturbation_steps)
    save_imgs(wm_imgs, wm_train_dir)
    ckpt_save(phase, {"n": cmd.n_train, "duration_sec": time.time() - t})
else:
    P(f"[Phase 1] [SKIP] cached")


# Phase 2: Train binary detector
class ImgFolderDS(Dataset):
    def __init__(self, items: List[Tuple[Path, int]], train_aug=False):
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

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        img = Image.open(path).convert("RGB")
        return self.tf(img), torch.tensor(label, dtype=torch.long)


def build_detector():
    from torchvision import models
    m = models.resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, 2)
    return m.to(DEVICE)


phase = "P2_detector_train"
det_path = RUN / "detector.pt"
if not ckpt_done(phase):
    P(f"\n[Phase 2] Train FT-Shield detector ({cmd.detector_epochs} epochs)")
    n_val = max(20, int(cmd.n_train * 0.2))
    random.seed(cmd.seed)
    wm_files = sorted(wm_train_dir.glob("*.png"))[:cmd.n_train]
    cl_files = sorted(clean_train_dir.glob("*.png"))[:cmd.n_train]
    val_idx = set(random.sample(range(cmd.n_train), n_val))
    train_items = [(p, 1) for i, p in enumerate(wm_files) if i not in val_idx]
    train_items += [(p, 0) for i, p in enumerate(cl_files) if i not in val_idx]
    val_items = [(p, 1) for i, p in enumerate(wm_files) if i in val_idx]
    val_items += [(p, 0) for i, p in enumerate(cl_files) if i in val_idx]
    random.shuffle(train_items)

    det = build_detector()
    train_ds = ImgFolderDS(train_items, train_aug=True)
    val_ds = ImgFolderDS(val_items)
    train_dl = DataLoader(train_ds, batch_size=cmd.detector_batch, shuffle=True, num_workers=2)
    val_dl = DataLoader(val_ds, batch_size=cmd.detector_batch, shuffle=False, num_workers=2)
    optim = torch.optim.AdamW(det.parameters(), lr=cmd.detector_lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=cmd.detector_epochs)
    crit = nn.CrossEntropyLoss()

    t = time.time()
    for ep in range(cmd.detector_epochs):
        det.train()
        for x, y in train_dl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optim.zero_grad()
            crit(det(x), y).backward()
            optim.step()
        sched.step()
        det.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for x, y in val_dl:
                x, y = x.to(DEVICE), y.to(DEVICE)
                correct += (det(x).argmax(-1) == y).sum().item()
                total += x.size(0)
        if (ep + 1) % 5 == 0:
            P(f"  [det] ep {ep+1}/{cmd.detector_epochs} val_acc={correct/max(total,1):.4f}")

    torch.save(det.state_dict(), det_path)
    train_sec = time.time() - t
    ckpt_save(phase, {"train_sec": train_sec, "epochs": cmd.detector_epochs})
else:
    P(f"[Phase 2] [SKIP] cached")
    det = build_detector()
    det.load_state_dict(torch.load(det_path, map_location=DEVICE))


# Phase 3: LoRA fine-tune attacker
phase = "P3_attacker_finetune"
if not ckpt_done(phase):
    P(f"\n[Phase 3] LoRA fine-tune on {cmd.n_train} FT-Shield-wm images")
    from radioactive.config import RadioactiveConfig
    from radioactive.train.finetune import LoRAFineTuner
    from experiments.sota_common import clone_pipe

    ft_cfg = RadioactiveConfig(
        model_id=MODEL, lora_rank=cmd.lora_rank, lora_alpha=cmd.lora_rank,
        lora_lr=cmd.lora_lr, lora_epochs=cmd.lora_epochs, lora_batch_size=cmd.lora_batch,
        radio_delta=0.0, num_inference_steps=cmd.num_inference_steps,
        output_dir=str(RUN / "attacker_lora"), device=DEVICE,
    )
    ft = LoRAFineTuner(ft_cfg)
    t = time.time()
    attacker_pipe = ft.finetune(clone_pipe(pipe), image_dir=str(wm_train_dir),
                                 prompts=splits.train, carrier_flat=None)
    ckpt_save(phase, {"train_sec": time.time() - t})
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

# Phase 4: Generate + detect
phase = "P4_detect"
if not ckpt_done(phase):
    P(f"\n[Phase 4] Generate {cmd.n_gen} attacker + {cmd.n_clean} clean, then detect")
    attacker_gen = gen_images(attacker_pipe, splits.eval, cmd.n_gen, cmd.seed + 50000, "attacker")
    save_imgs(attacker_gen, RUN / "attacker_gen")
    del attacker_pipe; gc.collect(); torch.cuda.empty_cache()
    clean_gen = gen_images(pipe, splits.clean, cmd.n_clean, cmd.seed + 60000, "clean")
    save_imgs(clean_gen, RUN / "clean_gen")

    det.eval()
    def score_dir(d):
        ds = ImgFolderDS([(p, 0) for p in sorted(d.glob("*.png"))], train_aug=False)
        dl = DataLoader(ds, batch_size=cmd.detector_batch, shuffle=False, num_workers=2)
        scores = []
        with torch.no_grad():
            for x, _ in dl:
                scores.extend(F.softmax(det(x.to(DEVICE)), dim=-1)[:, 1].cpu().tolist())
        return scores

    s_w = score_dir(RUN / "attacker_gen")
    s_c = score_dir(RUN / "clean_gen")
    preds = s_c + s_w
    labels = [0] * len(s_c) + [1] * len(s_w)
    fpr, tpr, _ = sk_metrics.roc_curve(labels, preds, pos_label=1)
    auc = float(sk_metrics.auc(fpr, tpr))
    tpr_at_1 = float(tpr[np.where(fpr < 0.01)[0][-1]]) if any(fpr < 0.01) else 0.0
    tpr_at_5 = float(tpr[np.where(fpr < 0.05)[0][-1]]) if any(fpr < 0.05) else 0.0
    res = {"auc": auc, "tpr_at_fpr_001": tpr_at_1, "tpr_at_fpr_005": tpr_at_5,
           "n_attacker": len(s_w), "n_clean": len(s_c)}
    P(f"  FT-Shield AUC={auc:.4f} TPR@1%={tpr_at_1:.2%} TPR@5%={tpr_at_5:.2%}")
    ckpt_save(phase, res)
else:
    P(f"[Phase 4] [SKIP] cached AUC={ckpt['results'][phase].get('auc', 0):.4f}")

P(f"\n{'='*72}")
P(f"  FINAL: FT-Shield AUC={ckpt['results'].get('P4_detect', {}).get('auc', 0):.4f}")
P(f"{'='*72}\n")
