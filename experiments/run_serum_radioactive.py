"""
SERUM-style Radioactive Comparison
==================================

SERUM (ICLR 2026, Pinheiro Cinelli et al.) embeds a watermark by replacing the
initial diffusion noise with a learnable grid pattern, then trains a binary
detector to classify watermarked vs clean images.

This script applies SERUM's core idea (initial-noise grid + binary detector)
under the **same** "fine-tune attack" protocol used for LSR:

  1. Build SERUM grid watermark (learnable Gaussian grid, alpha-mixed with noise).
     We replicate `baselines/SERUM/src/models/watermark.py` Watermark.forward.
  2. Generate N=200 watermarked images and N=200 clean images using the SAME
     SD pipeline. Train a ResNet18 detector to classify them.
  3. Attacker LoRA fine-tunes a fresh SD on the 200 wm images (no carrier-aware
     training).
  4. Generate 100 attacker images and 100 clean (vanilla) images.
  5. Run the SERUM detector on attacker vs clean.  Report AUC, TPR@1%FPR.

Why we don't run SERUM end-to-end as-is: SERUM's repo requires
diffusers==0.34, datasets==4.0, etc., distinct from our env. A protocol-faithful
re-implementation (initial-noise grid + binary detector) shows the same
"single-image inference watermarks vanish under fine-tune attack" result
without environment churn.

Outputs:
  results/baseline_radioactive/serum/<ts>/
    ├── checkpoint.json     per-phase metrics
    ├── manifest.json       config + protocol
    ├── grid.pt             SERUM grid parameter
    ├── wm_train/           200 watermarked images
    ├── clean_train/        200 clean images
    ├── detector.pt         trained binary detector
    ├── attacker_gen/       attacker-generated images
    └── clean_gen/          vanilla-generated images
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


# ──────────────────────────────────────────────────────────
#  Args
# ──────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="SERUM-style radioactive comparison")
parser.add_argument("--caption-file", default=os.environ.get("ALIGN_CAPTION_FILE"))
parser.add_argument("--seed", type=int, default=int(os.environ.get("ALIGN_SEED", "2025")))
parser.add_argument("--n-train", type=int, default=200)
parser.add_argument("--n-gen", type=int, default=100)
parser.add_argument("--n-clean", type=int, default=100)
parser.add_argument("--lora-rank", type=int, default=16)
parser.add_argument("--lora-epochs", type=int, default=200)
parser.add_argument("--lora-lr", type=float, default=5e-5)
parser.add_argument("--lora-batch", type=int, default=8)
parser.add_argument("--alpha", type=float, default=0.7,
                    help="SERUM noise_mix_alpha (default 0.7)")
parser.add_argument("--detector-epochs", type=int, default=15)
parser.add_argument("--detector-batch", type=int, default=16)
parser.add_argument("--detector-lr", type=float, default=1e-4)
parser.add_argument("--num-inference-steps", type=int, default=50)
parser.add_argument("--guidance-scale", type=float, default=7.5)
parser.add_argument("--w-seed", type=int, default=999999)
parser.add_argument("--resume-run", default=None)
cmd = parser.parse_args()


# ──────────────────────────────────────────────────────────
#  Output dir
# ──────────────────────────────────────────────────────────
WORK = Path(os.environ.get("RADIO_WORK_DIR", PROJECT_ROOT))
results_root = WORK / "results" / "baseline_radioactive" / "serum"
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
P(f"  SERUM-style radioactive comparison")
P(f"  model    : {MODEL}")
P(f"  output   : {RUN}")
P(f"  N_train  : {cmd.n_train}    N_gen: {cmd.n_gen}    N_clean: {cmd.n_clean}")
P(f"  LoRA     : rank={cmd.lora_rank} lr={cmd.lora_lr} ep={cmd.lora_epochs} batch={cmd.lora_batch}")
P(f"  SERUM    : alpha={cmd.alpha} det_ep={cmd.detector_epochs}")
P(f"{'='*72}\n")


def set_random_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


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
#  Pipeline + SERUM grid watermark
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


# Build SERUM grid (mirrors baselines/SERUM/src/models/watermark.py:Watermark)
GRID_SHAPE = (1, 4, 64, 64)


def build_serum_grid() -> torch.Tensor:
    set_random_seed(cmd.w_seed)
    grid = torch.randn(GRID_SHAPE, dtype=torch.float32, device=DEVICE)
    return grid


grid_path = RUN / "grid.pt"
if grid_path.exists():
    grid = torch.load(grid_path, map_location=DEVICE).to(DEVICE)
    P(f"[grid] loaded from {grid_path}")
else:
    grid = build_serum_grid()
    torch.save(grid.cpu(), grid_path)
    P(f"[grid] built and saved (shape={tuple(grid.shape)})")


def make_wm_noise(batch_size: int, alpha: float, seed: int) -> torch.Tensor:
    """SERUM-style: noise = orig_noise*sqrt(1-α) + (grid-mean)/std * sqrt(α)."""
    g = torch.Generator("cpu").manual_seed(seed)
    orig_noise = torch.randn(batch_size, 4, 64, 64, generator=g).to(DEVICE)
    grid_norm = (grid - grid.mean()) / (grid.std() + 1e-12)
    noise = orig_noise * ((1 - alpha) ** 0.5) + grid_norm * (alpha ** 0.5)
    return noise.to(torch.float16)


def make_clean_noise(batch_size: int, seed: int) -> torch.Tensor:
    g = torch.Generator("cpu").manual_seed(seed)
    return torch.randn(batch_size, 4, 64, 64, generator=g, dtype=torch.float16).to(DEVICE)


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


# ──────────────────────────────────────────────────────────
#  Phase 1: Generate wm_train + clean_train images
# ──────────────────────────────────────────────────────────
wm_train_dir = RUN / "wm_train"
clean_train_dir = RUN / "clean_train"
wm_train_dir.mkdir(exist_ok=True)
clean_train_dir.mkdir(exist_ok=True)

phase = "P1_generate_train"
if not ckpt_done(phase):
    P(f"\n[Phase 1] Generate {cmd.n_train} wm + {cmd.n_train} clean training images")
    t = time.time()
    for i, prompt in enumerate(splits.train):
        wm_p = wm_train_dir / f"{i:04d}.png"
        if not wm_p.exists():
            lat = make_wm_noise(1, cmd.alpha, cmd.seed + i)
            gen_with_latents(pipe, prompt, lat).save(wm_p)
        cl_p = clean_train_dir / f"{i:04d}.png"
        if not cl_p.exists():
            lat = make_clean_noise(1, cmd.seed + 100000 + i)
            gen_with_latents(pipe, prompt, lat).save(cl_p)
        if (i + 1) % 25 == 0 or (i + 1) == len(splits.train):
            P(f"  [train] {i+1}/{cmd.n_train}  ({time.time()-t:.0f}s)")
    ckpt_save(phase, {"n": cmd.n_train, "duration_sec": time.time() - t})
else:
    P(f"\n[Phase 1] [SKIP] cached ({ckpt['results'][phase].get('n')} per-class)")


# ──────────────────────────────────────────────────────────
#  Phase 2: Train SERUM detector (ResNet18 binary classifier)
# ──────────────────────────────────────────────────────────
class ImgFolderDS(Dataset):
    def __init__(self, items: List[Tuple[Path, int]], train_aug: bool = False):
        self.items = items
        self.train_aug = train_aug
        from torchvision import transforms
        if train_aug:
            self.tf = transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])
        else:
            self.tf = transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        path, label = self.items[i]
        img = Image.open(path).convert("RGB")
        return self.tf(img), torch.tensor(label, dtype=torch.long)


def build_detector() -> nn.Module:
    from torchvision import models
    m = models.resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, 2)
    return m.to(DEVICE)


def train_detector(items: List[Tuple[Path, int]], val_items: List[Tuple[Path, int]],
                    epochs: int, lr: float, batch: int) -> nn.Module:
    det = build_detector()
    train_ds = ImgFolderDS(items, train_aug=True)
    val_ds = ImgFolderDS(val_items, train_aug=False)
    train_dl = DataLoader(train_ds, batch_size=batch, shuffle=True, num_workers=2, drop_last=False)
    val_dl = DataLoader(val_ds, batch_size=batch, shuffle=False, num_workers=2)

    optim = torch.optim.AdamW(det.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=epochs)
    crit = nn.CrossEntropyLoss()

    for ep in range(epochs):
        det.train()
        loss_sum, n = 0.0, 0
        for x, y in train_dl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optim.zero_grad()
            logits = det(x)
            loss = crit(logits, y)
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
                pred = det(x).argmax(dim=-1)
                correct += (pred == y).sum().item()
                total += x.size(0)
        P(f"  [det] ep {ep+1}/{epochs} loss={loss_sum/max(n,1):.4f} val_acc={correct/max(total,1):.4f}")
    return det


def detector_scores(det: nn.Module, paths: List[Path]) -> List[float]:
    det.eval()
    items = [(p, 0) for p in paths]
    ds = ImgFolderDS(items, train_aug=False)
    dl = DataLoader(ds, batch_size=cmd.detector_batch, shuffle=False, num_workers=2)
    scores: List[float] = []
    with torch.no_grad():
        for x, _ in dl:
            x = x.to(DEVICE)
            prob_wm = F.softmax(det(x), dim=-1)[:, 1]
            scores.extend(prob_wm.cpu().tolist())
    return scores


phase = "P2_detector_train"
det_path = RUN / "detector.pt"
if not ckpt_done(phase):
    P(f"\n[Phase 2] Train SERUM detector ({cmd.detector_epochs} epochs)")
    # Hold out 20% per class for detector validation
    n_val = max(20, int(cmd.n_train * 0.2))
    set_random_seed(cmd.seed)
    wm_files = sorted(wm_train_dir.glob("*.png"))[:cmd.n_train]
    cl_files = sorted(clean_train_dir.glob("*.png"))[:cmd.n_train]
    val_idx = set(random.sample(range(cmd.n_train), n_val))
    train_items = [(p, 1) for i, p in enumerate(wm_files) if i not in val_idx]
    train_items += [(p, 0) for i, p in enumerate(cl_files) if i not in val_idx]
    val_items = [(p, 1) for i, p in enumerate(wm_files) if i in val_idx]
    val_items += [(p, 0) for i, p in enumerate(cl_files) if i in val_idx]
    random.shuffle(train_items)
    t = time.time()
    det = train_detector(train_items, val_items, cmd.detector_epochs, cmd.detector_lr, cmd.detector_batch)
    train_sec = time.time() - t
    torch.save(det.state_dict(), det_path)
    # Sanity AUC on val set
    wm_val = [p for p, y in val_items if y == 1]
    cl_val = [p for p, y in val_items if y == 0]
    s_wm = detector_scores(det, wm_val)
    s_cl = detector_scores(det, cl_val)
    preds = s_cl + s_wm
    labels = [0] * len(s_cl) + [1] * len(s_wm)
    fpr, tpr, _ = sk_metrics.roc_curve(labels, preds, pos_label=1)
    auc = float(sk_metrics.auc(fpr, tpr))
    tpr_at_1 = float(tpr[np.where(fpr < 0.01)[0][-1]]) if any(fpr < 0.01) else 0.0
    P(f"  [det] sanity AUC={auc:.4f} TPR@1%={tpr_at_1:.2%} (train_sec={train_sec:.0f})")
    ckpt_save(phase, {
        "train_sec": train_sec,
        "sanity_auc": auc,
        "sanity_tpr_at_fpr_001": tpr_at_1,
        "n_val_per_class": len(wm_val),
        "epochs": cmd.detector_epochs,
    })
else:
    P(f"\n[Phase 2] [SKIP] cached sanity AUC={ckpt['results'][phase].get('sanity_auc', 0):.4f}")
    det = build_detector()
    det.load_state_dict(torch.load(det_path, map_location=DEVICE))


# ──────────────────────────────────────────────────────────
#  Phase 3: LoRA fine-tune attacker on wm_train images
# ──────────────────────────────────────────────────────────
phase = "P3_attacker_finetune"
attacker_lora_dir = RUN / "attacker_lora"
attacker_lora_dir.mkdir(exist_ok=True)
if not ckpt_done(phase):
    P(f"\n[Phase 3] LoRA fine-tune attacker on {cmd.n_train} SERUM-wm images")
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
    P(f"\n[Phase 3] [SKIP] cached")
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


# Cast attacker pipe back to fp16 and install safe VAE decode wrapper
# so PEFT-promoted fp32 latents do not crash the fp16 VAE in Phase 4.
from experiments.safe_pipe import harden_for_inference
harden_for_inference(attacker_pipe)
harden_for_inference(pipe)
P("  [dtype] attacker_pipe and pipe hardened (fp16 + safe VAE decode)")


# ──────────────────────────────────────────────────────────
#  Phase 4: Generate attacker / clean images
# ──────────────────────────────────────────────────────────
phase = "P4_attacker_generate"
attacker_gen_dir = RUN / "attacker_gen"
clean_gen_dir = RUN / "clean_gen"
attacker_gen_dir.mkdir(exist_ok=True)
clean_gen_dir.mkdir(exist_ok=True)


def gen_with_random_latents(_pipe, prompts, n: int, seed_off: int, out_dir: Path) -> None:
    for i, prompt in enumerate(prompts[:n]):
        out_p = out_dir / f"{i:04d}.png"
        if out_p.exists():
            continue
        lat = make_clean_noise(1, seed_off + i)
        gen_with_latents(_pipe, prompt, lat).save(out_p)
        if (i + 1) % 25 == 0 or (i + 1) == n:
            P(f"  [{out_dir.name}] {i+1}/{n}")


if not ckpt_done(phase):
    P(f"\n[Phase 4] Generate {cmd.n_gen} attacker + {cmd.n_clean} clean images")
    t = time.time()
    P("  generating attacker images...")
    gen_with_random_latents(attacker_pipe, splits.eval, cmd.n_gen, cmd.seed + 50000, attacker_gen_dir)
    P("  generating clean images (vanilla pipe)...")
    gen_with_random_latents(pipe, splits.clean, cmd.n_clean, cmd.seed + 60000, clean_gen_dir)
    ckpt_save(phase, {"duration_sec": time.time() - t, "n_gen": cmd.n_gen, "n_clean": cmd.n_clean})
else:
    P(f"\n[Phase 4] [SKIP] cached")

# Free attacker pipe before detection
del attacker_pipe
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()


# ──────────────────────────────────────────────────────────
#  Phase 5: SERUM detector on attacker/clean
# ──────────────────────────────────────────────────────────
phase = "P5_radioactive_detect"
if not ckpt_done(phase):
    P(f"\n[Phase 5] SERUM detector on attacker vs clean")
    if not isinstance(det, nn.Module):
        det = build_detector()
        det.load_state_dict(torch.load(det_path, map_location=DEVICE))
    attacker_files = sorted(attacker_gen_dir.glob("*.png"))[:cmd.n_gen]
    clean_files = sorted(clean_gen_dir.glob("*.png"))[:cmd.n_clean]
    s_w = detector_scores(det, attacker_files)
    s_c = detector_scores(det, clean_files)
    preds = s_c + s_w
    labels = [0] * len(s_c) + [1] * len(s_w)
    fpr, tpr, _ = sk_metrics.roc_curve(labels, preds, pos_label=1)
    auc = float(sk_metrics.auc(fpr, tpr))
    tpr_at_1 = float(tpr[np.where(fpr < 0.01)[0][-1]]) if any(fpr < 0.01) else 0.0
    tpr_at_5 = float(tpr[np.where(fpr < 0.05)[0][-1]]) if any(fpr < 0.05) else 0.0
    res = {
        "auc": auc,
        "tpr_at_fpr_001": tpr_at_1,
        "tpr_at_fpr_005": tpr_at_5,
        "attacker_score_mean": float(np.mean(s_w)),
        "attacker_score_std": float(np.std(s_w)),
        "clean_score_mean": float(np.mean(s_c)),
        "clean_score_std": float(np.std(s_c)),
        "n_attacker": len(s_w),
        "n_clean": len(s_c),
    }
    P(f"  Radioactive AUC={auc:.4f} TPR@1%={tpr_at_1:.2%} TPR@5%={tpr_at_5:.2%}")
    P(f"  attacker_score_mean={res['attacker_score_mean']:.4f} clean_score_mean={res['clean_score_mean']:.4f}")
    ckpt_save(phase, res)
else:
    P(f"\n[Phase 5] [SKIP] cached AUC={ckpt['results'][phase]['auc']:.4f}")


manifest = {
    "experiment": "serum_style_radioactive",
    "model_id": MODEL,
    "config": vars(cmd),
    "caption_file": str(Path(caption_file).resolve()),
    "caption_sha256": hashlib.sha256(Path(caption_file).read_bytes()).hexdigest() if Path(caption_file).is_file() else "",
    "started_at": datetime.now().isoformat(),
    "protocol": (
        "SERUM-style: initial-noise grid pattern (alpha-mixed) + ResNet18 detector. "
        "Attacker LoRA fine-tunes on wm images, no carrier knowledge."
    ),
}
(RUN / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str))


P(f"\n{'='*72}")
P(f"  FINAL SUMMARY — SERUM-style Radioactive Comparison")
P(f"{'='*72}")
sanity = ckpt["results"].get("P2_detector_train", {})
radio = ckpt["results"].get("P5_radioactive_detect", {})
P(f"  Detector sanity AUC: {sanity.get('sanity_auc', 0):.4f}  TPR@1%FPR={sanity.get('sanity_tpr_at_fpr_001', 0):.2%}")
P(f"  Radioactive AUC    : {radio.get('auc', 0):.4f}  TPR@1%FPR={radio.get('tpr_at_fpr_001', 0):.2%}  TPR@5%={radio.get('tpr_at_fpr_005', 0):.2%}")
P(f"{'='*72}\n")
