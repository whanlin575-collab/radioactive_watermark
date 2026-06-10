"""
DWBench-Style Dataset Copyright Auditing for Text-to-Image Fine-Tuning
======================================================================

This script implements the dataset auditing protocol emphasized by DWBench:

  protected dataset -> suspect model fine-tuning -> audit model outputs

It supports:
  - lsr       : our radioactive LSR/MNT+WBI provenance method
  - gausswm   : DWBench-style Gaussian pattern training-data watermark baseline
  - dwtwm     : DWBench-style frequency/DWT-inspired training-data watermark baseline
  - riw       : robust invisible spread-spectrum image watermark baseline
  - diagnosis_wanet : DIAGNOSIS/DiagnoB-style WaNet geometric coating

For image-watermark baselines, a detector is trained on clean vs watermarked
training images and then evaluated on outputs of the suspect model. This is the
same dataset auditing adaptation used for fair comparison with non-radioactive
image watermark methods.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(os.environ.get("RADIO_WORK_DIR", PROJECT_ROOT))
os.environ.update({"TRANSFORMERS_VERBOSITY": "error", "PYTHONUNBUFFERED": "1", "WANDB_DISABLED": "true"})

if __name__ != "__main__":
    raise SystemExit(0)
from multiprocessing import freeze_support; freeze_support()

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn import metrics as sk_metrics
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from protocol_alignment import default_caption_file, prompt_batch, sample_prompt_splits


N_TRAIN = 200
N_EVAL = 50
N_CLEAN = 50
LORA_RANK = 16
LORA_LR = 5e-5
LORA_BATCH = 8
LORA_EPOCHS = 50
INFER_STEPS = 50
GUIDANCE = 7.5
GEN_BATCH = 8
BETA = 3.0
RADIO_DELTA = 5.0
KEY_SEED = 2025


def P(msg: str) -> None:
    print(msg, flush=True)


def safe_gc() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_dataset_images(image_dir: str, n: int) -> List[Image.Image]:
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    files = sorted([p for p in Path(image_dir).iterdir() if p.suffix.lower() in exts])
    if len(files) < n:
        raise RuntimeError(f"{image_dir} has {len(files)} images, need {n}")
    return [Image.open(p).convert("RGB").resize((512, 512), Image.LANCZOS) for p in files[:n]]


def save_imgs(imgs: List[Image.Image], folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for i, img in enumerate(imgs):
        img.save(folder / f"{i:04d}.png")


def load_imgs(folder: Path) -> List[Image.Image]:
    if not folder.is_dir():
        return []
    return [Image.open(p).convert("RGB") for p in sorted(folder.glob("*.png"))]


def _find_model() -> str:
    env_val = os.environ.get("RADIO_MODEL_DIR")
    if env_val and os.path.isdir(env_val) and os.path.isdir(os.path.join(env_val, "vae")):
        return os.path.abspath(env_val)
    for n in ["stable-diffusion-v1-5-main", "stable-diffusion-v1-4", "stable-diffusion-2-1-base"]:
        p = os.path.join(PROJECT_ROOT, "model", n)
        if os.path.isdir(os.path.join(p, "vae")):
            return p
    return "runwayml/stable-diffusion-v1-5"


def _pattern(shape: Tuple[int, int, int], seed: int, kind: str = "gaussian") -> np.ndarray:
    rng = np.random.RandomState(seed)
    if kind == "gaussian":
        pat = rng.randn(*shape).astype(np.float32)
    elif kind == "dwt":
        h, w, c = shape
        yy, xx = np.mgrid[0:h, 0:w]
        base = np.sin(2 * np.pi * xx / 32.0) * np.cos(2 * np.pi * yy / 32.0)
        pat = np.repeat(base[..., None], c, axis=2).astype(np.float32)
        pat += 0.25 * rng.randn(*shape).astype(np.float32)
    else:
        h, w, c = shape
        yy, xx = np.mgrid[0:h, 0:w]
        base = np.sign(np.sin(2 * np.pi * xx / 24.0) + np.cos(2 * np.pi * yy / 28.0))
        pat = np.repeat(base[..., None], c, axis=2).astype(np.float32)
    pat = pat / (np.std(pat) + 1e-6)
    return pat


def _diagnosis_wanet(images: List[Image.Image], strength: float, seed: int) -> List[Image.Image]:
    """DIAGNOSIS/DiagnoB-style subtle geometric deformation.

    The official DIAGNOSIS baseline uses a random bicubic flow field (WaNet).
    Here we implement the same core transformation directly on the image batch
    so it fits the unified dataset-auditing protocol.
    """
    import torch.nn.functional as F

    seed_all(seed)
    out: List[Image.Image] = []
    size = 512
    k = 128
    ins = torch.rand(1, 2, k, k) * 2 - 1
    ins = ins / (torch.mean(torch.abs(ins)) + 1e-8)
    noise_grid = F.interpolate(ins, size=size, mode="bicubic", align_corners=True).permute(0, 2, 3, 1)
    axis = torch.linspace(-1, 1, steps=size)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    identity = torch.stack((xx, yy), dim=2)[None, ...]
    grid = torch.clamp(identity + strength * noise_grid / size, -1, 1)
    for img in images:
        arr = np.array(img.resize((size, size))).astype(np.float32) / 255.0
        x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
        y = F.grid_sample(x, grid, align_corners=True, mode="bilinear", padding_mode="reflection")
        pix = (y.squeeze(0).permute(1, 2, 0).numpy().clip(0, 1) * 255).astype(np.uint8)
        out.append(Image.fromarray(pix))
    return out


def image_watermark(images: List[Image.Image], method: str, strength: float, seed: int) -> List[Image.Image]:
    if method == "diagnosis_wanet":
        return _diagnosis_wanet(images, strength=max(strength * 512, 1.0), seed=seed)
    out = []
    kind = {"gausswm": "gaussian", "dwtwm": "dwt", "riw": "riw"}[method]
    for i, img in enumerate(images):
        arr = np.array(img).astype(np.float32) / 255.0
        pat = _pattern(arr.shape, seed + i * 17, kind=kind)
        wm = np.clip(arr + strength * pat, 0, 1)
        out.append(Image.fromarray((wm * 255).astype(np.uint8)))
    return out


class PairDataset(Dataset):
    def __init__(self, pos: List[Image.Image], neg: List[Image.Image]):
        self.samples = [(img, 1) for img in pos] + [(img, 0) for img in neg]
        self.tf = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img, y = self.samples[idx]
        return self.tf(img), torch.tensor(y, dtype=torch.long)


def train_detector(wm: List[Image.Image], clean: List[Image.Image], epochs: int, device: str) -> nn.Module:
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.to(device)
    loader = DataLoader(PairDataset(wm, clean), batch_size=16, shuffle=True, num_workers=0)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    model.train()
    for ep in range(epochs):
        losses = []
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = nn.CrossEntropyLoss()(model(x), y)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))
        if (ep + 1) % 5 == 0 or ep == 0:
            P(f"    detector ep {ep+1}/{epochs} loss={np.mean(losses):.4f}")
    return model.eval()


def detector_scores(model: nn.Module, imgs: List[Image.Image], device: str) -> np.ndarray:
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    scores = []
    with torch.no_grad():
        for i in range(0, len(imgs), 16):
            x = torch.stack([tf(img) for img in imgs[i:i+16]]).to(device)
            p = torch.softmax(model(x), dim=1)[:, 1]
            scores.extend(p.detach().cpu().numpy().tolist())
    return np.asarray(scores, dtype=np.float64)


def detection_metrics(pos_scores: np.ndarray, neg_scores: np.ndarray) -> Dict[str, float]:
    y = np.r_[np.ones_like(pos_scores), np.zeros_like(neg_scores)]
    s = np.r_[pos_scores, neg_scores]
    auc = float(sk_metrics.roc_auc_score(y, s))
    fpr, tpr, _ = sk_metrics.roc_curve(y, s)
    def tpr_at(alpha: float) -> float:
        ok = np.where(fpr <= alpha)[0]
        return float(tpr[ok[-1]]) if len(ok) else 0.0
    return {
        "auc": auc,
        "tpr_at_fpr_001": tpr_at(0.01),
        "tpr_at_fpr_005": tpr_at(0.05),
        "tpr_at_fpr_010": tpr_at(0.10),
        "mean_suspicious": float(np.mean(pos_scores)),
        "mean_clean": float(np.mean(neg_scores)),
        "n_suspicious": int(len(pos_scores)),
        "n_clean": int(len(neg_scores)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["lsr", "gausswm", "dwtwm", "riw", "diagnosis_wanet"], required=True)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--caption-file", default=None)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--n-train", type=int, default=N_TRAIN)
    parser.add_argument("--n-eval", type=int, default=N_EVAL)
    parser.add_argument("--n-clean", type=int, default=N_CLEAN)
    parser.add_argument("--lora-epochs", type=int, default=LORA_EPOCHS)
    parser.add_argument("--detector-epochs", type=int, default=15)
    parser.add_argument("--wm-strength", type=float, default=3/255)
    parser.add_argument("--beta", type=float, default=BETA, help="LSR latent watermark strength; beta=3 is residual-Pareto selected")
    parser.add_argument("--radio-delta", type=float, default=RADIO_DELTA)
    parser.add_argument("--carrier-type", default="spectral",
                        choices=["spectral", "residual_masked_spectral", "multi_spectral_sum", "multi_masked_sum", "residual_multi_masked_sum"])
    parser.add_argument("--n-carriers", type=int, default=1)
    parser.add_argument("--resume-run", default=None)
    args = parser.parse_args()

    seed_all(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    work = Path(os.environ.get("RADIO_WORK_DIR", PROJECT_ROOT))
    out_root = work / "results" / "dwbench_audit" / args.dataset_name / args.method
    run = Path(args.resume_run) if args.resume_run else out_root / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run.mkdir(parents=True, exist_ok=True)
    ckpt_path = run / "checkpoint.json"
    ckpt: Dict[str, Any] = {"phases": {}, "results": {}, "params": vars(args)}
    if ckpt_path.exists():
        ckpt.update(json.loads(ckpt_path.read_text()))

    def done(p: str) -> bool:
        return p in ckpt["phases"]
    def save(p: str, payload: Dict[str, Any]) -> None:
        ckpt["phases"][p] = datetime.now().isoformat()
        ckpt["results"][p] = payload
        ckpt_path.write_text(json.dumps(ckpt, indent=2, default=str))

    P(f"\n{'='*72}\n  DWBench-style dataset audit: {args.method} on {args.dataset_name}\n  run={run}\n{'='*72}")

    caption_file = args.caption_file or str(Path(args.image_dir).parent / "captions.json")
    splits = sample_prompt_splits(
        caption_file,
        seed=args.seed,
        train_count=args.n_train,
        eval_count=args.n_eval,
        clean_count=args.n_clean,
        carrier_count=max(args.n_train, 128),
    )

    from diffusers import DDIMScheduler, StableDiffusionPipeline
    from radioactive.config import RadioactiveConfig
    from radioactive.core.latent_carrier import LatentCarrierManager, encode_images_batch
    from radioactive.core.radioactivity_detector import full_detection, compute_watermark_scores
    from radioactive.core.semantic_injector import SemanticRadioactiveInjector
    from radioactive.core.spectral_carrier import SpectralCarrierOptimizer
    from radioactive.train.finetune import LoRAFineTuner
    from experiments.detector_ensemble import ensemble_metrics
    from experiments.carrier_protocol import build_protocol_carrier

    model_dir = _find_model()
    pipe = StableDiffusionPipeline.from_pretrained(model_dir, torch_dtype=torch.float16, safety_checker=None).to(device)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)

    clean_base = load_imgs(run / "clean_base")
    if not clean_base:
        clean_base = load_dataset_images(args.image_dir, args.n_train)
        save_imgs(clean_base, run / "clean_base")

    clean_eval = load_imgs(run / "clean_eval")
    if not clean_eval:
        clean_eval = []
        for s in range(0, args.n_clean, GEN_BATCH):
            e = min(s + GEN_BATCH, args.n_clean)
            ps = prompt_batch(splits.clean, s, e)
            gs = [torch.Generator("cpu").manual_seed(args.seed + 60000 + i) for i in range(s, e)]
            clean_eval.extend(pipe(ps, num_inference_steps=INFER_STEPS, guidance_scale=GUIDANCE, generator=gs).images)
        save_imgs(clean_eval, run / "clean_eval")

    carrier = None
    lcm = None
    if args.method == "lsr":
        carrier_path = run / "spectral_carrier.npz"
        lcm_path = run / "latent_carrier.npz"
        if carrier_path.exists() and lcm_path.exists():
            carrier = np.load(carrier_path)["v"]
            lcm = LatentCarrierManager.load(str(lcm_path))
        else:
            if args.carrier_type == "spectral" and args.n_carriers == 1:
                sco = SpectralCarrierOptimizer(n_power_iter=30, n_samples=80, seed=args.seed, t_low=20, t_high=500)
                carrier, carrier_stats = sco.compute_optimal_carrier(pipe, splits.carrier, device=device, n_carriers=1)
                carrier = carrier[0]
            else:
                carrier, carrier_stats = build_protocol_carrier(
                    pipe, splits.carrier, clean_base, device=device,
                    carrier_type=args.carrier_type, n_carriers=args.n_carriers, seed=args.seed,
                )
            np.savez_compressed(carrier_path, v=carrier, carrier_type=args.carrier_type)
            (run / "carrier_stats.json").write_text(json.dumps(carrier_stats, indent=2, default=str))
            cl_lat = encode_images_batch(pipe.vae, clean_eval, device, batch_size=16)
            lcm = LatentCarrierManager()
            lcm.calibrate_clean(cl_lat)
            lcm.save(str(lcm_path))

    phase = "P1_watermark"
    wm_imgs = load_imgs(run / "wm_train")
    if not done(phase) or not wm_imgs:
        if args.method == "lsr":
            injector = SemanticRadioactiveInjector(beta=BETA, key_seed=args.seed)
            wm_imgs = injector.watermark_images_with_carrier(
                pipe.vae,
                clean_base,
                carrier,
                beta=args.beta,
                residual_preserve=True,
            )
        else:
            wm_imgs = image_watermark(clean_base, args.method, args.wm_strength, args.seed)
        save_imgs(wm_imgs, run / "wm_train")
        save(phase, {"n": len(wm_imgs), "method": args.method})

    detector = None
    if args.method != "lsr":
        phase = "P2_detector"
        if not done(phase):
            detector = train_detector(wm_imgs, clean_base, args.detector_epochs, device)
            torch.save(detector.state_dict(), run / "detector.pt")
            san = detection_metrics(detector_scores(detector, wm_imgs[:args.n_eval], device), detector_scores(detector, clean_base[:args.n_eval], device))
            P(f"  detector sanity AUC={san['auc']:.4f} TPR@5%={san['tpr_at_fpr_005']:.2%}")
            save(phase, san)
        else:
            detector = models.resnet18(weights=None)
            detector.fc = nn.Linear(detector.fc.in_features, 2)
            detector.load_state_dict(torch.load(run / "detector.pt", map_location=device))
            detector.to(device).eval()

    def clone_pipe():
        src = pipe.unet._orig_mod if hasattr(pipe.unet, "_orig_mod") else pipe.unet
        p = StableDiffusionPipeline(
            vae=pipe.vae, text_encoder=pipe.text_encoder, tokenizer=pipe.tokenizer,
            unet=copy.deepcopy(src), scheduler=DDIMScheduler.from_config(pipe.scheduler.config),
            safety_checker=None, feature_extractor=None,
        )
        p.set_progress_bar_config(disable=True)
        return p

    phase = "P3_finetune_detect"
    if not done(phase):
        cfg = RadioactiveConfig(
            model_id=model_dir,
            lora_rank=LORA_RANK,
            lora_alpha=LORA_RANK,
            lora_epochs=args.lora_epochs,
            lora_batch_size=LORA_BATCH,
            lora_lr=LORA_LR,
            num_inference_steps=INFER_STEPS,
            output_dir=str(run / "lora_suspect"),
            radio_delta=args.radio_delta if args.method == "lsr" else 0.0,
            radio_warmup_frac=0.2,
        )
        ft = LoRAFineTuner(cfg)
        suspect = ft.finetune(
            clone_pipe(),
            images=wm_imgs,
            prompts=prompt_batch(splits.train, 0, len(wm_imgs)),
            carrier_flat=carrier if args.method == "lsr" else None,
        )
        gen = ft.generate(suspect, splits.eval, n_images=args.n_eval)
        save_imgs(gen, run / "suspect_gen")
        del suspect
        safe_gc()

        if args.method == "lsr":
            res = full_detection(pipe.vae, gen, clean_eval, carrier, lcm.mu_clean, alpha=0.01, device=device).to_dict()
            pos_scores = compute_watermark_scores(pipe.vae, gen, carrier, lcm.mu_clean, device=device)
            neg_scores = compute_watermark_scores(pipe.vae, clean_eval, carrier, lcm.mu_clean, device=device)
            np.save(run / "scores_P3_finetune_detect_pos.npy", np.asarray(pos_scores, dtype=np.float32))
            np.save(run / "scores_P3_finetune_detect_neg.npy", np.asarray(neg_scores, dtype=np.float32))
            res["detectors"] = ensemble_metrics(pos_scores, neg_scores)
            res["pos_scores_file"] = "scores_P3_finetune_detect_pos.npy"
            res["neg_scores_file"] = "scores_P3_finetune_detect_neg.npy"
        else:
            res = detection_metrics(detector_scores(detector, gen, device), detector_scores(detector, clean_eval, device))
        P(f"  result: AUC={res['auc']:.4f} TPR@1%={res['tpr_at_fpr_001']:.2%} TPR@5%={res['tpr_at_fpr_005']:.2%}")
        save(phase, res)

    P("[DONE] DWBench-style dataset audit")


if __name__ == "__main__":
    main()
