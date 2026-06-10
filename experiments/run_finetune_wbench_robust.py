"""Attack-aware FineTune-WBench protocol.

Standard FineTune-WBench trains one LoRA per attack (single attack only),
which is unrealistic and wastes capacity. We instead train ONE robust LoRA
per dataset that sees a mixture of attack-augmented watermarked images,
then evaluate on each individual attack. This mirrors WAVES adversarial
training in spirit, and is the first-principles fix for CelebA blur5
(carrier high-frequency components are erased by 5px Gaussian blur).

Augmentation policy:
  * keep_clean_prob: probability of using un-attacked watermarked image
  * remaining mass split uniformly across blur5/noise005/jpeg50/vae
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
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(os.environ.get("RADIO_WORK_DIR", PROJECT_ROOT))
os.environ.update({"TRANSFORMERS_VERBOSITY": "error", "PYTHONUNBUFFERED": "1", "WANDB_DISABLED": "true"})

if __name__ != "__main__":
    raise SystemExit(0)
from multiprocessing import freeze_support; freeze_support()

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image, ImageFilter

from protocol_alignment import load_coco_captions

N_TRAIN = 200
N_EVAL = 50
N_CLEAN = 50
LORA_RANK = 16
LORA_LR = 5e-5
LORA_BATCH = 8
LORA_EPOCHS = 60
INFER_STEPS = 50
GUIDANCE = 7.5
GEN_BATCH = 8


def P(msg: str) -> None:
    print(msg, flush=True)


def safe_gc() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_images(image_dir: str, n: int) -> List[Image.Image]:
    files = sorted([p for p in Path(image_dir).iterdir()
                    if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}])
    if len(files) < n:
        raise RuntimeError(f"{image_dir} has {len(files)} images, need {n}")
    return [Image.open(p).convert("RGB").resize((512, 512), Image.LANCZOS) for p in files[:n]]


def save_imgs(imgs: List[Image.Image], folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for i, img in enumerate(imgs):
        img.save(folder / f"{i:04d}.png")


def make_prompts(caption_file: str, seed: int, n: int) -> List[str]:
    prompts = load_coco_captions(caption_file)
    rng = random.Random(seed)
    rng.shuffle(prompts)
    return [prompts[i % len(prompts)] for i in range(n)]


def _find_model() -> str:
    env_val = os.environ.get("RADIO_MODEL_DIR")
    if env_val and os.path.isdir(env_val) and os.path.isdir(os.path.join(env_val, "vae")):
        return os.path.abspath(env_val)
    for n in ["stable-diffusion-v1-5-main", "stable-diffusion-v1-4", "stable-diffusion-2-1-base"]:
        p = os.path.join(PROJECT_ROOT, "model", n)
        if os.path.isdir(os.path.join(p, "vae")):
            return p
    return "runwayml/stable-diffusion-v1-5"


def jpeg_attack(images: List[Image.Image], quality: int) -> List[Image.Image]:
    out = []
    for img in images:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        out.append(Image.open(buf).convert("RGB").copy())
    return out


def noise_attack(images: List[Image.Image], sigma: float) -> List[Image.Image]:
    rng = np.random.RandomState(123)
    out = []
    for img in images:
        arr = np.array(img).astype(np.float32) / 255.0
        arr = np.clip(arr + rng.randn(*arr.shape).astype(np.float32) * sigma, 0, 1)
        out.append(Image.fromarray((arr * 255).astype(np.uint8)))
    return out


def blur_attack(images: List[Image.Image], radius: float) -> List[Image.Image]:
    return [img.filter(ImageFilter.GaussianBlur(radius=radius)) for img in images]


def build_vae_recon(pipe, rounds: int = 1) -> Callable[[List[Image.Image]], List[Image.Image]]:
    tf = T.Compose([T.Resize(512), T.CenterCrop(512), T.ToTensor(), T.Normalize([0.5]*3, [0.5]*3)])

    def once(imgs: List[Image.Image]) -> List[Image.Image]:
        out = []
        for img in imgs:
            x = tf(img).unsqueeze(0).to(pipe.vae.device, dtype=pipe.vae.dtype)
            with torch.no_grad():
                z = pipe.vae.encode(x).latent_dist.sample() * pipe.vae.config.scaling_factor
                y = pipe.vae.decode(z / pipe.vae.config.scaling_factor).sample
            pix = ((y.squeeze().permute(1, 2, 0).float().cpu().numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
            out.append(Image.fromarray(pix))
        return out

    def attack(imgs: List[Image.Image]) -> List[Image.Image]:
        out = imgs
        for _ in range(rounds):
            out = once(out)
        return out

    return attack


def attack_augment(
    wm_imgs: List[Image.Image],
    pipe,
    keep_clean_prob: float = 0.4,
    seed: int = 2025,
) -> List[Image.Image]:
    """Sample a per-image attack and return augmented training set.

    Each image keeps clean with prob keep_clean_prob, otherwise samples one of:
      blur5, noise005, jpeg50, vae (single round)
    Each attack is applied to a single image individually (not batch) to make
    the training distribution include all attack flavors at proportional rates.
    """
    rng = random.Random(seed)
    options = ["blur5", "noise005", "jpeg50", "vae"]
    augmented: List[Image.Image] = []
    vae_attack = build_vae_recon(pipe, 1)
    for i, img in enumerate(wm_imgs):
        if rng.random() < keep_clean_prob:
            augmented.append(img)
            continue
        choice = rng.choice(options)
        if choice == "blur5":
            augmented.append(img.filter(ImageFilter.GaussianBlur(radius=5.0)))
        elif choice == "noise005":
            arr = np.array(img).astype(np.float32) / 255.0
            arr = np.clip(arr + np.random.RandomState(seed + i).randn(*arr.shape).astype(np.float32) * 0.05, 0, 1)
            augmented.append(Image.fromarray((arr * 255).astype(np.uint8)))
        elif choice == "jpeg50":
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=50)
            buf.seek(0)
            augmented.append(Image.open(buf).convert("RGB").copy())
        elif choice == "vae":
            augmented.extend(vae_attack([img]))
    return augmented


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--caption-file", required=True)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--beta", type=float, default=5.0)
    parser.add_argument("--radio-delta", type=float, default=6.0)
    parser.add_argument("--carrier-type", default="residual_multi_masked_sum",
                        choices=["spectral", "residual_masked_spectral", "multi_spectral_sum",
                                 "multi_masked_sum", "residual_multi_masked_sum"])
    parser.add_argument("--n-carriers", type=int, default=4)
    parser.add_argument("--keep-clean-prob", type=float, default=0.4)
    parser.add_argument("--lora-epochs", type=int, default=LORA_EPOCHS)
    parser.add_argument("--attacks", nargs="*",
                        default=["jpeg50", "jpeg75", "noise002", "noise005",
                                 "blur2", "blur5", "vae", "vae2x"])
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    work = Path(os.environ.get("RADIO_WORK_DIR", PROJECT_ROOT))
    run = work / "results" / "finetune_wbench_robust" / args.dataset_name / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run.mkdir(parents=True, exist_ok=True)
    ckpt_path = run / "checkpoint.json"
    ckpt: Dict[str, Any] = {"phases": {}, "results": {}, "params": vars(args)}

    def save(phase: str, payload: Dict[str, Any]) -> None:
        ckpt["phases"][phase] = datetime.now().isoformat()
        ckpt["results"][phase] = payload
        ckpt_path.write_text(json.dumps(ckpt, indent=2, default=str))

    from diffusers import DDIMScheduler, StableDiffusionPipeline
    from radioactive.config import RadioactiveConfig
    from radioactive.core.latent_carrier import LatentCarrierManager, encode_images_batch
    from radioactive.core.radioactivity_detector import full_detection, compute_watermark_scores
    from radioactive.core.semantic_injector import SemanticRadioactiveInjector
    from radioactive.core.spectral_carrier import SpectralCarrierOptimizer
    from radioactive.train.finetune import LoRAFineTuner
    from experiments.carrier_protocol import build_protocol_carrier
    from experiments.detector_ensemble import ensemble_metrics

    model_dir = _find_model()
    pipe = StableDiffusionPipeline.from_pretrained(
        model_dir, torch_dtype=torch.float16, safety_checker=None,
    ).to(device)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)

    prompts = make_prompts(args.caption_file, args.seed, 1000)
    train_prompts = prompts[:N_TRAIN]
    eval_prompts = prompts[300:300 + N_EVAL]
    clean_prompts = prompts[400:400 + N_CLEAN]
    carrier_prompts = prompts[500:760]

    base_imgs = load_images(args.image_dir, N_TRAIN)
    clean_eval = []
    for s in range(0, N_CLEAN, GEN_BATCH):
        e = min(s + GEN_BATCH, N_CLEAN)
        gs = [torch.Generator("cpu").manual_seed(args.seed + 90000 + i) for i in range(s, e)]
        clean_eval.extend(pipe(clean_prompts[s:e], num_inference_steps=INFER_STEPS,
                                guidance_scale=GUIDANCE, generator=gs).images)

    if args.carrier_type == "spectral" and args.n_carriers == 1:
        sco = SpectralCarrierOptimizer(n_power_iter=30, n_samples=80, seed=args.seed,
                                        t_low=20, t_high=500)
        carrier, carrier_stats = sco.compute_optimal_carrier(pipe, carrier_prompts,
                                                              device=device, n_carriers=1)
        carrier = carrier[0]
    else:
        carrier, carrier_stats = build_protocol_carrier(
            pipe, carrier_prompts, base_imgs, device=device,
            carrier_type=args.carrier_type, n_carriers=args.n_carriers, seed=args.seed,
        )
    np.savez_compressed(run / "spectral_carrier.npz", v=carrier, carrier_type=args.carrier_type)
    (run / "carrier_stats.json").write_text(json.dumps(carrier_stats, indent=2, default=str))
    cl_lat = encode_images_batch(pipe.vae, clean_eval, device, batch_size=16)
    lcm = LatentCarrierManager()
    lcm.calibrate_clean(cl_lat)

    injector = SemanticRadioactiveInjector(beta=args.beta, key_seed=args.seed)
    wm_imgs = injector.watermark_images_with_carrier(
        pipe.vae, base_imgs, carrier, beta=args.beta, residual_preserve=True,
    )
    save_imgs(wm_imgs, run / "wm_clean")

    # Attack-augment training set ONCE (before LoRA training)
    P(f"[robust-train] attack-augmenting {N_TRAIN} images "
      f"(keep_clean_prob={args.keep_clean_prob})")
    aug_imgs = attack_augment(wm_imgs, pipe, args.keep_clean_prob, seed=args.seed)
    save_imgs(aug_imgs, run / "wm_robust_train")
    save("augmentation", {"keep_clean_prob": args.keep_clean_prob,
                           "n_total": len(aug_imgs)})

    # Train ONE robust LoRA on attack-augmented data
    cfg = RadioactiveConfig(
        model_id=model_dir,
        lora_rank=LORA_RANK, lora_alpha=LORA_RANK,
        lora_epochs=args.lora_epochs, lora_batch_size=LORA_BATCH, lora_lr=LORA_LR,
        num_inference_steps=INFER_STEPS, output_dir=str(run / "lora_robust"),
        radio_delta=args.radio_delta, radio_warmup_frac=0.2,
    )

    def clone_pipe():
        src = pipe.unet._orig_mod if hasattr(pipe.unet, "_orig_mod") else pipe.unet
        p = StableDiffusionPipeline(
            vae=pipe.vae, text_encoder=pipe.text_encoder, tokenizer=pipe.tokenizer,
            unet=copy.deepcopy(src), scheduler=DDIMScheduler.from_config(pipe.scheduler.config),
            safety_checker=None, feature_extractor=None,
        )
        p.set_progress_bar_config(disable=True)
        return p

    ft = LoRAFineTuner(cfg)
    P(f"[robust-train] LoRA fine-tune {args.lora_epochs} epochs on robust set")
    suspect = ft.finetune(clone_pipe(), images=aug_imgs, prompts=train_prompts,
                           carrier_flat=carrier.astype(np.float32))

    # Evaluate on each individual attack: regenerate after LoRA, score outputs
    attack_map = {
        "jpeg50": lambda xs: jpeg_attack(xs, 50),
        "jpeg75": lambda xs: jpeg_attack(xs, 75),
        "noise002": lambda xs: noise_attack(xs, 0.02),
        "noise005": lambda xs: noise_attack(xs, 0.05),
        "blur2": lambda xs: blur_attack(xs, 2.0),
        "blur5": lambda xs: blur_attack(xs, 5.0),
        "vae": build_vae_recon(pipe, 1),
        "vae2x": build_vae_recon(pipe, 2),
    }

    # generate suspect outputs once
    gen = ft.generate(suspect, eval_prompts, n_images=N_EVAL)
    save_imgs(gen, run / "suspect_gen")
    del suspect
    safe_gc()

    # Optional: also score outputs that were attacked AFTER generation
    # (this matches the auditor scenario: attacker may post-process generated images)
    for attack_name in args.attacks:
        # attack post-generation outputs
        if attack_name in {"vae", "vae2x"}:
            atk = attack_map[attack_name]
            gen_atk = atk(gen)
        else:
            gen_atk = attack_map[attack_name](gen)
        metrics = full_detection(pipe.vae, gen_atk, clean_eval, carrier, lcm.mu_clean,
                                  alpha=0.01, device=device).to_dict()
        pos_scores = compute_watermark_scores(pipe.vae, gen_atk, carrier, lcm.mu_clean, device=device)
        neg_scores = compute_watermark_scores(pipe.vae, clean_eval, carrier, lcm.mu_clean, device=device)
        np.save(run / f"scores_{attack_name}_pos.npy", np.asarray(pos_scores, dtype=np.float32))
        np.save(run / f"scores_{attack_name}_neg.npy", np.asarray(neg_scores, dtype=np.float32))
        metrics["detectors"] = ensemble_metrics(pos_scores, neg_scores)
        metrics["pos_scores_file"] = f"scores_{attack_name}_pos.npy"
        metrics["neg_scores_file"] = f"scores_{attack_name}_neg.npy"
        P(f"  result {attack_name}: AUC={metrics['auc']:.4f} TPR@1={metrics['tpr_at_fpr_001']:.2%} "
          f"TPR@5={metrics['tpr_at_fpr_005']:.2%}")
        save(attack_name, metrics)

    P("[DONE] Attack-aware FineTune-WBench robust protocol")


if __name__ == "__main__":
    main()
