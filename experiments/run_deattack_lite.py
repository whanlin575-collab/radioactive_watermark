"""DeAttack-lite: regeneration-style adaptive watermark removal.

Aligns with FineTune-WBench Section 5 Eq. (12):
    x' = R(D(x))
where D is a degradation operator (pixel-space noise, latent-space noise,
gaussian blur, JPEG quantization) and R is a restoration operator (VAE
auto-encoder with optional iterative refinement). This is the "lite"
version that can run fully offline using the local SD VAE; the IRNeXt /
SwinIR variants in the original paper are stronger but require downloading
~600 MB of restoration model weights, which we defer to a network-on
session.

For each dataset we run TWO regeneration strengths:
  - lite_pixel : pixel-noise σ=0.05 + JPEG75 + 2-round VAE re-encode
  - lite_latent: latent-noise σ=0.5 + 1-round VAE re-encode

Both are applied to (a) the WATERMARKED training set BEFORE LoRA fine-tune
(true DeAttack threat model: attacker scrubs the dataset, then trains) and
(b) the LoRA outputs AFTER fine-tune (post-hoc auditor scenario). We log
both routes and report TPR@1/TPR@5/AUC + null-calibrated detector ensemble.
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
os.environ.update({"TRANSFORMERS_VERBOSITY": "error", "PYTHONUNBUFFERED": "1",
                   "WANDB_DISABLED": "true"})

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
        raise RuntimeError(f"{image_dir} only has {len(files)} images")
    return [Image.open(p).convert("RGB").resize((512, 512), Image.LANCZOS)
            for p in files[:n]]


def save_imgs(imgs: List[Image.Image], folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for i, img in enumerate(imgs):
        img.save(folder / f"{i:04d}.png")


def make_prompts(caption_file: str, seed: int, n: int) -> List[str]:
    prompts = load_coco_captions(caption_file)
    rng = random.Random(seed)
    rng.shuffle(prompts)
    return [prompts[i % len(prompts)] for i in range(n)]


def find_model() -> str:
    env_val = os.environ.get("RADIO_MODEL_DIR")
    if env_val and os.path.isdir(env_val) and os.path.isdir(os.path.join(env_val, "vae")):
        return os.path.abspath(env_val)
    for n in ["stable-diffusion-v1-5-main", "stable-diffusion-v1-4", "stable-diffusion-2-1-base"]:
        p = os.path.join(PROJECT_ROOT, "model", n)
        if os.path.isdir(os.path.join(p, "vae")):
            return p
    return "runwayml/stable-diffusion-v1-5"


# Degradation primitives -----------------------------------------------------


def jpeg(images: List[Image.Image], quality: int) -> List[Image.Image]:
    out = []
    for img in images:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        out.append(Image.open(buf).convert("RGB").copy())
    return out


def pixel_noise(images: List[Image.Image], sigma: float, seed: int = 0) -> List[Image.Image]:
    rng = np.random.RandomState(seed)
    out = []
    for img in images:
        arr = np.asarray(img).astype(np.float32) / 255.0
        arr = np.clip(arr + rng.randn(*arr.shape).astype(np.float32) * sigma, 0, 1)
        out.append(Image.fromarray((arr * 255).astype(np.uint8)))
    return out


def gauss_blur(images: List[Image.Image], radius: float) -> List[Image.Image]:
    return [img.filter(ImageFilter.GaussianBlur(radius=radius)) for img in images]


def vae_recon(pipe, images: List[Image.Image], rounds: int = 1,
              latent_noise_sigma: float = 0.0) -> List[Image.Image]:
    """Regenerate images via VAE encode -> [optional latent noise] -> decode.
    rounds: number of encode/decode iterations.
    """
    tf = T.Compose([T.Resize(512), T.CenterCrop(512), T.ToTensor(),
                    T.Normalize([0.5]*3, [0.5]*3)])
    out = images
    for _ in range(rounds):
        new = []
        for img in out:
            x = tf(img).unsqueeze(0).to(pipe.vae.device, dtype=pipe.vae.dtype)
            with torch.no_grad():
                z = pipe.vae.encode(x).latent_dist.sample() * pipe.vae.config.scaling_factor
                if latent_noise_sigma > 0:
                    z = z + torch.randn_like(z) * latent_noise_sigma
                y = pipe.vae.decode(z / pipe.vae.config.scaling_factor).sample
            pix = ((y.squeeze().permute(1, 2, 0).float().cpu().numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
            new.append(Image.fromarray(pix))
        out = new
    return out


# DeAttack-lite policies -----------------------------------------------------


def deattack_lite_pixel(pipe, images: List[Image.Image], seed: int = 0) -> List[Image.Image]:
    """pixel-space degradation (noise + JPEG75) -> 2-round VAE recon."""
    x = pixel_noise(images, sigma=0.05, seed=seed)
    x = jpeg(x, quality=75)
    x = vae_recon(pipe, x, rounds=2, latent_noise_sigma=0.0)
    return x


def deattack_lite_latent(pipe, images: List[Image.Image], seed: int = 0) -> List[Image.Image]:
    """latent-space additive noise (σ=0.5) -> 1-round VAE recon."""
    return vae_recon(pipe, images, rounds=1, latent_noise_sigma=0.5)


def deattack_lite_combo(pipe, images: List[Image.Image], seed: int = 0) -> List[Image.Image]:
    """Strongest cheap combo: pixel noise + blur + JPEG -> latent noise -> VAE recon."""
    x = pixel_noise(images, sigma=0.03, seed=seed)
    x = gauss_blur(x, radius=1.0)
    x = jpeg(x, quality=70)
    x = vae_recon(pipe, x, rounds=2, latent_noise_sigma=0.3)
    return x


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--caption-file", required=True)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--beta", type=float, default=5.0)
    parser.add_argument("--radio-delta", type=float, default=6.0)
    parser.add_argument("--carrier-type", default="residual_multi_masked_sum")
    parser.add_argument("--n-carriers", type=int, default=4)
    parser.add_argument("--lora-epochs", type=int, default=LORA_EPOCHS)
    parser.add_argument("--routes", nargs="+",
                        default=["pretrain_pixel", "pretrain_latent",
                                 "pretrain_combo", "posthoc_combo"],
                        help="Which DeAttack routes to evaluate")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    work = Path(os.environ.get("RADIO_WORK_DIR", PROJECT_ROOT))
    run = work / "results" / "deattack_lite" / args.dataset_name / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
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

    model_dir = find_model()
    pipe = StableDiffusionPipeline.from_pretrained(model_dir, torch_dtype=torch.float16,
                                                    safety_checker=None).to(device)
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
        sco = SpectralCarrierOptimizer(n_power_iter=30, n_samples=80,
                                        seed=args.seed, t_low=20, t_high=500)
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
    save("watermark", {"n": len(wm_imgs)})

    deattack_map = {
        "lite_pixel": lambda imgs: deattack_lite_pixel(pipe, imgs, seed=args.seed),
        "lite_latent": lambda imgs: deattack_lite_latent(pipe, imgs, seed=args.seed),
        "lite_combo": lambda imgs: deattack_lite_combo(pipe, imgs, seed=args.seed),
    }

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

    def evaluate_lora(suspect, label: str, post_attack: Callable | None = None) -> Dict[str, Any]:
        ft_eval = LoRAFineTuner(RadioactiveConfig(
            model_id=model_dir, lora_rank=LORA_RANK, lora_alpha=LORA_RANK,
            lora_epochs=1, lora_batch_size=LORA_BATCH, lora_lr=LORA_LR,
            num_inference_steps=INFER_STEPS, output_dir=str(run / f"lora_{label}_eval"),
        ))
        gen = ft_eval.generate(suspect, eval_prompts, n_images=N_EVAL)
        if post_attack is not None:
            gen = post_attack(gen)
        metrics = full_detection(pipe.vae, gen, clean_eval, carrier, lcm.mu_clean,
                                  alpha=0.01, device=device).to_dict()
        pos = compute_watermark_scores(pipe.vae, gen, carrier, lcm.mu_clean, device=device)
        neg = compute_watermark_scores(pipe.vae, clean_eval, carrier, lcm.mu_clean, device=device)
        np.save(run / f"scores_{label}_pos.npy", np.asarray(pos, dtype=np.float32))
        np.save(run / f"scores_{label}_neg.npy", np.asarray(neg, dtype=np.float32))
        metrics["detectors"] = ensemble_metrics(pos, neg)
        metrics["pos_scores_file"] = f"scores_{label}_pos.npy"
        metrics["neg_scores_file"] = f"scores_{label}_neg.npy"
        return metrics

    # Route 1: PRE-train DeAttack on watermarked dataset, then LoRA fine-tune
    for variant in ["lite_pixel", "lite_latent", "lite_combo"]:
        route = f"pretrain_{variant.replace('lite_', '')}"
        if route not in args.routes:
            continue
        P(f"\n[route={route}] degrading wm_imgs with {variant} then LoRA fine-tune")
        scrubbed = deattack_map[variant](wm_imgs)
        save_imgs(scrubbed, run / f"wm_scrubbed_{variant}")
        cfg = RadioactiveConfig(
            model_id=model_dir, lora_rank=LORA_RANK, lora_alpha=LORA_RANK,
            lora_epochs=args.lora_epochs, lora_batch_size=LORA_BATCH, lora_lr=LORA_LR,
            num_inference_steps=INFER_STEPS, output_dir=str(run / f"lora_{route}"),
            radio_delta=args.radio_delta, radio_warmup_frac=0.2,
        )
        ft = LoRAFineTuner(cfg)
        suspect = ft.finetune(clone_pipe(), images=scrubbed, prompts=train_prompts,
                                carrier_flat=carrier.astype(np.float32))
        metrics = evaluate_lora(suspect, route, post_attack=None)
        del suspect
        safe_gc()
        P(f"  result {route}: AUC={metrics['auc']:.4f} TPR@1={metrics['tpr_at_fpr_001']:.2%} "
          f"TPR@5={metrics['tpr_at_fpr_005']:.2%}")
        save(route, metrics)

    # Route 2: standard LoRA fine-tune (no scrubbing), then DeAttack POST-hoc on outputs
    if "posthoc_combo" in args.routes:
        P("\n[route=posthoc_combo] standard LoRA + post-hoc DeAttack on outputs")
        cfg = RadioactiveConfig(
            model_id=model_dir, lora_rank=LORA_RANK, lora_alpha=LORA_RANK,
            lora_epochs=args.lora_epochs, lora_batch_size=LORA_BATCH, lora_lr=LORA_LR,
            num_inference_steps=INFER_STEPS, output_dir=str(run / "lora_posthoc_combo"),
            radio_delta=args.radio_delta, radio_warmup_frac=0.2,
        )
        ft = LoRAFineTuner(cfg)
        suspect = ft.finetune(clone_pipe(), images=wm_imgs, prompts=train_prompts,
                                carrier_flat=carrier.astype(np.float32))
        for variant in ["lite_pixel", "lite_latent", "lite_combo"]:
            label = f"posthoc_{variant.replace('lite_', '')}"
            metrics = evaluate_lora(suspect, label,
                                     post_attack=deattack_map[variant])
            P(f"  result {label}: AUC={metrics['auc']:.4f} TPR@1={metrics['tpr_at_fpr_001']:.2%} "
              f"TPR@5={metrics['tpr_at_fpr_005']:.2%}")
            save(label, metrics)
        del suspect
        safe_gc()

    P("[DONE] DeAttack-lite evaluation")


if __name__ == "__main__":
    main()
