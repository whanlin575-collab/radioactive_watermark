#!/usr/bin/env python3
"""
DRAW Benchmark — Distribution-Entangled Radioactive Watermarking
=================================================================

Experiment suite aligned with SOTA protocols (HMark/BitMark/Meintz/Sablayrolles):

  P0  Setup & baseline generation                   (all papers)
  P1  Distribution shaping (DRAW injection + PSNR)  (quality eval)
  P2  LoRA fine-tuning on shaped data               (standard training)
  P3  Detection (aggregate + per-image AUC/TPR)     (Meintz/BitMark/HMark)
  P4  Multi-generation decay + half-life            (Meintz Fig.3)
  P5  Attack robustness (JPEG/noise/resize/crop)    (HMark Tab.2, BitMark)
  P6  Cross-operator robustness (r4/8/16/64+FullFT) (Meintz Tab.1, KEY)
  P7  False positive rate (20 clean trials)         (Sablayrolles/Meintz)
  P8  Multi-user attribution                        (BitMark §4.3)
  P9  Ablation (ρ, n_pairs)                         (standard ablation)
  P10 Game-theoretic analysis                       (DRAW-specific)
  P11 ZKP demonstration                             (DRAW-specific)

Training protocol (matches SOTA):
  quick:  1250 steps  (batch=8, 50 epochs)   ~45 min on RTX 5090
  full:   5000 steps  (batch=8, 200 epochs)  ~3 hr on RTX 5090

Usage:
  python run_draw_benchmark.py                          # quick mode
  python run_draw_benchmark.py --mode full              # paper-ready
  python run_draw_benchmark.py --mode full --rho 0.15   # custom ρ
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import torch

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
if torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(0.90)

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from radioactive.config import RadioactiveConfig


# =====================================================================
#  Utility
# =====================================================================

def _ts():
    return datetime.now().strftime("%H:%M:%S")


def _save_checkpoint(data: dict, path: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    class _Enc(json.JSONEncoder):
        def default(self, o):
            if isinstance(o, (np.integer,)):
                return int(o)
            if isinstance(o, (np.floating,)):
                return float(o)
            if isinstance(o, np.ndarray):
                return o.tolist()
            if isinstance(o, (np.bool_,)):
                return bool(o)
            return super().default(o)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, cls=_Enc)


def _cuda_cleanup():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


INFER_STEPS = 50   # DDIM standard (HMark/BitMark/Meintz all use 50)
GUIDANCE = 7.5


def _generate_clean_images(pipe, prompts, n_images, device, seed_offset=0):
    """Generate images from pipeline (batched, 50 DDIM steps)."""
    from PIL import Image as PILImage
    images = []
    pipe.unet.eval()
    gen_batch = min(8, n_images)
    with torch.no_grad():
        for start in range(0, n_images, gen_batch):
            end = min(start + gen_batch, n_images)
            batch_prompts = [prompts[i % len(prompts)] for i in range(start, end)]
            batch_gens = [torch.Generator("cpu").manual_seed(seed_offset + i)
                          for i in range(start, end)]
            try:
                result = pipe(
                    batch_prompts,
                    num_inference_steps=INFER_STEPS,
                    guidance_scale=GUIDANCE,
                    generator=batch_gens,
                )
                images.extend(result.images)
            except RuntimeError:
                torch.cuda.empty_cache()
                for i in range(start, end):
                    r = pipe(
                        prompts[i % len(prompts)],
                        num_inference_steps=INFER_STEPS,
                        guidance_scale=GUIDANCE,
                        generator=torch.Generator("cpu").manual_seed(seed_offset + i),
                    )
                    images.append(r.images[0])
            if end % 20 == 0 or end == n_images:
                print(f"    [{end}/{n_images}] generated", flush=True)
    return images


def _compute_psnr_ssim(images_a, images_b):
    """Compute average PSNR and SSIM between two image lists."""
    psnr_vals = []
    for a, b in zip(images_a, images_b):
        arr_a = np.array(a).astype(np.float64) / 255.0
        arr_b = np.array(b).astype(np.float64) / 255.0
        mse = np.mean((arr_a - arr_b) ** 2)
        psnr_vals.append(10 * np.log10(1.0 / max(mse, 1e-10)))
    return {"mean_psnr": float(np.mean(psnr_vals)),
            "min_psnr": float(np.min(psnr_vals)),
            "max_psnr": float(np.max(psnr_vals))}


def _apply_attack(images, attack_type):
    """Apply post-processing attack to a list of PIL images."""
    from PIL import Image as PILImage
    import io
    attacked = []
    for img in images:
        if attack_type.startswith("jpeg_"):
            quality = int(attack_type.split("_")[1])
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=quality)
            buf.seek(0)
            attacked.append(PILImage.open(buf).convert("RGB").copy())
        elif attack_type.startswith("noise_"):
            sigma = float(attack_type.split("_")[1])
            arr = np.array(img).astype(np.float32) / 255.0
            arr += np.random.randn(*arr.shape).astype(np.float32) * sigma
            arr = np.clip(arr * 255, 0, 255).astype(np.uint8)
            attacked.append(PILImage.fromarray(arr))
        elif attack_type.startswith("resize_"):
            scale = float(attack_type.split("_")[1])
            w, h = img.size
            small = img.resize((int(w * scale), int(h * scale)), PILImage.LANCZOS)
            attacked.append(small.resize((w, h), PILImage.LANCZOS))
        elif attack_type.startswith("crop_"):
            frac = float(attack_type.split("_")[1])
            w, h = img.size
            margin_w = int(w * (1 - frac) / 2)
            margin_h = int(h * (1 - frac) / 2)
            cropped = img.crop((margin_w, margin_h, w - margin_w, h - margin_h))
            attacked.append(cropped.resize((w, h), PILImage.LANCZOS))
        else:
            attacked.append(img)
    return attacked


# =====================================================================
#  Phase implementations
# =====================================================================

def phase_0_setup(cfg, output_dir, device):
    """P0: Load model, generate clean baseline images."""
    print(f"\n[{_ts()}] ═══ P0: Setup & Baseline ═══")

    from diffusers import StableDiffusionPipeline, DDIMScheduler

    print(f"  Loading model: {cfg.model_id}")
    pipe = StableDiffusionPipeline.from_pretrained(
        cfg.model_id, torch_dtype=torch.float16, safety_checker=None,
    ).to(device)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)

    try:
        pipe.enable_vae_tiling()
    except Exception:
        pass
    print("  Attn: default (safe mode)")
    print("  UNet: eager (safe mode, no torch.compile)")

    print(f"  Generating {cfg.num_clean_images} clean baseline images...")
    clean_images = _generate_clean_images(
        pipe, cfg.prompts, cfg.num_clean_images, device, seed_offset=0
    )

    save_dir = os.path.join(output_dir, "clean_images")
    os.makedirs(save_dir, exist_ok=True)
    for i, img in enumerate(clean_images):
        img.save(os.path.join(save_dir, f"clean_{i:04d}.png"))

    print(f"  Generating {cfg.num_watermarked_images} source images for shaping...")
    source_images = _generate_clean_images(
        pipe, cfg.prompts, cfg.num_watermarked_images, device, seed_offset=10000
    )

    save_dir_src = os.path.join(output_dir, "source_images")
    os.makedirs(save_dir_src, exist_ok=True)
    for i, img in enumerate(source_images):
        img.save(os.path.join(save_dir_src, f"source_{i:04d}.png"))

    return pipe, clean_images, source_images


def phase_1_shape(cfg, pipe, source_images, output_dir, device, rho):
    """P1: Apply DRAW distribution shaping."""
    print(f"\n[{_ts()}] ═══ P1: Distribution Shaping (ρ={rho}) ═══")
    from radioactive.core.distribution_shaper import DistributionShaper

    shaper = DistributionShaper(
        key_seed=cfg.key_seed, n_bands=16, n_pairs=6, rho=rho,
    )
    print(f"  Pattern: {shaper.n_pairs} pairs, bands={shaper.pairs}")
    print(f"  Directions: {shaper.directions}")

    shaped_images, shape_stats = shaper.shape_images(
        pipe.vae, source_images, device=device, batch_size=16
    )

    save_dir = os.path.join(output_dir, "shaped_images")
    os.makedirs(save_dir, exist_ok=True)
    for i, img in enumerate(shaped_images):
        img.save(os.path.join(save_dir, f"shaped_{i:04d}.png"))

    quality = _compute_psnr_ssim(source_images, shaped_images)
    shape_stats.update(quality)
    shaper.save(os.path.join(output_dir, "shaper_config.json"))

    src_f, tgt_f = shaper.compute_features(pipe.vae, shaped_images, device)
    pre_corrs = []
    for m in range(shaper.n_pairs):
        signs = np.sign(src_f[:, m])
        signs[signs == 0] = 1.0
        corr_val = float(np.mean(shaper.directions[m] * signs * tgt_f[:, m]))
        pre_corrs.append(corr_val)
    shape_stats["pre_training_correlations"] = pre_corrs
    shape_stats["mean_pre_training_corr"] = float(np.mean(pre_corrs))

    print(f"  Quality: PSNR={quality['mean_psnr']:.1f} dB")
    print(f"  Pre-training correlations: {[f'{c:.3f}' for c in pre_corrs]}")

    return shaper, shaped_images, shape_stats


def phase_2_finetune(cfg, pipe, shaped_images, output_dir, device):
    """P2: Standard LoRA fine-tuning on DRAW-shaped data (no WBI)."""
    print(f"\n[{_ts()}] ═══ P2: LoRA Fine-tuning ═══")
    from radioactive.train.finetune import LoRAFineTuner

    ft_cfg = RadioactiveConfig(
        model_id=cfg.model_id,
        lora_rank=cfg.lora_rank,
        lora_alpha=cfg.lora_alpha,
        lora_lr=cfg.lora_lr,
        lora_epochs=cfg.lora_epochs,
        lora_batch_size=cfg.lora_batch_size,
        lora_target_modules=cfg.lora_target_modules,
        radio_delta=0.0,
        output_dir=output_dir,
        device=str(device),
        prompts=cfg.prompts,
        image_size=cfg.image_size,
    )

    finetuner = LoRAFineTuner(ft_cfg)
    pipe = finetuner.finetune(
        pipe, images=shaped_images, prompts=cfg.prompts, carrier_flat=None,
    )
    return pipe, finetuner


def phase_3_detect(cfg, pipe, shaper, clean_images, output_dir, device, n_gen=None):
    """P3: Generate from fine-tuned model and detect DRAW watermark."""
    n_eval = n_gen or cfg.num_eval_images
    print(f"\n[{_ts()}] ═══ P3: Detection (N={n_eval}) ═══")
    from radioactive.core.draw_detector import DRAWDetector

    print(f"  Generating {n_eval} images from fine-tuned model...")
    gen_images = _generate_clean_images(
        pipe, cfg.prompts, n_eval, device, seed_offset=50000
    )

    save_dir = os.path.join(output_dir, "generated_images")
    os.makedirs(save_dir, exist_ok=True)
    for i, img in enumerate(gen_images):
        img.save(os.path.join(save_dir, f"gen_{i:04d}.png"))

    detector = DRAWDetector(shaper)
    metrics = detector.detect(pipe.vae, gen_images, clean_images, device)

    print(f"  {metrics.summary()}")
    print(f"  Per-pair z-scores: {[f'{z:.2f}' for z in metrics.per_pair_z_scores]}")
    print(f"  Per-pair p-values: {[f'{p:.2e}' for p in metrics.per_pair_p_values]}")

    return gen_images, metrics


def phase_4_multigen(cfg, pipe, shaper, clean_images, output_dir, device, n_gens=3):
    """P4: Multi-generation persistence experiment."""
    print(f"\n[{_ts()}] ═══ P4: Multi-Generation ({n_gens} gens) ═══")
    from radioactive.core.draw_detector import DRAWDetector
    from radioactive.train.finetune import LoRAFineTuner
    from radioactive.theory.draw_proofs import verify_theorem_3

    detector = DRAWDetector(shaper)
    results = {}

    current_pipe = pipe
    n_gen_imgs = min(cfg.num_watermarked_images, 100)
    n_eval_imgs = min(cfg.num_eval_images, 100)

    for gen in range(1, n_gens + 1):
        print(f"\n  --- Generation {gen} ---")

        print(f"    Generating {n_gen_imgs} images for next generation...")
        gen_images = _generate_clean_images(
            current_pipe, cfg.prompts, n_gen_imgs, device,
            seed_offset=60000 + gen * 1000,
        )

        print(f"    Detecting watermark on gen-{gen} images...")
        metrics = detector.detect(
            current_pipe.vae, gen_images, clean_images[:n_eval_imgs], device
        )
        print(f"    Gen-{gen}: {metrics.summary()}")

        results[gen] = {
            "metrics": metrics.to_dict(),
            "p_value": metrics.combined_p_value,
            "auc": metrics.auc,
            "chi2": metrics.combined_chi2,
        }

        if gen < n_gens:
            _cuda_cleanup()
            from diffusers import StableDiffusionPipeline, DDIMScheduler

            print(f"    Reloading fresh model for gen-{gen+1} training...")
            fresh_pipe = StableDiffusionPipeline.from_pretrained(
                cfg.model_id, torch_dtype=torch.float16, safety_checker=None,
            ).to(device)
            fresh_pipe.scheduler = DDIMScheduler.from_config(
                fresh_pipe.scheduler.config
            )

            ft_cfg = RadioactiveConfig(
                model_id=cfg.model_id,
                lora_rank=cfg.lora_rank,
                lora_alpha=cfg.lora_alpha,
                lora_lr=cfg.lora_lr,
                lora_epochs=cfg.lora_epochs,
                lora_batch_size=cfg.lora_batch_size,
                lora_target_modules=cfg.lora_target_modules,
                radio_delta=0.0,
                output_dir=os.path.join(output_dir, f"gen_{gen+1}"),
                device=str(device),
                prompts=cfg.prompts,
            )
            finetuner = LoRAFineTuner(ft_cfg)
            current_pipe = finetuner.finetune(
                fresh_pipe, images=gen_images, prompts=cfg.prompts,
            )

    corr_by_gen = {}
    for g, r in results.items():
        corr_by_gen[g] = r["metrics"].get("per_pair_correlations", [0])[0]

    t3_result = verify_theorem_3(corr_by_gen)
    results["theorem_3_verification"] = t3_result
    print(f"  T3 verification: half-life ≈ {t3_result.get('estimated_half_life', '?')} gens")

    return results


def phase_5_robustness(cfg, pipe, shaper, gen_images, clean_images, output_dir, device):
    """P5: Attack robustness."""
    print(f"\n[{_ts()}] ═══ P5: Attack Robustness ═══")
    from radioactive.core.draw_detector import DRAWDetector

    attacks = [
        "jpeg_90", "jpeg_75", "jpeg_50",
        "noise_0.01", "noise_0.05",
        "resize_0.5", "resize_0.75",
        "crop_0.8",
    ]

    detector = DRAWDetector(shaper)
    results = {}

    for attack in attacks:
        print(f"  Attack: {attack}...", end="", flush=True)
        try:
            attacked_imgs = _apply_attack(gen_images, attack)
            metrics = detector.detect(pipe.vae, attacked_imgs, clean_images, device)
            results[attack] = metrics.to_dict()
            print(f" p={metrics.combined_p_value:.2e}, AUC={metrics.auc:.4f}")
        except Exception as e:
            results[attack] = {"error": str(e)}
            print(f" ERROR: {e}")

    return results


def phase_6_cross_operator(cfg, pipe, shaper, shaped_images, clean_images,
                           output_dir, device, is_quick=False):
    """P6: Cross-operator robustness — matches HMark/BitMark/Meintz protocol.

    Train different operators (LoRA r4/8/16/64, Full FT) on the SAME shaped
    data, then detect DRAW watermark on generated images from each.
    """
    print(f"\n[{_ts()}] ═══ P6: Cross-Operator Robustness [KEY] ═══")
    from copy import deepcopy
    from diffusers import StableDiffusionPipeline, DDIMScheduler
    from radioactive.core.draw_detector import DRAWDetector
    from radioactive.train.finetune import LoRAFineTuner

    detector = DRAWDetector(shaper)
    n_eval = min(cfg.num_eval_images, 100)

    experiments = [
        ("LoRA_r4",  4, False),
        ("LoRA_r8",  8, False),
        ("LoRA_r16", 16, False),
    ]
    if not is_quick:
        experiments.append(("LoRA_r64", 64, False))
        experiments.append(("FullFT",   16, True))

    results = {}
    for name, rank, full_ft in experiments:
        print(f"\n  --- {name} ---")
        try:
            _cuda_cleanup()
            fresh = StableDiffusionPipeline.from_pretrained(
                cfg.model_id, torch_dtype=torch.float16, safety_checker=None,
            ).to(device)
            fresh.scheduler = DDIMScheduler.from_config(fresh.scheduler.config)

            ft_cfg = RadioactiveConfig(
                model_id=cfg.model_id,
                lora_rank=rank,
                lora_alpha=rank,
                lora_lr=cfg.lora_lr,
                lora_epochs=cfg.lora_epochs,
                lora_batch_size=cfg.lora_batch_size,
                lora_target_modules=cfg.lora_target_modules,
                radio_delta=0.0,
                use_full_finetune=full_ft,
                output_dir=os.path.join(output_dir, f"cross_op_{name}"),
                device=str(device),
                prompts=cfg.prompts,
            )

            steps_total = cfg.lora_epochs * (len(shaped_images) // cfg.lora_batch_size)
            print(f"    rank={rank}, full_ft={full_ft}, "
                  f"steps={steps_total}")

            finetuner = LoRAFineTuner(ft_cfg)
            t0 = time.time()
            fresh = finetuner.finetune(
                fresh, images=shaped_images, prompts=cfg.prompts,
            )
            print(f"    Trained in {time.time()-t0:.0f}s")

            gen_imgs = _generate_clean_images(
                fresh, cfg.prompts, n_eval, device,
                seed_offset=70000 + rank * 100,
            )

            metrics = detector.detect(fresh.vae, gen_imgs, clean_images, device)
            print(f"    {metrics.summary()}")

            results[name] = {
                "rank": rank,
                "full_ft": full_ft,
                "steps": steps_total,
                **metrics.to_dict(),
            }
            del fresh
        except Exception as e:
            print(f"    [ERR] {name}: {e}")
            import traceback; traceback.print_exc()
            results[name] = {"error": str(e)}
            _cuda_cleanup()

    print(f"\n  ═══ Cross-Operator Comparison ═══")
    print(f"  {'Operator':<12} | {'AUC':>6} | {'TPR@1%':>7} | {'p-value':>12} | steps")
    print(f"  {'-'*58}")
    for name, rank, full_ft in experiments:
        d = results.get(name, {})
        if "error" in d:
            print(f"  {name:<12} | {'FAIL':>6} |")
        else:
            print(f"  {name:<12} | {d.get('auc',0):>6.4f} | "
                  f"{d.get('tpr_at_fpr_001',0):>6.1%} | "
                  f"{d.get('combined_p_value', d.get('p_value',1)):>12.2e} | "
                  f"{d.get('steps','?')}")
    return results


def phase_7_fpr(cfg, pipe, shaper, output_dir, device, n_trials=20):
    """P7: False positive rate on truly clean model."""
    print(f"\n[{_ts()}] ═══ P7: False Positive Rate ({n_trials} trials) ═══")
    from radioactive.core.draw_detector import DRAWDetector

    detector = DRAWDetector(shaper)
    n_per_trial = min(cfg.num_eval_images, 50)
    detections = 0

    for trial in range(n_trials):
        clean_a = _generate_clean_images(
            pipe, cfg.prompts, n_per_trial, device, seed_offset=80000 + trial * 100
        )
        clean_b = _generate_clean_images(
            pipe, cfg.prompts, n_per_trial, device, seed_offset=90000 + trial * 100
        )
        metrics = detector.detect(pipe.vae, clean_a, clean_b, device, alpha=0.01)
        if metrics.is_watermarked:
            detections += 1
        if (trial + 1) % 5 == 0:
            print(f"    Trial {trial+1}/{n_trials}: "
                  f"FP so far = {detections}/{trial+1}", flush=True)

    fpr = detections / n_trials
    print(f"  FPR = {fpr:.2%} ({detections}/{n_trials})")
    return {"fpr": fpr, "detections": detections, "trials": n_trials}


def phase_8_multiuser(cfg, pipe, shaper_primary, clean_images, gen_images,
                       output_dir, device, n_users=10):
    """P8: Multi-user attribution."""
    print(f"\n[{_ts()}] ═══ P8: Multi-User Attribution ({n_users} users) ═══")
    from radioactive.core.distribution_shaper import DistributionShaper
    from radioactive.core.draw_detector import DRAWDetector

    user_scores = {}
    n_eval = min(len(gen_images), 50)

    for uid in range(n_users):
        shaper_u = DistributionShaper(
            key_seed=cfg.key_seed + uid,
            n_bands=16, n_pairs=6, rho=shaper_primary.rho,
        )
        detector_u = DRAWDetector(shaper_u)
        scores = detector_u.compute_per_image_scores(
            pipe.vae, gen_images[:n_eval], device
        )
        user_scores[uid] = float(np.mean(scores))
        print(f"  User {uid}: mean_score={user_scores[uid]:.4f}", flush=True)

    attributed = max(user_scores, key=user_scores.get)
    correct = (attributed == 0)
    print(f"  Attribution: User {attributed} (correct={correct})")

    return {
        "user_scores": user_scores,
        "attributed_user": attributed,
        "correct": correct,
        "n_users": n_users,
    }


def phase_9_ablation(cfg, pipe, source_images, clean_images, output_dir, device):
    """P9: Ablation on ρ and n_pairs."""
    print(f"\n[{_ts()}] ═══ P9: Ablation Studies ═══")
    from radioactive.core.distribution_shaper import DistributionShaper
    from radioactive.core.draw_detector import DRAWDetector

    results = {}
    n_eval = min(cfg.num_eval_images, 50)
    n_shape = min(len(source_images), 50)
    sub_sources = source_images[:n_shape]

    for rho in [0.03, 0.05, 0.1, 0.15, 0.2]:
        print(f"  ρ={rho}:", end="", flush=True)
        shaper = DistributionShaper(key_seed=cfg.key_seed, n_pairs=6, rho=rho)
        shaped, stats = shaper.shape_images(pipe.vae, sub_sources, device, batch_size=16)
        detector = DRAWDetector(shaper)

        src_f, tgt_f = shaper.compute_features(pipe.vae, shaped, device)
        pre_corrs = []
        for m in range(shaper.n_pairs):
            signs = np.sign(src_f[:, m])
            signs[signs == 0] = 1.0
            pre_corrs.append(float(np.mean(shaper.directions[m] * signs * tgt_f[:, m])))

        results[f"rho_{rho}"] = {
            "rho": rho,
            "psnr": stats["mean_psnr"],
            "mean_correlation": float(np.mean(pre_corrs)),
        }
        print(f" PSNR={stats['mean_psnr']:.1f}, corr={np.mean(pre_corrs):.3f}")

    print(f"\n  n_pairs ablation:")
    for np_ in [2, 4, 6]:
        print(f"  n_pairs={np_}:", end="", flush=True)
        shaper = DistributionShaper(key_seed=cfg.key_seed, n_pairs=np_, rho=0.1)
        shaped, stats = shaper.shape_images(pipe.vae, sub_sources, device, batch_size=16)

        src_f, tgt_f = shaper.compute_features(pipe.vae, shaped, device)
        pre_corrs = []
        for m in range(shaper.n_pairs):
            signs = np.sign(src_f[:, m])
            signs[signs == 0] = 1.0
            pre_corrs.append(float(np.mean(shaper.directions[m] * signs * tgt_f[:, m])))

        results[f"npairs_{np_}"] = {
            "n_pairs": np_,
            "psnr": stats["mean_psnr"],
            "mean_correlation": float(np.mean(pre_corrs)),
        }
        print(f" PSNR={stats['mean_psnr']:.1f}, corr={np.mean(pre_corrs):.3f}")

    return results


def phase_10_game(cfg, shaper, output_dir):
    """P10: Game-theoretic analysis."""
    print(f"\n[{_ts()}] ═══ P10: Game-Theoretic Analysis ═══")
    from radioactive.game.stackelberg import StackelbergSolver

    solver = StackelbergSolver(
        M=shaper.n_pairs, N=cfg.num_eval_images, sigma_g=0.3, alpha=0.01,
    )
    result = solver.solve()

    print(f"  Optimal ρ* = {result['optimal_rho']:.4f}")
    print(f"  Worst-case power = {result['worst_case_power_at_optimal']:.4f}")
    print(f"  PSNR at optimal = {result['psnr_at_optimal']:.1f} dB")
    print(f"  Worst attack = {result['worst_attack_at_optimal']}")

    table = solver.attack_tradeoff_table(shaper.rho)
    print(f"\n  Attack tradeoff at ρ={shaper.rho}:")
    print(f"  {'Attack':<25} {'γ':>5} {'Power':>8} {'ΔFID':>6}")
    print(f"  {'-'*48}")
    for row in table:
        print(f"  {row['attack']:<25} {row['gamma']:>5.2f} "
              f"{row['detection_power']:>8.4f} {row['fid_increase']:>6.1f}")

    return result


def phase_11_zkp(cfg, pipe, shaper, gen_images, output_dir, device):
    """P11: Zero-Knowledge Proof demonstration."""
    print(f"\n[{_ts()}] ═══ P11: ZKP Demonstration ═══")
    from radioactive.zkp.sigma_protocol import WatermarkCommitment, SigmaProtocol

    wc = WatermarkCommitment(key_seed=cfg.key_seed)
    commitment = wc.create_commitment()
    print(f"  Commitment: {commitment.hash_value[:16]}...")

    proto = SigmaProtocol(shaper, commitment, alpha=0.01)

    n_zkp = min(len(gen_images), 50)
    proof = proto.prove(pipe.vae, gen_images[:n_zkp], device)
    print(f"  Proof generated: verdict={proof.verdict}, "
          f"χ²={proof.masked_statistic:.2f}, τ={proof.threshold:.2f}")

    verification = proto.verify(proof)
    print(f"  Verification: {verification}")

    return {
        "commitment": commitment.to_public(),
        "proof_verdict": proof.verdict,
        "proof_chi2": proof.masked_statistic,
        "proof_threshold": proof.threshold,
        "verification": verification,
    }


# =====================================================================
#  Main
# =====================================================================

def main():
    parser = argparse.ArgumentParser(description="DRAW Benchmark")
    parser.add_argument("--mode", choices=["quick", "full"], default="quick")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--model-id", type=str, default=None)
    parser.add_argument("--rho", type=float, default=0.10)
    parser.add_argument("--n-pairs", type=int, default=6)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-epochs", type=int, default=None)
    parser.add_argument("--n-wm-images", type=int, default=None)
    parser.add_argument("--n-eval-images", type=int, default=None)
    parser.add_argument("--n-clean-images", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    is_quick = args.mode == "quick"

    # ── SOTA-aligned parameters ──────────────────────────────────
    # HMark/BitMark/Meintz: 5000 training steps, 200 images, 50 DDIM
    # batch=8, N_train=200 → 25 steps/epoch
    #   quick:  50 epochs → 1250 steps (fast validation)
    #   full:  200 epochs → 5000 steps (matches SOTA protocols)
    cfg = RadioactiveConfig()
    if args.model_id:
        cfg.model_id = args.model_id

    cfg.lora_rank = args.lora_rank
    cfg.lora_alpha = args.lora_rank
    cfg.lora_lr = 5e-5
    cfg.lora_batch_size = 4

    if args.lora_epochs:
        cfg.lora_epochs = args.lora_epochs
    elif is_quick:
        cfg.lora_epochs = 50    # 1250 steps
    else:
        cfg.lora_epochs = 200   # 5000 steps — matches SOTA

    cfg.num_watermarked_images = args.n_wm_images or (100 if is_quick else 200)
    cfg.num_eval_images = args.n_eval_images or (50 if is_quick else 100)
    cfg.num_clean_images = args.n_clean_images or (50 if is_quick else 100)
    cfg.num_inference_steps = INFER_STEPS
    cfg.guidance_scale = GUIDANCE
    cfg.seed = args.seed
    cfg.key_seed = args.seed

    steps_per_epoch = cfg.num_watermarked_images // cfg.lora_batch_size
    total_steps = cfg.lora_epochs * steps_per_epoch

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    if args.output_dir:
        output_dir = args.output_dir
    else:
        ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        output_dir = os.path.join(os.environ.get("RADIO_WORK_DIR", PROJECT_ROOT), "results", "draw", ts)
    os.makedirs(output_dir, exist_ok=True)
    cfg.output_dir = output_dir

    print(f"╔══════════════════════════════════════════════════════╗")
    print(f"║  DRAW Benchmark [{args.mode.upper():>5}]                          ║")
    print(f"║  Distribution-Entangled Radioactive Watermarking     ║")
    print(f"╠══════════════════════════════════════════════════════╣")
    print(f"║  Protocol: {total_steps} steps "
          f"(SOTA=5000)                      ║")
    print(f"║  ρ={args.rho}, n_pairs={args.n_pairs}, "
          f"rank={cfg.lora_rank}, batch={cfg.lora_batch_size}             ║")
    print(f"║  N_wm={cfg.num_watermarked_images}, "
          f"N_eval={cfg.num_eval_images}, "
          f"N_clean={cfg.num_clean_images}                    ║")
    print(f"║  DDIM={INFER_STEPS} steps, guidance={GUIDANCE}       "
          f"                    ║")
    print(f"║  Output: {output_dir[-42:]:<42} ║")
    print(f"╚══════════════════════════════════════════════════════╝")

    checkpoint_path = os.path.join(output_dir, "checkpoint.json")
    checkpoint: Dict[str, Any] = {"config": cfg.to_dict(), "phases": {}}

    t_start = time.time()

    # ── P0: Setup ──
    pipe, clean_images, source_images = phase_0_setup(cfg, output_dir, device)

    # ── P1: Distribution Shaping ──
    shaper, shaped_images, p1_stats = phase_1_shape(
        cfg, pipe, source_images, output_dir, device, rho=args.rho
    )
    checkpoint["phases"]["P1_shaping"] = p1_stats
    _save_checkpoint(checkpoint, checkpoint_path)

    # ── P2: Fine-tuning ──
    pipe, finetuner = phase_2_finetune(cfg, pipe, shaped_images, output_dir, device)
    checkpoint["phases"]["P2_finetune"] = {"status": "done", "epochs": cfg.lora_epochs}
    _save_checkpoint(checkpoint, checkpoint_path)
    _cuda_cleanup()

    # ── P3: Detection ──
    gen_images, p3_metrics = phase_3_detect(
        cfg, pipe, shaper, clean_images, output_dir, device
    )
    checkpoint["phases"]["P3_detection"] = p3_metrics.to_dict()
    _save_checkpoint(checkpoint, checkpoint_path)

    # ── P4: Multi-generation ──
    if not is_quick:
        _cuda_cleanup()
        p4_results = phase_4_multigen(
            cfg, pipe, shaper, clean_images, output_dir, device, n_gens=3
        )
        checkpoint["phases"]["P4_multigen"] = {
            k: v for k, v in p4_results.items()
            if k != "theorem_3_verification"
        }
        checkpoint["phases"]["P4_theorem3"] = p4_results.get("theorem_3_verification", {})
        _save_checkpoint(checkpoint, checkpoint_path)
    else:
        print(f"\n[{_ts()}] P4: Skipped (quick mode)")

    # ── P5: Robustness ──
    _cuda_cleanup()
    p5_results = phase_5_robustness(
        cfg, pipe, shaper, gen_images, clean_images, output_dir, device
    )
    checkpoint["phases"]["P5_robustness"] = p5_results
    _save_checkpoint(checkpoint, checkpoint_path)

    # ── P6: Cross-operator [KEY EXPERIMENT — matches HMark/BitMark/Meintz] ──
    _cuda_cleanup()
    p6_results = phase_6_cross_operator(
        cfg, pipe, shaper, shaped_images, clean_images,
        output_dir, device, is_quick=is_quick,
    )
    checkpoint["phases"]["P6_cross_operator"] = p6_results
    _save_checkpoint(checkpoint, checkpoint_path)

    # ── P7: FPR ──
    _cuda_cleanup()
    from diffusers import StableDiffusionPipeline, DDIMScheduler
    print(f"\n  Reloading fresh model for FPR test...")
    fresh_pipe = StableDiffusionPipeline.from_pretrained(
        cfg.model_id, torch_dtype=torch.float16, safety_checker=None,
    ).to(device)
    fresh_pipe.scheduler = DDIMScheduler.from_config(fresh_pipe.scheduler.config)

    p7_results = phase_7_fpr(
        cfg, fresh_pipe, shaper, output_dir, device,
        n_trials=(5 if is_quick else 20),
    )
    checkpoint["phases"]["P7_fpr"] = p7_results
    _save_checkpoint(checkpoint, checkpoint_path)

    # ── P8: Multi-user ──
    _cuda_cleanup()
    p8_results = phase_8_multiuser(
        cfg, pipe, shaper, clean_images, gen_images, output_dir, device,
        n_users=(5 if is_quick else 10),
    )
    checkpoint["phases"]["P8_multiuser"] = p8_results
    _save_checkpoint(checkpoint, checkpoint_path)

    # ── P9: Ablation ──
    if not is_quick:
        _cuda_cleanup()
        p9_results = phase_9_ablation(
            cfg, pipe, source_images, clean_images, output_dir, device
        )
        checkpoint["phases"]["P9_ablation"] = p9_results
        _save_checkpoint(checkpoint, checkpoint_path)
    else:
        print(f"\n[{_ts()}] P9: Skipped (quick mode)")

    # ── P10: Game theory ──
    p10_results = phase_10_game(cfg, shaper, output_dir)
    checkpoint["phases"]["P10_game"] = {
        k: v for k, v in p10_results.items() if k != "tradeoff_curves"
    }
    _save_checkpoint(checkpoint, checkpoint_path)

    # ── P11: ZKP ──
    p11_results = phase_11_zkp(cfg, pipe, shaper, gen_images, output_dir, device)
    checkpoint["phases"]["P11_zkp"] = p11_results
    _save_checkpoint(checkpoint, checkpoint_path)

    # ── Summary ──
    elapsed = time.time() - t_start
    checkpoint["elapsed_seconds"] = elapsed

    print(f"\n{'=' * 60}")
    print(f"  DRAW Benchmark Complete — {elapsed/60:.1f} min")
    print(f"  Mode: {args.mode} | Steps: {total_steps} (SOTA=5000)")
    print(f"{'=' * 60}")
    print(f"  Detection:   p={p3_metrics.combined_p_value:.2e}, "
          f"AUC={p3_metrics.auc:.4f}")
    print(f"  TPR@FPR=1%:  {p3_metrics.tpr_at_fpr_001:.2%}")
    print(f"  TPR@FPR=5%:  {p3_metrics.tpr_at_fpr_005:.2%}")
    print(f"  FPR:         {p7_results['fpr']:.2%}")
    print(f"  Attribution: {'correct' if p8_results['correct'] else 'incorrect'}")
    print(f"  PSNR:        {p1_stats['mean_psnr']:.1f} dB")
    print(f"  ZKP:         {'PASS' if p11_results['verification']['overall_valid'] else 'FAIL'}")

    if p6_results:
        print(f"\n  Cross-Operator (P6):")
        for name, d in p6_results.items():
            if isinstance(d, dict) and "auc" in d:
                print(f"    {name:<12}: AUC={d['auc']:.4f}")

    print(f"\n  Output:      {output_dir}")
    print(f"{'=' * 60}")

    _save_checkpoint(checkpoint, checkpoint_path)
    print(f"\nCheckpoint saved: {checkpoint_path}")


if __name__ == "__main__":
    main()
