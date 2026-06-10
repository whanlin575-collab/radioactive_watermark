"""
Boundary attack ablations for private-carrier provenance.

This script reuses an already-trained LoRA+b_w run and evaluates:
  1. exact known-v erasure;
  2. approximate-v erasure at controlled cosine similarity;
  3. data-driven v estimates (mean-shift / top PCA);
  4. lightweight latent purification proxies (VAE round-trip and latent noise).

It is intentionally framed as a robustness stress test, not as a full DiffPure
implementation. The goal is to decide whether private-v robustness collapses
under approximate carrier estimates or simple latent purification.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Iterable, List

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from protocol_alignment import load_coco_captions, prompt_batch
from radioactive.core.radioactivity_detector import (
    compute_auc_and_tpr,
    welch_t_test,
)


def _load_pipe_with_lora(base_dir: str, lora_dir: str, device: str):
    from diffusers import DDIMScheduler, StableDiffusionPipeline
    from peft import PeftModel

    pipe = StableDiffusionPipeline.from_pretrained(
        base_dir, torch_dtype=torch.float16, safety_checker=None
    ).to(device)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    pipe.unet = PeftModel.from_pretrained(pipe.unet, lora_dir).to(device)

    bias_path = Path(lora_dir) / "wm_bias.pt"
    b_w = torch.load(bias_path, map_location=device).float() if bias_path.is_file() else None
    return pipe, b_w


def _load_prompts(args) -> list[str]:
    if args.prompts_file:
        data = json.loads(Path(args.prompts_file).read_text())
        if isinstance(data, dict):
            data = data.get("eval") or data.get("prompts") or list(data.values())[0]
        return list(data)
    prompts = load_coco_captions(args.caption_file)
    rng = random.Random(args.seed)
    rng.shuffle(prompts)
    return prompts


def _gen_images(pipe, b_w, prompts: List[str], n: int, batch: int):
    from radioactive.config import RadioactiveConfig
    from radioactive.train.finetune import LoRAFineTuner

    cfg = RadioactiveConfig()
    cfg.lora_batch_size = batch
    cfg.num_inference_steps = 50
    cfg.guidance_scale = 7.5
    if b_w is not None:
        pipe._wm_bias = b_w
    return LoRAFineTuner(cfg).generate(pipe, prompts, n_images=n)


def _encode(pipe, images: List[Image.Image], device: str, batch: int = 8) -> np.ndarray:
    from radioactive.core.latent_carrier import encode_images_batch

    return encode_images_batch(pipe.vae, images, device=device, batch_size=batch, verbose=False).astype(np.float64)


def _decode_latents(pipe, z_flat: np.ndarray, device: str, batch: int = 8) -> list[Image.Image]:
    z = torch.from_numpy(z_flat.reshape(-1, 4, 64, 64)).to(device=device, dtype=pipe.vae.dtype)
    imgs: list[Image.Image] = []
    sf = float(pipe.vae.config.scaling_factor)
    with torch.no_grad():
        for s in range(0, z.shape[0], batch):
            zz = z[s : s + batch] / sf
            decoded = pipe.vae.decode(zz).sample
            decoded = (decoded / 2 + 0.5).clamp(0, 1)
            decoded = decoded.detach().cpu().permute(0, 2, 3, 1).float().numpy()
            for arr in decoded:
                imgs.append(Image.fromarray((arr * 255).round().astype(np.uint8)))
    return imgs


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).reshape(-1)
    return v / (np.linalg.norm(v) + 1e-12)


def _erase(z: np.ndarray, v: np.ndarray) -> np.ndarray:
    vv = _unit(v)
    return z - np.outer(z @ vv, vv)


def _controlled_approx_v(v: np.ndarray, cosine: float, rng: np.random.RandomState) -> np.ndarray:
    v = _unit(v)
    noise = rng.randn(v.size)
    noise = noise - (noise @ v) * v
    noise = _unit(noise)
    cosine = float(np.clip(cosine, -1.0, 1.0))
    return _unit(cosine * v + np.sqrt(max(0.0, 1.0 - cosine * cosine)) * noise)


def _top_pc(z: np.ndarray) -> np.ndarray:
    centered = z - z.mean(axis=0, keepdims=True)
    # Right singular vector for the largest singular value. N is small, D is large.
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    return _unit(vh[0])


def _detect(z_pos: np.ndarray, z_neg: np.ndarray, carrier: np.ndarray, mu_clean: np.ndarray) -> dict:
    v = _unit(carrier)
    s_pos = (z_pos - mu_clean[None, :]) @ v
    s_neg = (z_neg - mu_clean[None, :]) @ v
    roc = compute_auc_and_tpr(s_pos, s_neg)
    p, t, _, _ = welch_t_test(s_pos, s_neg, alpha=0.01)
    return {
        **roc,
        "p_value": float(p),
        "t_stat": float(t),
        "mean_pos": float(s_pos.mean()),
        "mean_neg": float(s_neg.mean()),
        "std_pos": float(s_pos.std()),
        "std_neg": float(s_neg.std()),
    }


def _cos(v: np.ndarray, u: np.ndarray) -> float:
    return float(abs(_unit(v) @ _unit(u)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora-dir", required=True)
    ap.add_argument("--base-model", default="/root/autodl-tmp/watermark2/model/stable-diffusion-v1-5-main")
    ap.add_argument("--carrier", required=True)
    ap.add_argument("--lcm", required=True)
    ap.add_argument("--clean-eval-dir", required=True)
    ap.add_argument("--prompts-file", default=None)
    ap.add_argument("--caption-file", default="/root/autodl-tmp/watermark2/annotations/captions_train2017.json")
    ap.add_argument("--n-audit", type=int, default=80)
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.RandomState(args.seed)

    carrier = _unit(np.load(args.carrier)["v"])
    lcm_data = np.load(args.lcm, allow_pickle=True)
    mu_clean = lcm_data["mu_clean"].astype(np.float64).reshape(-1)

    prompts = _load_prompts(args)
    eval_prompts = prompt_batch(prompts, 0, args.n_audit)

    pipe, b_w = _load_pipe_with_lora(args.base_model, args.lora_dir, device)
    sus_images = _gen_images(pipe, b_w, eval_prompts, args.n_audit, batch=args.batch)

    clean_paths = sorted(Path(args.clean_eval_dir).glob("*.png"))[: args.n_audit]
    if len(clean_paths) < args.n_audit:
        raise RuntimeError(f"clean_eval_dir has only {len(clean_paths)} images, need {args.n_audit}")
    clean_images = [Image.open(p).convert("RGB") for p in clean_paths]

    z_sus = _encode(pipe, sus_images, device=device, batch=args.batch)
    z_cl = _encode(pipe, clean_images, device=device, batch=args.batch)

    scenarios: dict[str, dict] = {}
    scenarios["raw"] = _detect(z_sus, z_cl, carrier, mu_clean)
    scenarios["known_v_erasure"] = _detect(_erase(z_sus, carrier), _erase(z_cl, carrier), carrier, mu_clean)

    rand_v = _unit(rng.randn(carrier.size))
    scenarios["random_v_erasure"] = {
        **_detect(_erase(z_sus, rand_v), _erase(z_cl, rand_v), carrier, mu_clean),
        "cos_to_true_v": _cos(rand_v, carrier),
    }

    for c in [0.95, 0.90, 0.80, 0.70, 0.50, 0.30, 0.10]:
        vh = _controlled_approx_v(carrier, c, rng)
        scenarios[f"approx_v_cos_{c:.2f}"] = {
            **_detect(_erase(z_sus, vh), _erase(z_cl, vh), carrier, mu_clean),
            "cos_to_true_v": _cos(vh, carrier),
        }

    mean_shift = _unit(z_sus.mean(axis=0) - mu_clean)
    scenarios["estimated_v_mean_shift"] = {
        **_detect(_erase(z_sus, mean_shift), _erase(z_cl, mean_shift), carrier, mu_clean),
        "cos_to_true_v": _cos(mean_shift, carrier),
        "attacker_knowledge": "uses mu_clean; strong oracle-like stress test",
    }

    pc_v = _top_pc(z_sus)
    # PCA has arbitrary sign; use both only for the reported cosine, erasure is sign-invariant.
    scenarios["estimated_v_top_pca"] = {
        **_detect(_erase(z_sus, pc_v), _erase(z_cl, pc_v), carrier, mu_clean),
        "cos_to_true_v": _cos(pc_v, carrier),
        "attacker_knowledge": "uses suspect generated samples only",
    }

    for sigma in [0.01, 0.03, 0.05, 0.10]:
        z_sus_noisy = z_sus + rng.randn(*z_sus.shape) * sigma
        z_cl_noisy = z_cl + rng.randn(*z_cl.shape) * sigma
        scenarios[f"latent_noise_sigma_{sigma:.2f}"] = _detect(z_sus_noisy, z_cl_noisy, carrier, mu_clean)

    cur_sus, cur_cl = sus_images, clean_images
    for k in [1, 2, 3]:
        cur_sus = _decode_latents(pipe, _encode(pipe, cur_sus, device=device, batch=args.batch), device=device, batch=args.batch)
        cur_cl = _decode_latents(pipe, _encode(pipe, cur_cl, device=device, batch=args.batch), device=device, batch=args.batch)
        scenarios[f"vae_roundtrip_{k}x"] = _detect(
            _encode(pipe, cur_sus, device=device, batch=args.batch),
            _encode(pipe, cur_cl, device=device, batch=args.batch),
            carrier,
            mu_clean,
        )

    out = {
        "lora_dir": args.lora_dir,
        "carrier": args.carrier,
        "lcm": args.lcm,
        "clean_eval_dir": args.clean_eval_dir,
        "n_audit": args.n_audit,
        "seed": args.seed,
        "scenarios": scenarios,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(scenarios, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
