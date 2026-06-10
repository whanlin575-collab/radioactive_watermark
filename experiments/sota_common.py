"""
Shared utilities for SOTA training-data provenance experiments
==============================================================

Used by:
  - run_dilution_sweep.py    (Experiment A: data-pollution sensitivity)
  - run_min_query_curve.py   (Experiment B: auditor query budget)
  - run_finetuning_coverage.py (Experiment C: DreamBooth + Textual Inversion)

Design principle: every helper reproduces the *same* black-box detection
protocol used by run_lsr_benchmark.py so that numbers are directly
comparable across experiments. No re-derived constants, no silent
re-tuning of (beta, delta, key_seed, mu_clean, carrier).

The carrier (v_w) and reference centroid (mu_clean) are reused from the
main lsr run via `latent_carrier.npz` whenever possible; otherwise this
module re-runs the *exact* same SpectralCarrierOptimizer call so the
new carrier is reproducibly tied to the base model.
"""
from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def find_model() -> str:
    """Resolve base SD model dir. Mirrors `_find_model()` across experiments."""
    env_val = os.environ.get("RADIO_MODEL_DIR")
    if env_val and os.path.isdir(env_val) and os.path.isdir(os.path.join(env_val, "vae")):
        return os.path.abspath(env_val)
    for base in [os.path.join(os.getcwd(), "model"),
                 os.path.join(os.path.dirname(os.getcwd()), "watermark", "model")]:
        for n in ["stable-diffusion-v1-4", "stable-diffusion-v1-5-main",
                  "stable-diffusion-2-1-base"]:
            p = os.path.join(base, n)
            if os.path.isdir(p) and os.path.isdir(os.path.join(p, "vae")):
                return p
    return "runwayml/stable-diffusion-v1-5"


def work_dir() -> str:
    return os.environ.get("RADIO_WORK_DIR", PROJECT_ROOT)


def lsr_run_dir() -> Path:
    """Default lsr run dir (where latent_carrier.npz lives)."""
    return Path(work_dir()) / "results" / "lsr" / "2026-03-24_00-35-17"


# ─────────────────────────────────────────────────────────────────
#  Carrier / mu_clean loading (with computation fallback)
# ─────────────────────────────────────────────────────────────────

def load_or_compute_carrier(
    pipe: Any,
    carrier_prompts: List[str],
    cache_path: Path,
    key_seed: int = 2025,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (carrier_flat (D,), mu_clean (D,)).

    1. If cache_path exists with the expected keys, reuse.
    2. Otherwise compute the SAME spectral carrier as run_lsr_benchmark.P1
       and cache it.
    """
    if cache_path.exists():
        d = np.load(cache_path)
        if "w_model" in d.files and "mu_clean" in d.files:
            return d["w_model"].astype(np.float64), d["mu_clean"].astype(np.float64)

    print(f"[carrier] {cache_path} missing -> computing fresh", flush=True)
    from radioactive.core.spectral_carrier import SpectralCarrierOptimizer
    from radioactive.core.latent_carrier import LatentCarrierManager, encode_images_batch

    sco = SpectralCarrierOptimizer(
        n_power_iter=30, n_samples=80, seed=key_seed, t_low=20, t_high=500,
    )
    carriers, _ = sco.compute_optimal_carrier(pipe, carrier_prompts, device="cuda", n_carriers=1)
    carrier_flat = carriers[0].astype(np.float64)

    # mu_clean from a small set of real clean generations (we use the
    # carrier_prompts batch here to stay self-contained; lsr does the same).
    print("[carrier] generating clean reference for mu_clean ...", flush=True)
    n_ref = min(64, len(carrier_prompts))
    imgs = []
    bs = 8
    for s in range(0, n_ref, bs):
        e = min(s + bs, n_ref)
        prompts = [carrier_prompts[i] for i in range(s, e)]
        gens = [torch.Generator("cpu").manual_seed(7777 + i) for i in range(s, e)]
        out = pipe(prompts, num_inference_steps=50, guidance_scale=7.5, generator=gens)
        imgs.extend(out.images)
    cl_lat = encode_images_batch(pipe.vae, imgs, "cuda", batch_size=16, verbose=False)
    mu_clean = cl_lat.mean(axis=0).astype(np.float64)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        w_model=carrier_flat,
        mu_clean=mu_clean,
        latent_dim=int(carrier_flat.size),
    )
    print(f"[carrier] cached to {cache_path}", flush=True)
    return carrier_flat, mu_clean


# ─────────────────────────────────────────────────────────────────
#  Pipeline cloning utility
# ─────────────────────────────────────────────────────────────────

def clone_pipe(pipe: Any):
    """Return a fresh pipeline with deep-copied UNet for one fine-tune run."""
    import copy
    from diffusers import StableDiffusionPipeline, DDIMScheduler
    src = pipe.unet._orig_mod if hasattr(pipe.unet, "_orig_mod") else pipe.unet
    p = StableDiffusionPipeline(
        vae=pipe.vae,
        text_encoder=pipe.text_encoder,
        tokenizer=pipe.tokenizer,
        unet=copy.deepcopy(src),
        scheduler=DDIMScheduler.from_config(pipe.scheduler.config),
        safety_checker=None,
        feature_extractor=None,
    )
    p.set_progress_bar_config(disable=True)
    return p


# ─────────────────────────────────────────────────────────────────
#  Image generation (clean base reference)
# ─────────────────────────────────────────────────────────────────

def gen_clean_images(
    pipe: Any,
    prompts: List[str],
    n: int,
    seed_off: int = 50000,
    batch_size: int = 8,
    n_steps: int = 50,
    guidance: float = 7.5,
    label: str = "clean",
) -> List[Image.Image]:
    """Deterministic black-box generation from a vanilla pipe."""
    imgs: List[Image.Image] = []
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        ps = [prompts[i % len(prompts)] for i in range(s, e)]
        gs = [torch.Generator("cpu").manual_seed(seed_off + i) for i in range(s, e)]
        try:
            out = pipe(ps, num_inference_steps=n_steps, guidance_scale=guidance, generator=gs)
            imgs.extend(out.images)
        except Exception:
            for i in range(s, e):
                out = pipe(
                    prompts[i % len(prompts)],
                    num_inference_steps=n_steps,
                    guidance_scale=guidance,
                    generator=torch.Generator("cpu").manual_seed(seed_off + i),
                )
                imgs.append(out.images[0])
        if e % 50 == 0 or e == n:
            print(f"    [{label}] {e}/{n}", flush=True)
    return imgs


# ─────────────────────────────────────────────────────────────────
#  Image utilities
# ─────────────────────────────────────────────────────────────────

def save_images(imgs: List[Image.Image], folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for i, img in enumerate(imgs):
        img.save(folder / f"{i:04d}.png")


def load_images(folder: Path) -> List[Image.Image]:
    if not folder.is_dir():
        return []
    return [
        Image.open(folder / f).convert("RGB")
        for f in sorted(os.listdir(folder))
        if f.endswith(".png")
    ]


# ─────────────────────────────────────────────────────────────────
#  Lightweight checkpoint
# ─────────────────────────────────────────────────────────────────

@dataclass
class Checkpoint:
    path: Path
    data: Dict[str, Any]

    @classmethod
    def open(cls, path: Path) -> "Checkpoint":
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            try:
                with path.open("r", encoding="utf-8") as f:
                    return cls(path=path, data=json.load(f))
            except Exception:
                pass
        return cls(path=path, data={"phases": {}, "results": {}})

    def is_done(self, phase: str) -> bool:
        return phase in self.data.get("phases", {})

    def mark(self, phase: str, result: Optional[Dict[str, Any]] = None) -> None:
        self.data.setdefault("phases", {})[phase] = time.strftime("%Y-%m-%dT%H:%M:%S")
        if result is not None:
            self.data.setdefault("results", {})[phase] = result
        with self.path.open("w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2, ensure_ascii=False, default=str)


# ─────────────────────────────────────────────────────────────────
#  Memory hygiene
# ─────────────────────────────────────────────────────────────────

def safe_gc():
    import gc as _gc
    _gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
