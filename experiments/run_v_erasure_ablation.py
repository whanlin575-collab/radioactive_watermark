"""
v-erasure attack ablation: confirms that v must be a private auditor key.

Reuses an already-trained LoRA + b_w from runs/pokemon_lowwr_v2_finish.
Generates n_audit images, then reports detector AUC under three scenarios:
  (i)  raw                -> unmodified z_gen
  (ii) known-v erasure    -> z' = z - <z,v>*v   (attacker knows v exactly)
  (iii) random-v erasure  -> z' = z - <z,vr>*vr (attacker uses random direction)

Expected per Theorem 1:
  (i) high AUC, (ii) AUC -> 0.5 exactly, (iii) AUC unchanged.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from radioactive.core.radioactivity_detector import (
    compute_auc_and_tpr,
    compute_watermark_scores,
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
    if bias_path.is_file():
        b_w = torch.load(bias_path, map_location=device).float()
    else:
        b_w = None
    return pipe, b_w


def _gen_images(pipe, b_w, prompts: List[str], n: int, batch: int, seed: int) -> List[Image.Image]:
    """Generate n images using the project's LoRAFineTuner DDIM+b_w loop."""
    from radioactive.train.finetune import LoRAFineTuner
    from radioactive.config import RadioactiveConfig
    cfg = RadioactiveConfig()
    cfg.lora_batch_size = batch
    cfg.num_inference_steps = 50
    cfg.guidance_scale = 7.5
    if b_w is not None:
        pipe._wm_bias = b_w
    return LoRAFineTuner(cfg).generate(pipe, prompts, n_images=n)


def _erase(z: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Project out direction v from each row of z (row vectors flat)."""
    v = v.reshape(-1) / (np.linalg.norm(v) + 1e-12)
    proj = z @ v
    return z - np.outer(proj, v)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora-dir", required=True,
                    help="Trained LoRA directory containing adapter_model.* and wm_bias.pt")
    ap.add_argument("--base-model", default="/root/autodl-tmp/watermark2/model/stable-diffusion-v1-5-main")
    ap.add_argument("--carrier", required=True,
                    help="Path to spectral_carrier.npz containing key 'v' (unit carrier).")
    ap.add_argument("--lcm", required=True,
                    help="Path to latent_carrier.npz with mu_clean.")
    ap.add_argument("--clean-eval-dir", required=True,
                    help="Directory of clean eval images already generated.")
    ap.add_argument("--prompts-file", required=True,
                    help="JSON list of prompts (uses cycling).")
    ap.add_argument("--n-audit", type=int, default=50)
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--output", required=True, help="Output JSON.")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.RandomState(args.seed)

    carrier = np.load(args.carrier)["v"].astype(np.float32).reshape(-1)
    carrier = carrier / (np.linalg.norm(carrier) + 1e-12)
    lcm_data = np.load(args.lcm, allow_pickle=True)
    mu_clean = lcm_data["mu_clean"].astype(np.float64)

    prompts = json.loads(Path(args.prompts_file).read_text())
    if isinstance(prompts, dict):
        prompts = prompts.get("eval") or prompts.get("prompts") or list(prompts.values())[0]

    pipe, b_w = _load_pipe_with_lora(args.base_model, args.lora_dir, device)
    sus_images = _gen_images(pipe, b_w, prompts, args.n_audit, batch=8, seed=args.seed)

    clean_paths = sorted(Path(args.clean_eval_dir).glob("*.png"))[: args.n_audit]
    clean_images = [Image.open(p).convert("RGB") for p in clean_paths]

    # Encode both batches once to z (suspicious + clean)
    from radioactive.core.latent_carrier import encode_images_batch
    z_sus = encode_images_batch(pipe.vae, sus_images, device=device, batch_size=8, verbose=False)
    z_cl = encode_images_batch(pipe.vae, clean_images, device=device, batch_size=8, verbose=False)
    z_sus = z_sus.astype(np.float64)
    z_cl = z_cl.astype(np.float64)

    # Three detection scenarios
    def _score(z: np.ndarray) -> np.ndarray:
        return (z - mu_clean[None, :]) @ carrier

    def _detect(z_pos: np.ndarray, z_neg: np.ndarray) -> dict:
        s_pos = _score(z_pos)
        s_neg = _score(z_neg)
        roc = compute_auc_and_tpr(s_pos, s_neg)
        p, t, _, _ = welch_t_test(s_pos, s_neg, alpha=0.01)
        return {**roc, "p_value": p, "t_stat": t,
                "mean_pos": float(s_pos.mean()), "mean_neg": float(s_neg.mean())}

    raw = _detect(z_sus, z_cl)

    z_sus_known = _erase(z_sus, carrier)
    z_cl_known = _erase(z_cl, carrier)
    known = _detect(z_sus_known, z_cl_known)

    rand_v = rng.randn(carrier.size).astype(np.float64)
    rand_v /= np.linalg.norm(rand_v)
    z_sus_rand = _erase(z_sus, rand_v)
    z_cl_rand = _erase(z_cl, rand_v)
    randv = _detect(z_sus_rand, z_cl_rand)

    out = {
        "lora_dir": args.lora_dir,
        "n_audit": args.n_audit,
        "scenarios": {
            "raw_zgen": raw,
            "known_v_erasure": known,
            "random_v_erasure": randv,
        },
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps(out["scenarios"], indent=2, default=str))


if __name__ == "__main__":
    main()
