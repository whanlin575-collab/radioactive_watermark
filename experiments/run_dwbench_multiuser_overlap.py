"""
DWBench Multi-Watermark / Multi-User Alignment
==============================================

Implements the DWBench RQ3/RQ4 protocol for the radioactive LSR setting:

RQ3 Multi-watermark overlap:
  watermark A -> watermark B -> train suspect model -> verify A and B.

RQ4 Multi-user:
  1U / 2U / 5U enrolled users plus one independent F user.  Each enrolled
  user has a different carrier key.  A suspect model is fine-tuned on a mixed
  protected dataset, then auditor scores the same generated outputs under all
  enrolled and independent keys.

This is deliberately framed as a dataset-level auditing experiment: one
suspect model, many possible owner keys, and black-box generated outputs.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(os.environ.get("RADIO_WORK_DIR", PROJECT_ROOT))
os.environ.update({"TRANSFORMERS_VERBOSITY": "error", "PYTHONUNBUFFERED": "1", "WANDB_DISABLED": "true"})

if __name__ != "__main__":
    raise SystemExit(0)
from multiprocessing import freeze_support; freeze_support()

import numpy as np
import torch
from PIL import Image

from protocol_alignment import load_coco_captions, prompt_batch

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


def load_images(image_dir: str, n: int) -> List[Image.Image]:
    files = sorted([p for p in Path(image_dir).iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}])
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


def normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).flatten()
    return v / (np.linalg.norm(v) + 1e-12)


def _find_model() -> str:
    env_val = os.environ.get("RADIO_MODEL_DIR")
    if env_val and os.path.isdir(env_val) and os.path.isdir(os.path.join(env_val, "vae")):
        return os.path.abspath(env_val)
    for n in ["stable-diffusion-v1-5-main", "stable-diffusion-v1-4", "stable-diffusion-2-1-base"]:
        p = os.path.join(PROJECT_ROOT, "model", n)
        if os.path.isdir(os.path.join(p, "vae")):
            return p
    return "runwayml/stable-diffusion-v1-5"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--caption-file", required=True)
    parser.add_argument("--scenario", choices=["multiuser", "overlap", "both"], default="both")
    parser.add_argument("--users", nargs="+", type=int, default=[1, 2, 5])
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--beta", type=float, default=BETA, help="LSR latent watermark strength; beta=3 is residual-Pareto selected")
    parser.add_argument(
        "--carrier-strategy",
        choices=["independent", "global_private"],
        default="independent",
        help="global_private uses a shared ownership carrier plus low-coherence private attribution carriers.",
    )
    parser.add_argument("--global-frac", type=float, default=0.50)
    parser.add_argument(
        "--use-per-sample-mnt",
        action="store_true",
        help="Use each training sample's own carrier in the MNT target instead of a single composite target.",
    )
    args = parser.parse_args()

    seed_all(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    work = Path(os.environ.get("RADIO_WORK_DIR", PROJECT_ROOT))
    out_root = work / "results" / "dwbench_multiuser_overlap" / args.dataset_name
    run = out_root / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run.mkdir(parents=True, exist_ok=True)
    ckpt_path = run / "checkpoint.json"
    ckpt: Dict[str, Any] = {"phases": {}, "results": {}, "params": vars(args)}

    def save(phase: str, payload: Dict[str, Any]) -> None:
        ckpt["phases"][phase] = datetime.now().isoformat()
        ckpt["results"][phase] = payload
        ckpt_path.write_text(json.dumps(ckpt, indent=2, default=str))

    P(f"\n{'='*78}\n  DWBench RQ3/RQ4: {args.scenario} on {args.dataset_name}\n  run={run}\n{'='*78}\n")

    from diffusers import DDIMScheduler, StableDiffusionPipeline
    from radioactive.config import RadioactiveConfig
    from radioactive.core.latent_carrier import LatentCarrierManager, encode_images_batch
    from radioactive.core.radioactivity_detector import full_detection, compute_watermark_scores
    from radioactive.core.semantic_injector import SemanticRadioactiveInjector
    from radioactive.core.spectral_carrier import SpectralCarrierOptimizer
    from radioactive.train.finetune import LoRAFineTuner
    from experiments.detector_ensemble import ensemble_metrics
    from experiments.finetune_masked import MaskedLoRAFineTuner

    model_dir = _find_model()
    pipe = StableDiffusionPipeline.from_pretrained(model_dir, torch_dtype=torch.float16, safety_checker=None).to(device)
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
        ps = clean_prompts[s:e]
        gs = [torch.Generator("cpu").manual_seed(args.seed + 60000 + i) for i in range(s, e)]
        clean_eval.extend(pipe(ps, num_inference_steps=INFER_STEPS, guidance_scale=GUIDANCE, generator=gs).images)

    cl_lat = encode_images_batch(pipe.vae, clean_eval, device, batch_size=16)
    lcm = LatentCarrierManager()
    lcm.calibrate_clean(cl_lat)

    def compute_carrier(user_id: int) -> np.ndarray:
        sco = SpectralCarrierOptimizer(n_power_iter=20, n_samples=60, seed=args.seed + 1000 * user_id, t_low=20, t_high=500)
        return normalize(sco.compute_optimal_carrier(pipe, carrier_prompts, device=device, n_carriers=1)[0][0])

    carrier_cache: Dict[int, np.ndarray] = {}
    def carrier_for(uid: int) -> np.ndarray:
        if uid not in carrier_cache:
            carrier_cache[uid] = compute_carrier(uid)
        return carrier_cache[uid]

    def orthogonalize(v: np.ndarray, basis: List[np.ndarray]) -> np.ndarray:
        out = normalize(v)
        for b in basis:
            out = out - float(np.dot(out, b)) * b
        return normalize(out)

    global_carrier = carrier_for(7777)
    private_cache: Dict[int, np.ndarray] = {}

    def user_carrier(uid: int) -> np.ndarray:
        if args.carrier_strategy == "independent":
            return carrier_for(uid)
        if uid not in private_cache:
            raw = carrier_for(uid)
            basis = [global_carrier] + [private_cache[k] for k in sorted(private_cache)]
            private_cache[uid] = orthogonalize(raw, basis)
        lam = min(max(args.global_frac, 0.0), 1.0)
        return normalize((lam ** 0.5) * global_carrier + ((1.0 - lam) ** 0.5) * private_cache[uid])

    def clone_pipe():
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

    def train_and_score(
        label: str,
        train_imgs: List[Image.Image],
        carrier_train: np.ndarray,
        carriers_eval: Dict[str, np.ndarray],
        sample_carriers: List[np.ndarray] | None = None,
    ) -> Dict[str, Any]:
        cfg = RadioactiveConfig(
            model_id=model_dir,
            lora_rank=LORA_RANK,
            lora_alpha=LORA_RANK,
            lora_epochs=LORA_EPOCHS,
            lora_batch_size=LORA_BATCH,
            lora_lr=LORA_LR,
            num_inference_steps=INFER_STEPS,
            output_dir=str(run / f"lora_{label}"),
            radio_delta=RADIO_DELTA,
            radio_warmup_frac=0.2,
        )
        if sample_carriers is not None and args.use_per_sample_mnt:
            ft = MaskedLoRAFineTuner(cfg)
            sample_mask = np.ones(len(train_imgs), dtype=np.float32)
            suspect = ft.finetune(
                clone_pipe(),
                images=train_imgs,
                prompts=train_prompts[:len(train_imgs)],
                carrier_flat=carrier_train.astype(np.float32),
                sample_mask=sample_mask,
                sample_carriers=np.asarray(sample_carriers, dtype=np.float32),
            )
        else:
            ft = LoRAFineTuner(cfg)
            suspect = ft.finetune(
                clone_pipe(),
                images=train_imgs,
                prompts=train_prompts[:len(train_imgs)],
                carrier_flat=carrier_train.astype(np.float32),
            )
        gen = ft.generate(suspect, eval_prompts, n_images=N_EVAL)
        save_imgs(gen, run / f"gen_{label}")
        del suspect
        safe_gc()
        out = {}
        for key, c in carriers_eval.items():
            pos_scores = compute_watermark_scores(pipe.vae, gen, c, lcm.mu_clean, device=device)
            neg_scores = compute_watermark_scores(pipe.vae, clean_eval, c, lcm.mu_clean, device=device)
            out[key] = {
                **full_detection(pipe.vae, gen, clean_eval, c, lcm.mu_clean, alpha=0.01, device=device).to_dict(),
                "sparse_detectors": ensemble_metrics(pos_scores, neg_scores),
            }
        return out

    if args.scenario in {"multiuser", "both"}:
        for n_users in args.users:
            phase = f"multiuser_{n_users}U"
            P(f"\n[phase] {phase}")
            per_user = max(1, N_TRAIN // n_users)
            wm_imgs: List[Image.Image] = []
            sample_carriers: List[np.ndarray] = []
            enrolled_carriers = {}
            composite = np.zeros(4 * 64 * 64, dtype=np.float64)
            for uid in range(n_users):
                c = user_carrier(uid)
                enrolled_carriers[f"U{uid}"] = c
                start = uid * per_user
                end = N_TRAIN if uid == n_users - 1 else (uid + 1) * per_user
                subset = base_imgs[start:end]
                injector = SemanticRadioactiveInjector(beta=args.beta, key_seed=args.seed + uid)
                wm_subset = injector.watermark_images_with_carrier(
                    pipe.vae,
                    subset,
                    c,
                    beta=args.beta,
                    residual_preserve=True,
                )
                wm_imgs.extend(wm_subset)
                sample_carriers.extend([c for _ in wm_subset])
                composite += c * len(wm_subset)
            composite = normalize(composite)
            false_carrier = carrier_for(999)
            carriers_eval = {**enrolled_carriers, "F_independent": false_carrier, "COMPOSITE": composite}
            if args.carrier_strategy == "global_private":
                carriers_eval["GLOBAL"] = global_carrier
                for uid in range(n_users):
                    if uid in private_cache:
                        carriers_eval[f"PRIVATE_U{uid}"] = private_cache[uid]
            result = train_and_score(phase, wm_imgs, composite, carriers_eval, sample_carriers)
            save(phase, result)

    if args.scenario in {"overlap", "both"}:
        phase = "overlap_A_then_B"
        P(f"\n[phase] {phase}")
        c_a = carrier_for(101)
        c_b = carrier_for(202)
        inj_a = SemanticRadioactiveInjector(beta=args.beta, key_seed=args.seed + 101)
        inj_b = SemanticRadioactiveInjector(beta=args.beta, key_seed=args.seed + 202)
        wm_a = inj_a.watermark_images_with_carrier(
            pipe.vae,
            base_imgs,
            c_a,
            beta=args.beta,
            residual_preserve=True,
        )
        wm_ab = inj_b.watermark_images_with_carrier(
            pipe.vae,
            wm_a,
            c_b,
            beta=args.beta,
            residual_preserve=True,
        )
        composite = normalize(c_a + c_b)
        result = train_and_score(
            phase,
            wm_ab,
            composite,
            {"A_first": c_a, "B_second": c_b, "F_independent": carrier_for(303), "COMPOSITE": composite},
        )
        save(phase, result)

    P("[DONE] DWBench multi-watermark / multi-user alignment")


if __name__ == "__main__":
    main()
