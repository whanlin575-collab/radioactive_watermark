"""
Query-budget scaling for completed low-WR LoRA/WBI checkpoints.

This reuses an already trained suspect model from run_dwbench_wr_sweep.py and
only varies the auditor query budget. It reports mean, top-k, and mixture
detectors using the calibrated detector ensemble.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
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

from protocol_alignment import load_coco_captions
from radioactive.config import RadioactiveConfig
from radioactive.core.latent_carrier import LatentCarrierManager
from radioactive.core.radioactivity_detector import compute_watermark_scores, full_detection
from radioactive.train.finetune import LoRAFineTuner
from experiments.detector_ensemble import ensemble_metrics


GEN_BATCH = 8
INFER_STEPS = 50
GUIDANCE = 7.5


def P(msg: str) -> None:
    print(msg, flush=True)


def _find_model() -> str:
    env_val = os.environ.get("RADIO_MODEL_DIR")
    if env_val and os.path.isdir(env_val) and os.path.isdir(os.path.join(env_val, "vae")):
        return os.path.abspath(env_val)
    for n in ["stable-diffusion-v1-5-main", "stable-diffusion-v1-4", "stable-diffusion-2-1-base"]:
        p = os.path.join(PROJECT_ROOT, "model", n)
        if os.path.isdir(os.path.join(p, "vae")):
            return p
    return "runwayml/stable-diffusion-v1-5"


def load_imgs(folder: Path, n: int) -> List[Any]:
    from PIL import Image
    files = sorted(folder.glob("*.png"))[:n]
    return [Image.open(p).convert("RGB") for p in files]


def save_imgs(imgs: List[Any], folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for i, img in enumerate(imgs):
        img.save(folder / f"{i:04d}.png")


def clone_pipe(pipe: Any):
    import copy
    from diffusers import DDIMScheduler, StableDiffusionPipeline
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


def load_suspect_pipe(base_pipe: Any, weights_dir: Path) -> Any:
    from peft import PeftModel
    p = clone_pipe(base_pipe)
    p.unet = PeftModel.from_pretrained(p.unet, str(weights_dir))
    if hasattr(p.unet, "merge_and_unload"):
        p.unet = p.unet.merge_and_unload()
    wm_bias = torch.load(weights_dir / "wm_bias.pt", map_location="cpu")
    p._wm_bias = wm_bias
    return p


def bootstrap_scores(
    scores_pos: np.ndarray,
    scores_neg: np.ndarray,
    budgets: List[int],
    bootstrap: int,
    seed: int,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    rng = np.random.default_rng(seed)
    for n in budgets:
        if n > len(scores_pos) or n > len(scores_neg):
            continue
        metric_rows = []
        for _ in range(bootstrap):
            ip = rng.choice(len(scores_pos), size=n, replace=False)
            ineg = rng.choice(len(scores_neg), size=n, replace=False)
            pos = scores_pos[ip]
            neg = scores_neg[ineg]
            det = ensemble_metrics(pos, neg)
            metric_rows.append(det)
        row: Dict[str, Any] = {
            "n_query": int(n),
            "bootstrap": int(bootstrap),
        }
        for name in ["mean", "top20", "mixture", "best_detector"]:
            vals = [m.get(name, {}) for m in metric_rows if name in m]
            if not vals:
                continue
            for key in [
                "auc",
                "tpr_at_fpr_001",
                "tpr_at_fpr_005",
                "cal_tpr_at_fpr_001",
                "cal_tpr_at_fpr_005",
                "p_value",
                "t_statistic",
            ]:
                nums = [float(v[key]) for v in vals if key in v and v[key] not in ("", None)]
                if nums:
                    row[f"{name}_{key}_mean"] = float(np.mean(nums))
                    row[f"{name}_{key}_p05"] = float(np.percentile(nums, 5))
            if name == "best_detector":
                names = [v.get("name", "") for v in vals]
                if names:
                    row["best_detector_mode"] = max(set(names), key=names.count)
        mean_aucs = [m.get("mean", {}).get("auc", 0.0) for m in metric_rows]
        mean_ps = [m.get("mean", {}).get("p_value", 1.0) for m in metric_rows]
        sparse_aucs = [max(m.get("top20", {}).get("auc", 0.0), m.get("mixture", {}).get("auc", 0.0)) for m in metric_rows]
        row["mean_success_rate_auc70_p01"] = float(np.mean([(a >= 0.70 and p < 0.01) for a, p in zip(mean_aucs, mean_ps)]))
        row["sparse_success_rate_auc70"] = float(np.mean([a >= 0.70 for a in sparse_aucs]))
        out[f"nq{n}"] = row
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-run", required=True, help="Completed low-WR sweep run directory")
    parser.add_argument("--phase", required=True, help="Example: n600_wr0.0500_trial0")
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--caption-file", required=True)
    parser.add_argument("--wr", type=float, required=True)
    parser.add_argument("--n-ft", type=int, default=600)
    parser.add_argument("--n-pool", type=int, default=500)
    parser.add_argument("--query-budgets", nargs="+", type=int, default=[50, 100, 200, 500])
    parser.add_argument("--bootstrap", type=int, default=50)
    parser.add_argument("--seed", type=int, default=5050)
    args = parser.parse_args()

    from diffusers import DDIMScheduler, StableDiffusionPipeline

    device = "cuda" if torch.cuda.is_available() else "cpu"
    work = Path(os.environ.get("RADIO_WORK_DIR", PROJECT_ROOT))
    run = work / "results" / "query_scaling" / args.dataset_name / f"{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}_{args.phase}"
    run.mkdir(parents=True, exist_ok=True)
    ckpt_path = run / "checkpoint.json"
    ckpt: Dict[str, Any] = {"phases": {}, "results": {}, "params": vars(args)}
    if ckpt_path.exists():
        ckpt.update(json.loads(ckpt_path.read_text()))

    def save(phase: str, payload: Dict[str, Any]) -> None:
        ckpt["phases"][phase] = datetime.now().isoformat()
        ckpt["results"][phase] = payload
        ckpt_path.write_text(json.dumps(ckpt, indent=2, default=str))

    model_dir = _find_model()
    P(f"[load] model={model_dir}")
    base = StableDiffusionPipeline.from_pretrained(model_dir, torch_dtype=torch.float16, safety_checker=None).to(device)
    base.scheduler = DDIMScheduler.from_config(base.scheduler.config)
    base.set_progress_bar_config(disable=True)

    src = Path(args.source_run)
    carrier = np.load(src / "spectral_carrier.npz")["v"].astype(np.float32)
    lcm = LatentCarrierManager.load(str(src / "latent_carrier.npz"))
    weights_dir = src / f"lora_{args.phase}" / "lora_weights"
    if not weights_dir.is_dir():
        raise RuntimeError(f"missing weights: {weights_dir}")

    captions = load_coco_captions(args.caption_file)
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(captions))
    prompts = [captions[i] for i in order]
    clean_prompts = [prompts[i % len(prompts)] for i in range(args.n_pool)]
    sus_prompts = [prompts[(args.n_pool + i) % len(prompts)] for i in range(args.n_pool)]

    suspect = load_suspect_pipe(base, weights_dir)
    cfg = RadioactiveConfig(
        model_id=model_dir,
        num_inference_steps=INFER_STEPS,
        guidance_scale=GUIDANCE,
        lora_batch_size=GEN_BATCH,
        output_dir=str(run),
    )
    ft = LoRAFineTuner(cfg)

    sus_dir = run / "sus_pool"
    clean_dir = run / "clean_pool"
    if sus_dir.is_dir() and len(list(sus_dir.glob("*.png"))) >= args.n_pool:
        sus_imgs = load_imgs(sus_dir, args.n_pool)
    else:
        sus_imgs = ft.generate(suspect, sus_prompts, n_images=args.n_pool)
        save_imgs(sus_imgs, sus_dir)
    if clean_dir.is_dir() and len(list(clean_dir.glob("*.png"))) >= args.n_pool:
        clean_imgs = load_imgs(clean_dir, args.n_pool)
    else:
        clean_imgs = ft.generate(base, clean_prompts, n_images=args.n_pool)
        save_imgs(clean_imgs, clean_dir)

    scores_path = run / "scores.npz"
    if scores_path.exists():
        d = np.load(scores_path)
        scores_pos = d["scores_pos"]
        scores_neg = d["scores_neg"]
    else:
        scores_pos = compute_watermark_scores(base.vae, sus_imgs, carrier, lcm.mu_clean, device=device)
        scores_neg = compute_watermark_scores(base.vae, clean_imgs, carrier, lcm.mu_clean, device=device)
        np.savez_compressed(scores_path, scores_pos=scores_pos, scores_neg=scores_neg)

    full = full_detection(base.vae, sus_imgs, clean_imgs, carrier, lcm.mu_clean, device=device).to_dict()
    save("full_pool_mean_detection", full)
    boot = bootstrap_scores(scores_pos, scores_neg, args.query_budgets, args.bootstrap, args.seed)
    for key, value in boot.items():
        save(key, value)
        P(f"[{key}] mean_auc={value.get('mean_auc_mean', 0):.4f} top20_auc={value.get('top20_auc_mean', 0):.4f} mixture_auc={value.get('mixture_auc_mean', 0):.4f}")
    save("SUMMARY", {"n_pool": args.n_pool, "budgets": args.query_budgets, "bootstrap": args.bootstrap})
    P(f"[DONE] {run}")


if __name__ == "__main__":
    main()
