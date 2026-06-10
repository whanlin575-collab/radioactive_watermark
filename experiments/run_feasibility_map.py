"""
WR × n_ft × n_query Feasibility Map
====================================

Generates the full provenance detection feasibility surface by combining:
  1. Analytical Binomial hit model: P(n_wm >= k | n_ft, WR)
  2. Empirical signal model: detection success given n_wm watermarked samples
  3. Sparse detector scaling: mixture/top-k statistics under dilution

Two modes:
  - 'simulation': Pure theoretical/cached-latent simulation for extreme
    parameter ranges (n_ft=100K, WR=0.02%). No actual LoRA training.
  - 'empirical': Actual LoRA training + detection for moderate ranges.
  - 'hybrid': Simulation for large n_ft, empirical for feasible n_ft.

Output: A JSON grid + CSV table suitable for heatmap/contour visualization.

First-principles model:
  n_wm ~ Binomial(n_ft, WR)
  P(detect | n_wm, n_query) ≈ f(signal_per_wm_image × n_wm / n_ft, n_query)
  
  where signal_per_wm_image is calibrated from empirical runs at WR=1.0
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import stats

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(os.environ.get("RADIO_WORK_DIR", PROJECT_ROOT))
os.environ.update({"TRANSFORMERS_VERBOSITY": "error", "PYTHONUNBUFFERED": "1"})

if __name__ != "__main__":
    raise SystemExit(0)


def P(msg: str) -> None:
    print(msg, flush=True)


def binomial_hit_prob(n_ft: int, wr: float, k_min: int = 1) -> float:
    """P(n_wm >= k_min) where n_wm ~ Binomial(n_ft, WR)"""
    return 1.0 - stats.binom.cdf(k_min - 1, n_ft, wr)


def expected_n_wm(n_ft: int, wr: float) -> float:
    return n_ft * wr


def signal_dilution_factor(n_wm: int, n_ft: int) -> float:
    """Mean score dilution: signal scales as n_wm/n_ft for mean detector"""
    return n_wm / max(n_ft, 1)


def mean_detector_success(dilution: float, n_query: int, signal_strength: float, threshold: float = 2.0) -> float:
    """
    Approximate detection success for mean detector.
    t-statistic ≈ signal_strength * dilution * sqrt(n_query) / sigma
    sigma ≈ 1 (normalized scores)
    """
    t_stat = signal_strength * dilution * np.sqrt(n_query)
    return float(1.0 - stats.norm.cdf(threshold - t_stat))


def mixture_detector_success(n_wm: int, n_query: int, signal_strength: float,
                             n_ft: int, threshold: float = 1.5) -> float:
    """
    Mixture detector sees top-k scores from watermarked subset.
    Even at low WR, if n_wm > 0, generated outputs contain ~(n_wm/n_ft) fraction
    of high-score samples. Top-k/mixture can detect these.
    
    P(at least 1 high-score sample in n_query queries) ≈
      1 - (1 - n_wm/n_ft)^n_query
    
    Then mixture/top-k stat is dominated by those samples.
    """
    if n_wm == 0:
        return 0.0
    frac_wm = n_wm / n_ft
    p_at_least_one = 1.0 - (1.0 - frac_wm) ** n_query
    # Given at least one hit, detection success depends on signal strength
    expected_hits = n_query * frac_wm
    if expected_hits >= 5:
        return min(1.0, p_at_least_one * 0.99)
    elif expected_hits >= 2:
        return min(1.0, p_at_least_one * 0.95)
    elif expected_hits >= 1:
        return min(1.0, p_at_least_one * 0.85 * min(1.0, signal_strength / 10.0))
    else:
        return p_at_least_one * 0.7 * min(1.0, signal_strength / 10.0)


def compute_feasibility_grid(
    wr_values: List[float],
    nft_values: List[int],
    nquery_values: List[int],
    signal_strength: float = 11.5,  # calibrated from empirical t-stat at WR=1.0, beta=3
) -> List[Dict[str, Any]]:
    """Compute full grid using analytical + semi-empirical model."""
    rows = []
    for wr in wr_values:
        for n_ft in nft_values:
            e_nwm = expected_n_wm(n_ft, wr)
            p_hit_1 = binomial_hit_prob(n_ft, wr, 1)
            p_hit_5 = binomial_hit_prob(n_ft, wr, 5)

            for n_query in nquery_values:
                dilution = signal_dilution_factor(int(round(e_nwm)), n_ft)
                mean_success = mean_detector_success(dilution, n_query, signal_strength)
                mix_success = mixture_detector_success(int(round(e_nwm)), n_query, signal_strength, n_ft)

                # Combined: best of mean and mixture
                best_success = max(mean_success, mix_success)

                # VSR estimate: multiply by P(hit>=1) since no signal if n_wm=0
                vsr_mean = mean_success * p_hit_1
                vsr_mixture = mix_success * p_hit_1
                vsr_best = best_success * p_hit_1

                rows.append({
                    "WR": wr,
                    "n_ft": n_ft,
                    "n_query": n_query,
                    "E_n_wm": round(e_nwm, 2),
                    "P_hit_ge1": round(p_hit_1, 6),
                    "P_hit_ge5": round(p_hit_5, 6),
                    "dilution": round(dilution, 6),
                    "mean_det_success": round(mean_success, 4),
                    "mixture_det_success": round(mix_success, 4),
                    "best_det_success": round(best_success, 4),
                    "VSR_mean": round(vsr_mean, 4),
                    "VSR_mixture": round(vsr_mixture, 4),
                    "VSR_best": round(vsr_best, 4),
                    "regime": classify_regime(e_nwm, n_ft, n_query),
                })
    return rows


def classify_regime(e_nwm: float, n_ft: int, n_query: int) -> str:
    """Classify the detection regime for interpretability."""
    if e_nwm < 1:
        return "no_signal"
    elif e_nwm < 5:
        return "ultra_sparse"
    elif e_nwm / n_ft < 0.05:
        return "sparse"
    elif e_nwm / n_ft < 0.3:
        return "moderate"
    else:
        return "dense"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="wikiart")
    parser.add_argument("--image-dir", default=None)
    parser.add_argument("--caption-file", default=None)
    parser.add_argument("--beta", type=float, default=3.0)
    parser.add_argument("--wr-values", nargs="+", type=float,
                        default=[0.0002, 0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0])
    parser.add_argument("--nft-values", nargs="+", type=int,
                        default=[30, 100, 600, 2000, 10000, 100000])
    parser.add_argument("--nquery-values", nargs="+", type=int,
                        default=[50, 100, 200, 500])
    parser.add_argument("--signal-strength", type=float, default=11.5,
                        help="Calibrated signal strength (t-stat at WR=1.0 beta=3)")
    parser.add_argument("--simulation-mode", choices=["simulation", "empirical", "hybrid"], default="hybrid")
    args = parser.parse_args()

    work = Path(os.environ.get("RADIO_WORK_DIR", PROJECT_ROOT))
    run_root = work / "results" / "feasibility_map" / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_root.mkdir(parents=True, exist_ok=True)

    P(f"[FEASIBILITY MAP] {args.dataset}")
    P(f"  WR: {args.wr_values}")
    P(f"  n_ft: {args.nft_values}")
    P(f"  n_query: {args.nquery_values}")
    P(f"  signal_strength: {args.signal_strength}")
    P(f"  mode: {args.simulation_mode}")

    # Phase 1: Analytical feasibility grid
    P("\n[Phase 1] Computing analytical feasibility grid...")
    grid = compute_feasibility_grid(
        args.wr_values, args.nft_values, args.nquery_values, args.signal_strength
    )

    # Save full grid
    (run_root / "feasibility_grid.json").write_text(json.dumps(grid, indent=2))

    # Generate CSV for visualization
    import csv
    csv_path = run_root / "feasibility_map.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=grid[0].keys())
        writer.writeheader()
        writer.writerows(grid)

    # Summary: for each (WR, n_ft), find minimum n_query for VSR >= 0.9
    P("\n[Phase 2] Finding detection boundaries...")
    boundaries = []
    for wr in args.wr_values:
        for n_ft in args.nft_values:
            rows = [r for r in grid if r["WR"] == wr and r["n_ft"] == n_ft]
            min_nq_mean = None
            min_nq_mixture = None
            for r in sorted(rows, key=lambda x: x["n_query"]):
                if min_nq_mean is None and r["VSR_mean"] >= 0.9:
                    min_nq_mean = r["n_query"]
                if min_nq_mixture is None and r["VSR_mixture"] >= 0.9:
                    min_nq_mixture = r["n_query"]
            boundaries.append({
                "WR": wr,
                "n_ft": n_ft,
                "E_n_wm": round(n_ft * wr, 2),
                "min_nquery_mean_vsr90": min_nq_mean,
                "min_nquery_mixture_vsr90": min_nq_mixture,
                "feasible_mean": min_nq_mean is not None,
                "feasible_mixture": min_nq_mixture is not None,
            })

    (run_root / "detection_boundaries.json").write_text(json.dumps(boundaries, indent=2))

    # Phase 3: If hybrid mode and empirical data available, calibrate
    if args.simulation_mode in ("empirical", "hybrid") and args.image_dir and args.caption_file:
        P("\n[Phase 3] Running empirical calibration points...")
        empirical_points = run_empirical_calibration(args, run_root)
        (run_root / "empirical_calibration.json").write_text(json.dumps(empirical_points, indent=2))

        # Recalibrate signal strength from empirical data
        if empirical_points:
            emp_t_stats = [p["t_statistic"] for p in empirical_points if p.get("t_statistic")]
            if emp_t_stats:
                calibrated = float(np.mean(emp_t_stats))
                P(f"  Calibrated signal_strength = {calibrated:.2f} (was {args.signal_strength})")
                grid_calibrated = compute_feasibility_grid(
                    args.wr_values, args.nft_values, args.nquery_values, calibrated
                )
                (run_root / "feasibility_grid_calibrated.json").write_text(
                    json.dumps(grid_calibrated, indent=2))

    # Print boundary table
    P("\n" + "=" * 80)
    P("FEASIBILITY BOUNDARY TABLE")
    P(f"{'WR':>8} {'n_ft':>8} {'E[n_wm]':>8} {'mean_nq':>8} {'mix_nq':>8} {'feasible':>10}")
    P("-" * 80)
    for b in boundaries:
        P(f"{b['WR']:>8.4f} {b['n_ft']:>8d} {b['E_n_wm']:>8.1f} "
          f"{str(b['min_nquery_mean_vsr90'] or 'N/A'):>8} "
          f"{str(b['min_nquery_mixture_vsr90'] or 'N/A'):>8} "
          f"{'YES' if b['feasible_mixture'] else 'no':>10}")

    P(f"\n[DONE] Results at {run_root}")


def run_empirical_calibration(args, run_root: Path) -> List[Dict[str, Any]]:
    """Run a few actual LoRA trainings to calibrate the signal model."""
    import torch
    from PIL import Image

    device = "cuda" if torch.cuda.is_available() else "cpu"
    empirical_wrs = [wr for wr in args.wr_values if wr >= 0.05][:3]
    empirical_nfts = [n for n in args.nft_values if n <= 600]

    if not empirical_wrs or not empirical_nfts:
        return []

    from diffusers import DDIMScheduler, StableDiffusionPipeline
    from radioactive.config import RadioactiveConfig
    from radioactive.core.latent_carrier import LatentCarrierManager, encode_images_batch
    from radioactive.core.radioactivity_detector import full_detection
    from radioactive.core.semantic_injector import SemanticRadioactiveInjector
    from radioactive.core.spectral_carrier import SpectralCarrierOptimizer
    from radioactive.train.finetune import LoRAFineTuner
    from protocol_alignment import load_coco_captions
    import copy

    model_dir = os.environ.get("RADIO_MODEL_DIR", "")
    pipe = StableDiffusionPipeline.from_pretrained(model_dir, torch_dtype=torch.float16, safety_checker=None).to(device)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)

    prompts_all = load_coco_captions(args.caption_file)
    carrier_prompts = prompts_all[500:760]
    sco = SpectralCarrierOptimizer(n_power_iter=30, n_samples=80, seed=2025, t_low=20, t_high=500)
    carrier = sco.compute_optimal_carrier(pipe, carrier_prompts, device=device, n_carriers=1)[0][0]

    clean_prompts = prompts_all[800:850]
    clean_eval = []
    for s in range(0, 50, 8):
        e = min(s + 8, 50)
        gs = [torch.Generator("cpu").manual_seed(2025 + 90000 + i) for i in range(s, e)]
        clean_eval.extend(pipe(clean_prompts[s:e], num_inference_steps=50, guidance_scale=7.5, generator=gs).images)
    cl_lat = encode_images_batch(pipe.vae, clean_eval, device, batch_size=16)
    lcm = LatentCarrierManager()
    lcm.calibrate_clean(cl_lat)

    exts = {".png", ".jpg", ".jpeg", ".webp"}
    pool_files = sorted([p for p in Path(args.image_dir).iterdir() if p.suffix.lower() in exts])
    pool_imgs = [Image.open(p).convert("RGB").resize((512, 512), Image.LANCZOS) for p in pool_files[:max(empirical_nfts) * 2]]

    injector = SemanticRadioactiveInjector(beta=args.beta, key_seed=2025)
    results = []

    for n_ft in empirical_nfts:
        for wr in empirical_wrs:
            n_wm = max(1, int(round(n_ft * wr)))
            P(f"  [empirical] n_ft={n_ft} WR={wr} n_wm={n_wm}")

            rng = np.random.default_rng(42)
            wm_base = [pool_imgs[i] for i in rng.choice(len(pool_imgs), size=n_wm, replace=False)]
            wm_imgs = injector.watermark_images_with_carrier(pipe.vae, wm_base, carrier, beta=args.beta, residual_preserve=True)
            clean_base = [pool_imgs[i] for i in rng.choice(len(pool_imgs), size=n_ft - n_wm, replace=False)]
            train_imgs = wm_imgs + clean_base
            rng.shuffle(train_imgs)

            train_prompts = [prompts_all[i % len(prompts_all)] for i in range(len(train_imgs))]
            cfg = RadioactiveConfig(
                model_id=model_dir, lora_rank=16, lora_alpha=16,
                lora_epochs=max(10, args.signal_strength and 50),
                lora_batch_size=8, lora_lr=5e-5, num_inference_steps=50,
                output_dir=str(run_root / f"empirical_nft{n_ft}_wr{wr}" / "lora"),
                radio_delta=5.0, radio_warmup_frac=0.2,
            )
            src_unet = pipe.unet._orig_mod if hasattr(pipe.unet, "_orig_mod") else pipe.unet
            from diffusers import StableDiffusionPipeline as SDP2
            suspect_pipe = SDP2(
                vae=pipe.vae, text_encoder=pipe.text_encoder, tokenizer=pipe.tokenizer,
                unet=copy.deepcopy(src_unet),
                scheduler=DDIMScheduler.from_config(pipe.scheduler.config),
                safety_checker=None, feature_extractor=None,
            )
            suspect_pipe.set_progress_bar_config(disable=True)
            ft = LoRAFineTuner(cfg)
            suspect = ft.finetune(suspect_pipe, images=train_imgs, prompts=train_prompts, carrier_flat=carrier.astype(np.float32))
            eval_prompts = [prompts_all[(9000 + i) % len(prompts_all)] for i in range(100)]
            gen = ft.generate(suspect, eval_prompts, n_images=100)
            metrics = full_detection(pipe.vae, gen, clean_eval, carrier, lcm.mu_clean, alpha=0.01, device=device).to_dict()
            metrics["n_ft"] = n_ft
            metrics["WR"] = wr
            metrics["n_wm"] = n_wm
            results.append(metrics)
            P(f"    AUC={metrics['auc']:.4f} t={metrics['t_statistic']:.2f}")
            del suspect, suspect_pipe
            import gc; gc.collect(); torch.cuda.empty_cache()

    return results


if __name__ == "__main__":
    main()
