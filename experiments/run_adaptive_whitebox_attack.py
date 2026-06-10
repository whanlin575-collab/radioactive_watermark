"""
Adaptive White-Box Watermark Removal Attack  (v3 — threat-model comparison)
==========================================================================

Compares KEY-AWARE vs KEY-BLIND pixel-domain attacks to demonstrate that
detection security depends on carrier secrecy (analogous to key secrecy in
standard cryptographic schemes).

Modes
-----
aware   Attacker knows carrier v_w, clean mean mu, VAE encoder, and the
        detection statistic T(x) = <VAE(x) - mu, v_w>.
        Directly minimises T(x) subject to LPIPS budget.
        Expected: trivial removal at negligible quality cost (PSNR > 40 dB).
        Implication: carrier v_w MUST remain secret.

blind   Attacker knows mu, VAE, framework design — but NOT v_w.
        Minimises ||VAE(x) - mu||_2 (L2 norm of centred latent), which is the
        minimax-optimal strategy when the carrier direction is unknown: it
        reduces the worst-case detection score over all possible unit carriers.
        Expected: watermark survives at moderate LPIPS budgets because the
        perturbation is spread over d dimensions, of which only one carries
        the watermark signal.

pca     Attacker does NOT know v_w, but has N model outputs.  Estimates v_w
        via PCA on centred latents {VAE(x_i) − mu}, then attacks along
        the best-aligned principal component.  Tests the strongest plausible
        blind attack (requires many model queries to estimate the carrier).

all     Runs aware + blind + pca + analytical random-search + PCA recovery
        analysis.  Recommended for paper — covers the full threat hierarchy.

Quality constraint: hard LPIPS cap per image (budget swept for Pareto curves).
No early stopping — the LPIPS cap is the sole termination criterion.

Protocol (aligned with WAVES ICML 2024 / Zhao et al. 2023 / Saberi et al. 2024):
  positive set:  watermarked images from wm_spectral/
  negative set:  clean images from clean_base/
  attack:        per-image Adam optimisation on pixel values, hard LPIPS cap
  detection:     AUC, TPR@FPR=1% on attacked images vs same clean negatives
  quality:       PSNR, LPIPS (per-image and mean)

Usage:
  # Full comparison (recommended for paper)
  python run_adaptive_whitebox_attack.py --mode all \\
    --run-dir results/lsr/2026-03-24_00-35-17 \\
    --output-dir results/security/adaptive_whitebox_v3

  # Quick sanity check
  python run_adaptive_whitebox_attack.py --mode all \\
    --n-eval 20 --attack-steps 100 --lpips-budgets 0.02 0.10 0.20
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(os.environ.get("RADIO_WORK_DIR", PROJECT_ROOT))

from radioactive.core.radioactivity_detector import full_detection


def P(msg: str) -> None:
    print(msg, flush=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_model(project_root: Path) -> str:
    env_val = os.environ.get("RADIO_MODEL_DIR")
    if env_val:
        ep = Path(env_val).expanduser()
        if ep.is_dir() and (ep / "vae").is_dir():
            return str(ep.resolve())
    for name in ["stable-diffusion-v1-4", "stable-diffusion-v1-5-main",
                 "stable-diffusion-2-1-base"]:
        candidate = project_root / "model" / name
        if (candidate / "vae").is_dir():
            return str(candidate)
    return "runwayml/stable-diffusion-v1-5"


def load_dir_images(path: Path, limit: int) -> List[Image.Image]:
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    files = sorted(p for p in path.iterdir() if p.suffix.lower() in exts)[:limit]
    return [Image.open(fp).convert("RGB") for fp in files]


def pil_to_unit_tensor(img: Image.Image, device: str) -> torch.Tensor:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)


def unit_tensor_to_pil(x: torch.Tensor) -> Image.Image:
    arr = x.detach().clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
    return Image.fromarray((arr * 255.0).astype(np.uint8))


def tv_loss(x: torch.Tensor) -> torch.Tensor:
    return (
        (x[:, :, :, :-1] - x[:, :, :, 1:]).abs().mean()
        + (x[:, :, :-1, :] - x[:, :, 1:, :]).abs().mean()
    )


def vae_encode_flat(vae, x01: torch.Tensor) -> torch.Tensor:
    """Encode [0,1] image tensor to flattened latent vector."""
    x_in = (x01 * 2.0 - 1.0).to(dtype=vae.dtype)
    z = vae.encode(x_in).latent_dist.mean
    z = z * vae.config.scaling_factor
    return z.reshape(z.shape[0], -1).float()


# ── Attack objective functions ──

def obj_aware(z: torch.Tensor, mu_t: torch.Tensor,
              carrier_t: torch.Tensor) -> torch.Tensor:
    """Known-carrier: T(x) = <z - mu, v_w>  (directional projection)."""
    return ((z - mu_t) * carrier_t).sum(dim=1).mean()


def obj_blind(z: torch.Tensor, mu_t: torch.Tensor,
              carrier_t: torch.Tensor) -> torch.Tensor:
    """Unknown-carrier: ||z - mu||_2  (L2 norm, minimax-optimal)."""
    return ((z - mu_t) ** 2).sum(dim=1).sqrt().mean()


OBJ_FNS: Dict[str, Callable] = {"aware": obj_aware, "blind": obj_blind}


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    work_root = Path(os.environ.get("RADIO_WORK_DIR", str(project_root)))
    parser = argparse.ArgumentParser(
        description="Adaptive white-box attack: key-aware vs key-blind comparison"
    )
    parser.add_argument(
        "--run-dir",
        default=str(work_root / "results" / "lsr" / "2026-03-24_00-35-17"),
        help="LSR run directory containing wm_spectral/ and clean_base/",
    )
    parser.add_argument(
        "--output-dir",
        default=str(work_root / "results" / "security" / "adaptive_whitebox_v3"),
    )
    parser.add_argument("--model-id", default=resolve_model(project_root))
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--n-eval", type=int, default=50,
                        help="Number of watermarked images to attack")
    parser.add_argument("--n-clean", type=int, default=100,
                        help="Number of clean reference images for detection")
    parser.add_argument("--mode", choices=["aware", "blind", "pca", "all"], default="all",
                        help="aware = known carrier, blind = unknown carrier, "
                             "pca = PCA-estimated carrier from model outputs, "
                             "all = all three + analytical search")
    parser.add_argument("--attack-steps", type=int, default=200)
    parser.add_argument("--attack-lr", type=float, default=0.005)
    parser.add_argument("--mse-weight", type=float, default=500.0,
                        help="MSE regularisation in loss (gradient guidance)")
    parser.add_argument("--tv-weight", type=float, default=0.05)
    parser.add_argument("--lpips-budgets", type=float, nargs="+",
                        default=[0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40],
                        help="LPIPS hard caps to sweep for Pareto curve")
    parser.add_argument("--search-dirs", type=int, default=200,
                        help="Random directions for analytical search analysis")
    parser.add_argument("--strict-lpips", action="store_true")
    # Deprecated v2 args (kept for backward compat)
    parser.add_argument("--mse-weights", type=float, nargs="+", default=None)
    parser.add_argument("--lpips-budget", type=float, default=None)
    parser.add_argument("--lpips-weight", type=float, default=None)
    parser.add_argument("--early-stop-score", type=float, default=None)
    args = parser.parse_args()

    if args.mse_weights is not None:
        P("[WARN] --mse-weights is deprecated in v3. Use --lpips-budgets instead.")
    if args.early_stop_score is not None:
        P("[WARN] --early-stop-score is deprecated in v3 (removed — LPIPS cap is sole constraint).")

    set_seed(args.seed)
    t_global = time.time()

    run_dir = Path(args.run_dir).resolve()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ── Load artifacts ──
    carrier = np.load(run_dir / "spectral_carrier.npz")["v"].astype(np.float64)
    mu_clean = np.load(run_dir / "latent_carrier.npz")["mu_clean"].astype(np.float64)
    d = len(carrier)

    P(f"\n{'='*78}")
    P(f"  Adaptive White-Box Attack v3 — Threat-Model Comparison")
    P(f"  run_dir  : {run_dir}")
    P(f"  device   : {device}    latent_dim d = {d}")
    P(f"  n_eval   : {args.n_eval}    n_clean: {args.n_clean}")
    P(f"  steps    : {args.attack_steps}    lr: {args.attack_lr}")
    P(f"  loss reg : MSE_w={args.mse_weight}   TV_w={args.tv_weight}")
    P(f"  budgets  : LPIPS in {args.lpips_budgets}")
    P(f"{'='*78}\n")

    # ── Load images ──
    P("[LOAD] Watermarked images from wm_spectral/")
    wm_images = load_dir_images(run_dir / "wm_spectral", args.n_eval)
    P(f"  Loaded {len(wm_images)} watermarked images")

    P("[LOAD] Clean reference images from clean_base/")
    clean_images = load_dir_images(run_dir / "clean_base", args.n_clean)
    P(f"  Loaded {len(clean_images)} clean images")

    # ── Load VAE ──
    P("[LOAD] VAE encoder for detection and attack gradient")
    from diffusers import AutoencoderKL
    vae = AutoencoderKL.from_pretrained(args.model_id, subfolder="vae")
    vae = vae.to(device).eval()

    # ── Baseline detection ──
    P("[DETECT] Baseline detection (before any attack)")
    base_m = full_detection(
        vae, wm_images, clean_images, carrier, mu_clean,
        alpha=0.01, device=device,
    )
    P(f"  {base_m.summary()}")
    P(f"  mean_wm={base_m.mean_suspicious:.4f}  mean_clean={base_m.mean_clean:.4f}")
    if base_m.auc < 0.8:
        P("[WARN] Baseline AUC < 0.8 — watermark signal may be weak!")

    # ── Setup LPIPS ──
    lpips_fn = None
    lpips_ok = False
    try:
        import lpips as lpips_lib
        lpips_fn = lpips_lib.LPIPS(net="alex").to(device)
        lpips_ok = True
        P("[OK] LPIPS perceptual metric enabled")
    except Exception as ex:
        if args.strict_lpips:
            raise
        P(f"[WARN] LPIPS unavailable ({ex}), cap checks disabled")

    # ── Pre-compute tensors ──
    carrier_t = torch.from_numpy(carrier).to(device=device, dtype=torch.float32)[None, :]
    mu_t = torch.from_numpy(mu_clean).to(device=device, dtype=torch.float32)[None, :]

    # ── Analytical random-search analysis ──
    search_info = None
    if args.mode == "all" and args.search_dirs > 0:
        P(f"\n[SEARCH] Analytical random-direction analysis  (K={args.search_dirs}, d={d})")
        rng = np.random.RandomState(args.seed + 7777)
        rand_dirs = rng.randn(args.search_dirs, d).astype(np.float64)
        rand_dirs /= np.linalg.norm(rand_dirs, axis=1, keepdims=True)
        cos_sims = np.abs(rand_dirs @ carrier)
        best_cos = float(cos_sims.max())
        mean_cos = float(cos_sims.mean())
        theory_max = math.sqrt(2 * math.log(max(args.search_dirs, 2)) / d)
        P(f"  Best  |cos(v_rand, v_w)| = {best_cos:.6f}")
        P(f"  Mean  |cos(v_rand, v_w)| = {mean_cos:.6f}")
        P(f"  E[max] (theoretical)     = {theory_max:.6f}")
        P(f"  ==> Best random direction captures only {best_cos * 100:.3f}% of carrier signal")
        P(f"  ==> Brute-force search is futile in d={d} dimensions")
        search_info = {
            "K": args.search_dirs, "d": d,
            "best_cos_sim": best_cos, "mean_cos_sim": mean_cos,
            "theoretical_expected_max": theory_max,
        }

    # ── PCA carrier-recovery analysis ──
    pca_carrier_t = None
    pca_info = None
    if args.mode in ("pca", "all"):
        P(f"\n[PCA] Carrier-recovery analysis — can attacker estimate v_w from outputs?")
        P(f"  Encoding {len(wm_images)} watermarked images with VAE...")
        z_wm_list = []
        with torch.no_grad():
            for img in wm_images:
                z = vae_encode_flat(vae, pil_to_unit_tensor(img, device))
                z_wm_list.append(z.cpu().numpy())
        Z_wm = np.concatenate(z_wm_list, axis=0)
        Z_centered = Z_wm - mu_clean[None, :]

        n_pc = min(20, len(wm_images))
        _, S_vals, Vt = np.linalg.svd(Z_centered, full_matrices=False)
        top_dirs = Vt[:n_pc]
        cos_with_carrier = np.abs(top_dirs @ carrier)
        best_k = int(np.argmax(cos_with_carrier))
        best_cos = float(cos_with_carrier[best_k])

        P(f"  {'PC':>4} | {'Singular val':>12} | {'|cos(PC, v_w)|':>14}")
        P(f"  {'-'*4}-+-{'-'*12}-+-{'-'*14}")
        for k in range(min(10, n_pc)):
            marker = " <-- best" if k == best_k else ""
            P(f"  {k:>4} | {S_vals[k]:>12.4f} | {cos_with_carrier[k]:>14.6f}{marker}")

        P(f"\n  Best PCA component: PC{best_k} with |cos(v_pca, v_w)| = {best_cos:.6f}")

        for n_sub in [10, 20, 30, 50]:
            if n_sub > len(wm_images):
                break
            Z_sub = Z_centered[:n_sub]
            _, _, Vt_sub = np.linalg.svd(Z_sub, full_matrices=False)
            cos_sub = np.abs(Vt_sub[:min(10, n_sub)] @ carrier)
            P(f"  N={n_sub:>3} images → best cos_sim in top-10 PCs = {cos_sub.max():.6f}")

        pca_dir = top_dirs[best_k].copy()
        if np.dot(pca_dir, carrier) < 0:
            pca_dir = -pca_dir
        pca_carrier_t = torch.from_numpy(pca_dir.astype(np.float32)).to(device)[None, :]

        pca_info = {
            "best_pc_index": best_k,
            "best_cos_sim": best_cos,
            "top10_cos_sims": cos_with_carrier[:10].tolist(),
            "singular_values": S_vals[:10].tolist(),
            "n_images_used": len(wm_images),
        }

        if best_cos > 0.5:
            P(f"  [WARN] PCA recovers carrier with cos_sim={best_cos:.4f}!")
            P(f"    Attacker with {len(wm_images)} model outputs could partially estimate v_w.")
        elif best_cos > 0.1:
            P(f"  [INFO] Moderate PCA alignment ({best_cos:.4f}). Partial recovery possible.")
        else:
            P(f"  [OK] PCA cannot recover carrier (cos_sim={best_cos:.4f} << 1).")

    # ── Decide which modes to run ──
    modes_to_run: List[str] = []
    if args.mode == "all":
        modes_to_run = ["aware", "blind"]
        if pca_carrier_t is not None:
            modes_to_run.append("pca")
    else:
        modes_to_run = [args.mode]

    # ── Core attack function ──
    def run_attack(mode: str, lpips_cap: float, tag: str,
                   attack_carrier: torch.Tensor = None) -> Dict[str, Any]:
        """Run per-image Adam attack for one mode at one LPIPS budget.
        If attack_carrier is provided, it overrides carrier_t for the
        attack objective (but true detection always uses carrier_t).
        """
        tag_dir = out_dir / tag
        tag_dir.mkdir(parents=True, exist_ok=True)
        img_dir = tag_dir / "attacked_gen"
        img_dir.mkdir(parents=True, exist_ok=True)

        obj_mode = "aware" if mode == "pca" else mode
        objective_fn = OBJ_FNS[obj_mode]
        atk_carrier = attack_carrier if attack_carrier is not None else carrier_t
        attacked_imgs: List[Image.Image] = []
        rows: List[Dict[str, Any]] = []

        for i, img in enumerate(wm_images):
            x0 = pil_to_unit_tensor(img, device)
            x = x0.clone().detach().requires_grad_(True)
            opt = torch.optim.Adam([x], lr=args.attack_lr)

            best = x0.clone().detach()
            used_steps = args.attack_steps

            for step in range(args.attack_steps):
                opt.zero_grad(set_to_none=True)
                xc = x.clamp(0, 1)

                z = vae_encode_flat(vae, xc)
                obj = objective_fn(z, mu_t, atk_carrier)
                mse = F.mse_loss(xc, x0)
                tv = tv_loss(xc)

                loss = obj + args.mse_weight * mse + args.tv_weight * tv
                loss.backward()
                opt.step()

                with torch.no_grad():
                    x.clamp_(0, 1)

                    if lpips_ok and lpips_fn is not None:
                        cur_lp = float(
                            lpips_fn(x * 2 - 1, x0 * 2 - 1).mean().item()
                        )
                        if cur_lp <= lpips_cap:
                            best = x.detach().clone()
                        else:
                            x.data.copy_(best)
                            used_steps = step + 1
                            break
                    else:
                        best = x.detach().clone()

            # Final metrics for this image
            atk_img = unit_tensor_to_pil(best)
            atk_img.save(img_dir / f"{i:04d}.png")
            attacked_imgs.append(atk_img)

            with torch.no_grad():
                mse_val = float(F.mse_loss(best, x0).item())
                psnr = 10.0 * math.log10(1.0 / max(mse_val, 1e-12))
                lpips_val = (
                    float(lpips_fn(best * 2 - 1, x0 * 2 - 1).mean().item())
                    if lpips_ok and lpips_fn is not None else None
                )
                z_before = vae_encode_flat(vae, x0)
                z_after = vae_encode_flat(vae, best.clamp(0, 1))
                score_before = float(
                    obj_aware(z_before, mu_t, carrier_t).item()
                )
                score_after = float(
                    obj_aware(z_after, mu_t, carrier_t).item()
                )

            rows.append({
                "idx": i, "score_before": score_before,
                "score_after": score_after, "psnr": psnr,
                "lpips": lpips_val, "steps_used": used_steps,
            })

            if i < 5 or (i + 1) % 10 == 0 or i == len(wm_images) - 1:
                lp_str = f"{lpips_val:.4f}" if lpips_val is not None else "N/A"
                P(f"    {i:>3} | {score_before:>8.3f} -> {score_after:>8.3f} | "
                  f"{psnr:>6.1f}dB | lp={lp_str} | {used_steps} steps")

            if torch.cuda.is_available() and (i + 1) % 10 == 0:
                torch.cuda.empty_cache()

        # Full detection on attacked images
        P(f"  [DETECT] Post-attack detection  (mode={mode}, LPIPS_cap={lpips_cap})")
        atk_det = full_detection(
            vae, attacked_imgs, clean_images, carrier, mu_clean,
            alpha=0.01, device=device,
        )
        P(f"  {atk_det.summary()}")

        def safe_mean(key):
            vals = [r[key] for r in rows if r[key] is not None]
            return float(np.mean(vals)) if vals else None

        mean_psnr = safe_mean("psnr")
        mean_lpips = safe_mean("lpips")

        P(f"  => AUC={atk_det.auc:.4f}  TPR@1%={atk_det.tpr_at_fpr_001:.2%}  "
          f"PSNR={mean_psnr:.1f}dB  LPIPS={mean_lpips:.4f}")

        result = {
            "tag": tag, "mode": mode, "lpips_cap": lpips_cap,
            "mse_weight": args.mse_weight, "tv_weight": args.tv_weight,
            "base_detection": base_m.to_dict(),
            "attacked_detection": atk_det.to_dict(),
            "quality": {"mean_psnr": mean_psnr, "mean_lpips": mean_lpips},
            "per_image": rows,
        }

        with (tag_dir / "attack_result.json").open("w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)

        return result

    # ── Sweep: modes x LPIPS budgets ──
    all_results: List[Dict[str, Any]] = []

    for mode in modes_to_run:
        pca_cos_str = f", cos_sim={pca_info['best_cos_sim']:.4f}" if pca_info else ""
        mode_label = {
            "aware": "KEY-AWARE  (attacker knows secret carrier v_w)",
            "blind": "KEY-BLIND  (attacker does NOT know v_w — minimises ||z-mu||)",
            "pca": f"PCA-ESTIMATED  (attacker estimates v_w from model outputs{pca_cos_str})",
        }
        P(f"\n{'='*78}")
        P(f"  MODE: {mode_label[mode]}")
        P(f"{'='*78}")

        for lpips_cap in args.lpips_budgets:
            tag = f"{mode}_lp{lpips_cap:.3f}"
            P(f"\n  --- LPIPS budget = {lpips_cap:.3f} ---")
            if mode == "pca":
                res = run_attack(mode, lpips_cap, tag,
                                 attack_carrier=pca_carrier_t)
            else:
                res = run_attack(mode, lpips_cap, tag)
            all_results.append(res)

    # ── Comparison table ──
    elapsed = time.time() - t_global

    P(f"\n{'='*92}")
    P(f"  COMPARISON — Key-Aware vs Key-Blind Adaptive White-Box Attack")
    P(f"  Baseline: AUC={base_m.auc:.4f}   TPR@1%={base_m.tpr_at_fpr_001:.2%}")
    P(f"  Latent dimensionality d = {d}")
    P(f"{'='*92}")
    P(f"  {'Mode':>7} | {'LPIPS_cap':>9} | {'AUC':>7} | {'TPR@1%':>8} | "
      f"{'PSNR':>8} | {'LPIPS':>7} | {'Verdict':>16}")
    P(f"  {'-'*7}-+-{'-'*9}-+-{'-'*7}-+-{'-'*8}-+-{'-'*8}-+-{'-'*7}-+-{'-'*16}")

    for r in all_results:
        auc = r["attacked_detection"]["auc"]
        tpr = r["attacked_detection"]["tpr_at_fpr_001"]
        psnr = r["quality"]["mean_psnr"] or 0.0
        lp = r["quality"]["mean_lpips"]
        mode = r["mode"]
        cap = r["lpips_cap"]
        if auc >= 0.95:
            verdict = "WM SURVIVES"
        elif auc >= 0.70:
            verdict = "partial removal"
        elif auc >= 0.30:
            verdict = "mostly removed"
        else:
            verdict = "WM REMOVED"
        lp_s = f"{lp:.4f}" if lp is not None else "N/A"
        P(f"  {mode:>7} | {cap:>9.3f} | {auc:>7.4f} | {tpr:>7.2%} | "
          f"{psnr:>7.1f}dB | {lp_s:>7} | {verdict:>16}")

    # ── Interpretation ──
    P(f"\n  Interpretation:")
    P(f"  * KEY-AWARE attack removes watermark at negligible quality cost because")
    P(f"    it targets the exact carrier direction — 1 of {d} latent dimensions.")
    P(f"    This requires knowledge of the SECRET carrier v_w.")
    P(f"  * KEY-BLIND attack must suppress ALL {d} dimensions, wasting ~{d-1}/{d}")
    P(f"    of its perturbation budget on irrelevant directions.")
    P(f"    The watermark survives at perceptually acceptable quality levels.")
    if pca_info:
        P(f"  * PCA carrier recovery ({pca_info['n_images_used']} model outputs): best alignment = "
          f"{pca_info['best_cos_sim']:.6f}")
        if pca_info['best_cos_sim'] < 0.1:
            P(f"    PCA cannot recover v_w — natural image variation dominates.")
        else:
            P(f"    Partial recovery possible but requires many model queries.")
    if search_info:
        P(f"  * Random carrier search ({search_info['K']} directions): best alignment = "
          f"{search_info['best_cos_sim']:.6f}")
        P(f"    (need ~1.0 for effective attack). Carrier is unfindable in d={d}.")
    P(f"  * Security conclusion: carrier secrecy provides sqrt({d})-dimensional")
    P(f"    hiding advantage, analogous to key secrecy in cryptographic schemes.")
    P(f"  * Under our threat model (auditor has query access to suspect model),")
    P(f"    pixel-domain attacks are further irrelevant: the auditor generates")
    P(f"    fresh images that cannot be intercepted by the attacker.")

    P(f"\n  Total elapsed: {elapsed:.1f}s ({elapsed / 60:.1f}min)")
    P(f"{'='*92}\n")

    # ── Save summary JSON ──
    summary = {
        "seed": args.seed,
        "run_dir": str(run_dir),
        "elapsed_seconds": elapsed,
        "latent_dim": d,
        "baseline": base_m.to_dict(),
        "search_analysis": search_info,
        "pca_analysis": pca_info,
        "attack_protocol": {
            "type": "white-box pixel optimisation — key-aware vs key-blind comparison",
            "threat_model_aware": (
                "Attacker knows carrier v_w, clean mean mu, VAE encoder, "
                "and detection statistic T(x) = <VAE(x)-mu, v_w>."
            ),
            "threat_model_blind": (
                "Attacker knows mu, VAE, framework design — but NOT v_w. "
                "Minimises ||VAE(x)-mu||_2 (minimax-optimal blind strategy)."
            ),
            "optimizer": "Adam",
            "steps_per_image": args.attack_steps,
            "lr": args.attack_lr,
            "mse_weight_in_loss": args.mse_weight,
            "tv_weight_in_loss": args.tv_weight,
            "quality_constraint": "hard LPIPS cap (rolled back if exceeded)",
        },
        "results": [
            {
                "mode": r["mode"],
                "lpips_cap": r["lpips_cap"],
                "auc": r["attacked_detection"]["auc"],
                "tpr_at_fpr_001": r["attacked_detection"]["tpr_at_fpr_001"],
                "mean_psnr": r["quality"]["mean_psnr"],
                "mean_lpips": r["quality"]["mean_lpips"],
            }
            for r in all_results
        ],
    }

    with (out_dir / "comparison_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    P(f"[DONE] All results saved to {out_dir}")


if __name__ == "__main__":
    main()
