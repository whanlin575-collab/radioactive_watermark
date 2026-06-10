"""
P0-#1: Split-half validation of Lemma 1.1 to eliminate semi-circular risk.

Audit context (V5):
    Lemma 1.1 claims realized alpha(rho) follows the curve
        g(rho) = sqrt(rho) / (sqrt(rho) + (1 + lambda) * (1 - rho))
    The empirical validation in fig11 used the SAME 209 cells to (a) calibrate
    the intercept c (the multiplicative constant in front of g(rho)) AND
    (b) measure the slope/curvature against g(rho).  This is semi-circular.

What this script does:
    1. Load every available (n_ft, w_ft, trial) cell with its scores_*_pos.npy
       / scores_*_neg.npy and corresponding LoRA b_w (wm_bias.pt) where
       available.
    2. Randomly split the cells into TWO HALVES of equal size (seeded).
    3. On half A, fit the intercept c_A under H0:slope=g(rho) (constrained
       fit) AND the unconstrained free power-law slope p_A.
    4. On half B, do the SAME independent fit.
    5. Compare:
         - p_A vs p_B (if difference > 0.05, semi-circular dependency)
         - c_A vs c_B (if difference > 10%, intercept overfit)
         - Cross-validation: hold out half B, predict using A's fit, compute
           residual MSE.  Compare against single-fit residual MSE.
    6. Output verdict: "circular risk LOW" / "MODERATE" / "HIGH".

Inputs (paths):
    - 4 run roots whose results/dwbench_wr_sweep/<dataset>/<timestamp>/
      contain scores_*.npy and lora_*/lora_weights/wm_bias.pt
    - All these are already on disk; no GPU required.

Decision thresholds (pre-registered, NOT data-derived):
    - |p_A - p_B| > 0.05         -> circular risk HIGH
    - 0.02 <= |diff| <= 0.05      -> circular risk MODERATE
    - |p_A - p_B| < 0.02          -> circular risk LOW
    - |log(c_A) - log(c_B)| > 0.10 -> intercept-overfit risk HIGH

If circular risk is HIGH or intercept overfit, Lemma 1.1's empirical
validation is compromised and the paper must rephrase it as
"observation, not theory-data agreement test".

Run-time: ~10 min CPU (no GPU).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


PHASE_RE = re.compile(r"scores_n(?P<n_ft>\d+)_wr(?P<wr>[\d.]+)_trial(?P<trial>\d+)_pos\.npy")


def cohen_d_signed(pos: np.ndarray, neg: np.ndarray) -> float:
    """SNR using sigma_neg only (matches build_n_audit_scaling_law.py current)."""
    if len(pos) < 2 or len(neg) < 2:
        return 0.0
    sigma_null = float(neg.std(ddof=1))
    if sigma_null < 1e-12:
        return 0.0
    return (float(pos.mean()) - float(neg.mean())) / sigma_null


def collect_cells(run_roots: List[Path]) -> List[Dict]:
    cells: List[Dict] = []
    for root in run_roots:
        sweep_root = root / "results" / "dwbench_wr_sweep"
        if not sweep_root.is_dir():
            continue
        for ds_dir in sweep_root.iterdir():
            if not ds_dir.is_dir():
                continue
            for ts in sorted(ds_dir.iterdir()):
                if not ts.is_dir():
                    continue
                ck_path = ts / "checkpoint.json"
                ck = {}
                if ck_path.is_file():
                    try:
                        ck = json.loads(ck_path.read_text())
                    except Exception:
                        ck = {}
                weighting = ck.get("params", {}).get("mnt_weighting", "unknown")
                results = ck.get("results", {})
                for pos_path in sorted(ts.glob("scores_n*_pos.npy")):
                    m = PHASE_RE.match(pos_path.name)
                    if not m:
                        continue
                    neg_path = pos_path.with_name(pos_path.name.replace("_pos.npy",
                                                                       "_neg.npy"))
                    if not neg_path.is_file():
                        continue
                    n_ft = int(m["n_ft"])
                    wr_target = float(m["wr"])
                    trial = int(m["trial"])
                    phase_key = f"n{n_ft}_wr{wr_target:.4f}_trial{trial}"
                    cell_meta = results.get(phase_key, {})
                    n_wm = int(cell_meta.get("n_wm", round(n_ft * wr_target)))
                    cells.append({
                        "run_root": str(root),
                        "dataset": ds_dir.name,
                        "timestamp": ts.name,
                        "n_ft": n_ft,
                        "wr_target": wr_target,
                        "n_wm": max(n_wm, 1),
                        "rho_eff": max(n_wm, 1) / max(n_ft, 1),
                        "trial": trial,
                        "weighting": weighting,
                        "pos_path": str(pos_path),
                        "neg_path": str(neg_path),
                    })
    return cells


def load_snr(c: Dict) -> float:
    pos = np.load(c["pos_path"]).astype(np.float64)
    neg = np.load(c["neg_path"]).astype(np.float64)
    return cohen_d_signed(pos, neg)


def fit_free_powerlaw(rho: np.ndarray, snr: np.ndarray):
    log_rho = np.log(rho)
    log_snr = np.log(np.maximum(snr, 1e-6))
    slope, intercept = np.polyfit(log_rho, log_snr, 1)
    residuals = log_snr - (intercept + slope * log_rho)
    rss = float((residuals ** 2).sum())
    return slope, intercept, rss


def fit_constrained_g_rho(rho: np.ndarray, snr: np.ndarray, lambda_leak: float = 0.05):
    """Theory: log SNR = log(c) + log(g(rho; lambda)).  Only c is free."""
    log_g = 0.5 * np.log(rho) - np.log(np.sqrt(rho) + (1.0 + lambda_leak) * (1.0 - rho))
    log_snr = np.log(np.maximum(snr, 1e-6))
    log_c = float(np.mean(log_snr - log_g))   # MLE intercept
    residuals = log_snr - (log_c + log_g)
    rss = float((residuals ** 2).sum())
    return log_c, rss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--weighting-filter", default="sqrt_inverse_wr")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--n-bootstrap", type=int, default=1000,
                    help="Repeat split-half resampling this many times.")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    cells_all = collect_cells([Path(r) for r in args.runs])
    cells = [c for c in cells_all if c["weighting"] == args.weighting_filter]
    print(f"[split-half] {len(cells_all)} total cells loaded ({args.weighting_filter}: {len(cells)})")
    if len(cells) < 20:
        print(f"[ERROR] Need at least 20 cells; got {len(cells)}", file=sys.stderr)
        sys.exit(1)

    # Compute SNR per cell once
    print("[split-half] Computing SNR per cell...")
    for c in cells:
        c["snr"] = load_snr(c)

    # Drop cells with non-positive SNR (theoretical curve assumes positive)
    valid = [c for c in cells if c["snr"] > 0 and c["rho_eff"] > 0]
    rho = np.array([c["rho_eff"] for c in valid])
    snr = np.array([c["snr"] for c in valid])
    print(f"[split-half] valid cells with SNR>0: {len(valid)} (range rho=[{rho.min():.3f}, {rho.max():.3f}], "
          f"SNR=[{snr.min():.3f}, {snr.max():.3f}])")

    # --- Single fit on full data (reference baseline) ---
    p_full, c_full, rss_full = fit_free_powerlaw(rho, snr)
    log_c_full_constr, rss_full_constr = fit_constrained_g_rho(rho, snr)
    print(f"\n=== Full-data reference ===")
    print(f"  free power-law:    slope p={p_full:.4f}, log_c={c_full:.4f}, RSS={rss_full:.4f}")
    print(f"  theory g(rho):     log_c={log_c_full_constr:.4f}, RSS={rss_full_constr:.4f}")

    # --- Bootstrap split-half ---
    n = len(valid)
    half = n // 2
    diffs_p = np.empty(args.n_bootstrap, dtype=np.float64)
    diffs_logc = np.empty(args.n_bootstrap, dtype=np.float64)
    pA_arr = np.empty(args.n_bootstrap, dtype=np.float64)
    pB_arr = np.empty(args.n_bootstrap, dtype=np.float64)
    cv_resid_pred = np.empty(args.n_bootstrap, dtype=np.float64)
    cv_resid_self = np.empty(args.n_bootstrap, dtype=np.float64)

    for b in range(args.n_bootstrap):
        idx = rng.permutation(n)
        idx_A = idx[:half]
        idx_B = idx[half:]
        rho_A, snr_A = rho[idx_A], snr[idx_A]
        rho_B, snr_B = rho[idx_B], snr[idx_B]

        p_A, c_A, _ = fit_free_powerlaw(rho_A, snr_A)
        p_B, c_B, _ = fit_free_powerlaw(rho_B, snr_B)

        log_c_A_constr, _ = fit_constrained_g_rho(rho_A, snr_A)
        log_c_B_constr, _ = fit_constrained_g_rho(rho_B, snr_B)

        # Cross-validation: predict B using A's free fit, compute residual MSE
        log_snr_B = np.log(np.maximum(snr_B, 1e-6))
        pred_B_using_A = c_A + p_A * np.log(rho_B)
        cv_resid_pred[b] = float(np.mean((log_snr_B - pred_B_using_A) ** 2))

        # Self-fit residual on B
        p_B_self, c_B_self, rss_B_self = fit_free_powerlaw(rho_B, snr_B)
        cv_resid_self[b] = rss_B_self / max(len(rho_B), 1)

        diffs_p[b] = p_A - p_B
        diffs_logc[b] = log_c_A_constr - log_c_B_constr
        pA_arr[b] = p_A
        pB_arr[b] = p_B

    # --- Summary statistics ---
    p_diff_med = float(np.median(np.abs(diffs_p)))
    p_diff_p95 = float(np.quantile(np.abs(diffs_p), 0.95))
    logc_diff_med = float(np.median(np.abs(diffs_logc)))
    logc_diff_p95 = float(np.quantile(np.abs(diffs_logc), 0.95))
    cv_excess = float(np.mean(cv_resid_pred - cv_resid_self))
    cv_excess_p95 = float(np.quantile(cv_resid_pred - cv_resid_self, 0.95))

    # --- Verdict ---
    if p_diff_med > 0.05:
        slope_verdict = "HIGH"
    elif p_diff_med > 0.02:
        slope_verdict = "MODERATE"
    else:
        slope_verdict = "LOW"
    intercept_verdict = "HIGH" if logc_diff_med > 0.10 else ("MODERATE" if logc_diff_med > 0.05 else "LOW")
    cv_verdict = "HIGH" if cv_excess > 0.10 else ("MODERATE" if cv_excess > 0.03 else "LOW")
    overall = max([slope_verdict, intercept_verdict, cv_verdict],
                  key=lambda v: ["LOW", "MODERATE", "HIGH"].index(v))

    print(f"\n=== Split-half results (n_bootstrap={args.n_bootstrap}) ===")
    print(f"  |p_A - p_B|:     median={p_diff_med:.4f}, p95={p_diff_p95:.4f}  threshold MOD=0.02 / HIGH=0.05")
    print(f"  |logc_A - logc_B|: median={logc_diff_med:.4f}, p95={logc_diff_p95:.4f}  threshold MOD=0.05 / HIGH=0.10")
    print(f"  CV excess (pred-self): mean={cv_excess:.4f}, p95={cv_excess_p95:.4f}  threshold MOD=0.03 / HIGH=0.10")
    print(f"  pA distribution: mean={pA_arr.mean():.4f}, std={pA_arr.std():.4f}")
    print(f"  pB distribution: mean={pB_arr.mean():.4f}, std={pB_arr.std():.4f}")

    print(f"\n=== VERDICT ===")
    print(f"  slope semi-circular risk:   {slope_verdict}")
    print(f"  intercept overfit risk:     {intercept_verdict}")
    print(f"  cross-validation excess:    {cv_verdict}")
    print(f"  *** OVERALL: circular risk {overall} ***")

    if overall == "HIGH":
        print(f"\n  >>> Lemma 1.1's empirical validation is COMPROMISED.")
        print(f"  >>> Recommended action: rephrase Lemma 1.1 in paper as 'observation' not 'validated theorem'.")
    elif overall == "MODERATE":
        print(f"\n  >>> Lemma 1.1 robust but worth a footnote about split-half stability.")
    else:
        print(f"\n  >>> Lemma 1.1's empirical validation passes split-half stability check.")

    out = {
        "n_cells_total": len(cells_all),
        "n_cells_filtered": len(cells),
        "n_cells_valid": len(valid),
        "weighting_filter": args.weighting_filter,
        "full_fit": {
            "free_slope_p": p_full,
            "free_log_c": c_full,
            "free_rss": rss_full,
            "theory_log_c": log_c_full_constr,
            "theory_rss": rss_full_constr,
        },
        "split_half_bootstrap": {
            "n_bootstrap": args.n_bootstrap,
            "p_diff_median_abs": p_diff_med,
            "p_diff_p95_abs": p_diff_p95,
            "logc_diff_median_abs": logc_diff_med,
            "logc_diff_p95_abs": logc_diff_p95,
            "cv_excess_mean": cv_excess,
            "cv_excess_p95": cv_excess_p95,
            "pA_mean": float(pA_arr.mean()),
            "pA_std": float(pA_arr.std()),
            "pB_mean": float(pB_arr.mean()),
            "pB_std": float(pB_arr.std()),
        },
        "thresholds": {
            "slope_diff_moderate": 0.02,
            "slope_diff_high": 0.05,
            "intercept_diff_moderate": 0.05,
            "intercept_diff_high": 0.10,
            "cv_excess_moderate": 0.03,
            "cv_excess_high": 0.10,
        },
        "verdicts": {
            "slope_circular_risk": slope_verdict,
            "intercept_overfit_risk": intercept_verdict,
            "cv_excess_risk": cv_verdict,
            "overall": overall,
        },
        "lemma_11_status":
            "COMPROMISED" if overall == "HIGH"
            else ("FOOTNOTE_NEEDED" if overall == "MODERATE"
                  else "PASSED_SPLIT_HALF"),
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2))
    print(f"\n[split-half] Result saved to {args.output}")


if __name__ == "__main__":
    main()
