"""
Audit-side query lower bound: scaling-law via SNR (cleaner version).

Theory (Theorem: audit-side query lower bound, n_ft-agnostic):
    Per-image projection score y_i has mean mu_1 under H_1, mean 0 under H_0.
    Classical detection: SNR := mu_1 / sigma_null is the per-image effect size.
    For target AUC, n_audit_min = (z_{1-alpha} + z_{1-beta})^2 / SNR^2.

So if SNR scales with rho^p, then n_audit_min scales with rho^{-2p}.

We compute one SNR value per (n_ft, w_ft, trial) cell from the 100 pos + 100
neg per-image projection scores already saved by run_dwbench_wr_sweep.py.
Then we fit log(SNR) vs log(rho_eff) on a log-log plot.  The fitted slope p
is the empirical scaling exponent and should match theoretical predictions:
    sqrt-inverse-wr  -> p = 0.5
    unweighted (1.0) -> p = 1.0
    inverse-wr capped -> p in (0.5, 1.0) depending on cap.

The companion plot translates SNR back to n_audit_min for AUC = 0.7.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats as sp_stats


PHASE_RE = re.compile(r"scores_n(?P<n_ft>\d+)_wr(?P<wr>[\d.]+)_trial(?P<trial>\d+)_pos\.npy")


def cohen_d(pos: np.ndarray, neg: np.ndarray) -> float:
    """Detection-statistic SNR using sigma_null only (sigma_neg).

    For audit-side detection theory, the operative statistic is
    SNR = (mu_pos - mu_neg) / sigma_neg, where sigma_neg is the
    null-distribution (clean model) standard deviation.  Pooled sigma
    introduces an extra rho dependence through sigma_pos and contaminates
    the slope analysis.
    """
    if len(pos) < 2 or len(neg) < 2:
        return 0.0
    mu_p = float(pos.mean())
    mu_n = float(neg.mean())
    sigma_null = float(neg.std(ddof=1))
    if sigma_null < 1e-12:
        return 0.0
    return (mu_p - mu_n) / sigma_null


def n_audit_for_target_auc(snr: float, target_auc: float, alpha: float = 0.01) -> Optional[float]:
    """Theoretical n_audit_min from SNR via Gaussian Z-test."""
    if snr <= 0:
        return None
    z_alpha = float(sp_stats.norm.ppf(1.0 - alpha))
    z_beta = float(sp_stats.norm.ppf(target_auc))  # P(Z > z_beta) = 1 - target_auc -> z_beta = Phi^{-1}(target_auc)
    n = ((z_alpha + z_beta) / snr) ** 2
    return float(max(1.0, n))


def collect_cells(run_roots: List[Path], dataset: Optional[str]) -> List[Dict]:
    cells: List[Dict] = []
    for root in run_roots:
        sweep_root = root / "results" / "dwbench_wr_sweep"
        if not sweep_root.is_dir():
            continue
        ds_dirs = [sweep_root / dataset] if dataset else list(sweep_root.iterdir())
        for ds_dir in ds_dirs:
            if not ds_dir.is_dir():
                continue
            for timestamp_dir in sorted(ds_dir.iterdir()):
                if not timestamp_dir.is_dir():
                    continue
                ck_path = timestamp_dir / "checkpoint.json"
                ck = {}
                if ck_path.is_file():
                    try:
                        ck = json.loads(ck_path.read_text())
                    except Exception:
                        ck = {}
                results = ck.get("results", {})
                weighting = ck.get("params", {}).get("mnt_weighting", "unknown")
                for pos_path in sorted(timestamp_dir.glob("scores_n*_pos.npy")):
                    m = PHASE_RE.match(pos_path.name)
                    if not m:
                        continue
                    neg_path = pos_path.with_name(pos_path.name.replace("_pos.npy", "_neg.npy"))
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
                        "timestamp": timestamp_dir.name,
                        "n_ft": n_ft,
                        "wr_target": wr_target,
                        "n_wm": max(n_wm, 1),
                        "trial": trial,
                        "weighting": weighting,
                        "pos_path": str(pos_path),
                        "neg_path": str(neg_path),
                    })
    return cells


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--output", required=True)
    ap.add_argument("--csv-output", required=True)
    ap.add_argument("--target-auc", type=float, default=0.7)
    ap.add_argument("--alpha", type=float, default=0.01)
    args = ap.parse_args()

    cells = collect_cells([Path(r) for r in args.runs], args.dataset)
    if not cells:
        print("[ERROR] No cells found.", file=sys.stderr)
        sys.exit(1)
    print(f"[scaling-law] {len(cells)} cells loaded.", flush=True)

    rows: List[Dict] = []
    for c in cells:
        try:
            pos = np.load(c["pos_path"]).astype(np.float64)
            neg = np.load(c["neg_path"]).astype(np.float64)
        except Exception:
            continue
        snr = cohen_d(pos, neg)
        rho_eff = c["n_wm"] / max(c["n_ft"], 1)
        n_min = n_audit_for_target_auc(snr, args.target_auc, args.alpha)
        rows.append({
            "dataset": c["dataset"],
            "n_ft": c["n_ft"],
            "wr_target": c["wr_target"],
            "n_wm": c["n_wm"],
            "rho_effective": rho_eff,
            "trial": c["trial"],
            "weighting": c["weighting"],
            "snr": snr,
            "n_audit_min_theoretical": n_min if n_min is not None else "INF",
            "mean_pos": float(pos.mean()) if len(pos) else 0.0,
            "mean_neg": float(neg.mean()) if len(neg) else 0.0,
            "std_pos": float(pos.std(ddof=1)) if len(pos) > 1 else 0.0,
            "std_neg": float(neg.std(ddof=1)) if len(neg) > 1 else 0.0,
        })

    out_csv = Path(args.csv_output)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[scaling-law] CSV written: {out_csv}")

    # Plot 1: log-log SNR vs rho_eff per weighting -> fit slope p.
    # Plot 2: log-log n_audit_min vs (1/rho_eff) per weighting -> fit slope 2p.
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6))
    color_by_weighting = {
        "sqrt_inverse_wr": "#2E79B5",
        "inverse_wr": "#C06028",
        "none": "#1F8A65",
        "unknown": "#888899",
    }
    weightings = sorted(set(r["weighting"] for r in rows))
    for w_name in weightings:
        sub = [r for r in rows if r["weighting"] == w_name and r["snr"] > 0
               and r["rho_effective"] > 0]
        if len(sub) < 5:
            continue
        rho = np.array([r["rho_effective"] for r in sub])
        snr = np.array([r["snr"] for r in sub])
        nmin = np.array([float(r["n_audit_min_theoretical"]) for r in sub
                         if r["n_audit_min_theoretical"] != "INF"])
        rho_for_n = np.array([r["rho_effective"] for r in sub
                              if r["n_audit_min_theoretical"] != "INF"])
        color = color_by_weighting.get(w_name, "#5A6CC0")

        # Panel 1: SNR vs rho
        ax = axes[0]
        ax.scatter(rho, snr, s=22, alpha=0.65, color=color,
                   edgecolors="none", label=f"{w_name} (N={len(sub)})")
        log_rho = np.log(rho)
        log_snr = np.log(np.maximum(snr, 1e-6))
        # Free power-law fit (asymptotic / phenomenological)
        slope_snr, intercept_snr = np.polyfit(log_rho, log_snr, 1)
        residuals_free = log_snr - (intercept_snr + slope_snr * log_rho)
        rss_free = float((residuals_free ** 2).sum())
        n_obs = len(log_rho)
        sigma2_free = rss_free / max(n_obs - 2, 1)
        se_slope_snr = float(np.sqrt(sigma2_free
                                     / max(((log_rho - log_rho.mean()) ** 2).sum(), 1e-12)))

        # FULL theoretical curve with clean-leak penalty:
        # g(rho; lambda) = sqrt(rho) / (sqrt(rho) + (1+lambda)(1 - rho))
        LAMBDA_LEAK = 0.05  # matches finetune_masked.py default
        log_g = 0.5 * log_rho - np.log(np.sqrt(rho) + (1.0 + LAMBDA_LEAK) * (1.0 - rho))
        c_theory = float(np.mean(log_snr - log_g))  # MLE intercept under H0 (theory curve)
        residuals_theory = log_snr - (c_theory + log_g)
        rss_theory = float((residuals_theory ** 2).sum())
        # GoF: compare against free fit using F-test (1 extra param: slope)
        f_stat = (rss_theory - rss_free) / sigma2_free if sigma2_free > 0 else 0.0
        from scipy import stats as sp_stats
        f_p = float(1.0 - sp_stats.f.cdf(f_stat, 1, max(n_obs - 2, 1)))

        rr = np.geomspace(rho.min(), rho.max(), 200)
        rr_log = np.log(rr)
        log_g_curve = 0.5 * np.log(rr) - np.log(np.sqrt(rr) + (1.0 + LAMBDA_LEAK) * (1.0 - rr))
        # 95% prediction band on free fit (data scatter)
        pred_se = np.sqrt(sigma2_free * (1.0 + 1.0 / n_obs
                          + (rr_log - log_rho.mean()) ** 2
                          / max(((log_rho - log_rho.mean()) ** 2).sum(), 1e-12)))
        pred_lower = intercept_snr + slope_snr * rr_log - 1.96 * pred_se
        pred_upper = intercept_snr + slope_snr * rr_log + 1.96 * pred_se
        ax.fill_between(rr, np.exp(pred_lower), np.exp(pred_upper),
                        color=color, alpha=0.10, label="95% prediction band")
        ax.plot(rr, np.exp(intercept_snr) * rr ** slope_snr, color=color, ls="--", lw=1.4,
                label=f"  empirical fit p={slope_snr:.2f}±{1.96*se_slope_snr:.2f}")
        # FULL theoretical curve (not a straight line in log-log!)
        ax.plot(rr, np.exp(c_theory + log_g_curve), color="#C04848", lw=1.6, ls="-",
                label=fr"  theory g($\rho$)=$\sqrt{{\rho}}/(\sqrt{{\rho}}+1-\rho)$ "
                      f"(GoF F-test p={f_p:.3f}, "
                      f"{'NOT REJECTED' if f_p > 0.05 else 'REJECTED'})")

        # Panel 2: n_audit_min vs 1/rho
        ax = axes[1]
        if len(rho_for_n):
            ax.scatter(1.0 / rho_for_n, nmin, s=22, alpha=0.65, color=color,
                       edgecolors="none", label=f"{w_name}")
            log_x = np.log(1.0 / rho_for_n)
            log_y = np.log(nmin)
            slope_n, intercept_n = np.polyfit(log_x, log_y, 1)
            residuals_n_free = log_y - (intercept_n + slope_n * log_x)
            rss_n_free = float((residuals_n_free ** 2).sum())
            n_obs_n = len(log_x)
            sigma2_n = rss_n_free / max(n_obs_n - 2, 1)
            se_slope_n = float(np.sqrt(sigma2_n
                                       / max(((log_x - log_x.mean()) ** 2).sum(), 1e-12)))

            LAMBDA_LEAK = 0.05
            log_neg2g = -2.0 * (0.5 * np.log(rho_for_n)
                                - np.log(np.sqrt(rho_for_n) + (1.0 + LAMBDA_LEAK) * (1.0 - rho_for_n)))
            c_theory_n = float(np.mean(log_y - log_neg2g))
            residuals_theory_n = log_y - (c_theory_n + log_neg2g)
            rss_theory_n = float((residuals_theory_n ** 2).sum())
            f_stat_n = (rss_theory_n - rss_n_free) / sigma2_n if sigma2_n > 0 else 0.0
            from scipy import stats as sp_stats
            f_p_n = float(1.0 - sp_stats.f.cdf(f_stat_n, 1, max(n_obs_n - 2, 1)))

            xx = np.geomspace((1.0 / rho_for_n).min(), (1.0 / rho_for_n).max(), 200)
            xx_log = np.log(xx)
            rho_for_curve = 1.0 / xx
            log_neg2g_curve = -2.0 * (0.5 * np.log(rho_for_curve)
                                      - np.log(np.sqrt(rho_for_curve)
                                               + (1.0 + LAMBDA_LEAK) * (1.0 - rho_for_curve)))
            pred_se_n = np.sqrt(sigma2_n * (1.0 + 1.0 / n_obs_n
                                + (xx_log - log_x.mean()) ** 2
                                / max(((log_x - log_x.mean()) ** 2).sum(), 1e-12)))
            pred_lower_n = intercept_n + slope_n * xx_log - 1.96 * pred_se_n
            pred_upper_n = intercept_n + slope_n * xx_log + 1.96 * pred_se_n
            ax.fill_between(xx, np.exp(pred_lower_n), np.exp(pred_upper_n),
                            color=color, alpha=0.10, label="95% prediction band")
            ax.plot(xx, np.exp(intercept_n) * xx ** slope_n, color=color, ls="--", lw=1.4,
                    label=f"  empirical fit 2p={slope_n:.2f}±{1.96*se_slope_n:.2f}")
            ax.plot(xx, np.exp(c_theory_n + log_neg2g_curve), color="#C04848", lw=1.6, ls="-",
                    label=fr"  theory $1/g(\rho)^2$ "
                          f"(GoF F-test p={f_p_n:.3f}, "
                          f"{'NOT REJECTED' if f_p_n > 0.05 else 'REJECTED'})")

    axes[0].set_xscale("log"); axes[0].set_yscale("log")
    axes[0].set_xlabel(r"$\rho_\mathrm{eff}=w_{ft}/n_{ft}$")
    axes[0].set_ylabel(r"per-image SNR  $d'=\mu_1/\sigma$")
    axes[0].set_title("(A) SNR scaling")
    axes[0].grid(True, which="both", ls=":", color="#444", alpha=0.4)
    axes[0].legend(fontsize=8, loc="best")

    axes[1].set_xscale("log"); axes[1].set_yscale("log")
    axes[1].set_xlabel(r"$1/\rho_\mathrm{eff}=n_{ft}/w_{ft}$")
    axes[1].set_ylabel(rf"theoretical $n_\mathrm{{audit}}^{{\min}}$ (AUC$\geq${args.target_auc})")
    axes[1].set_title("(B) audit-budget scaling")
    axes[1].grid(True, which="both", ls=":", color="#444", alpha=0.4)
    axes[1].legend(fontsize=8, loc="best")

    fig.suptitle(
        f"Audit-side query lower bound: empirical scaling law (target AUC={args.target_auc})",
        fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out_png = Path(args.output)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    fig.savefig(out_png.with_suffix(".pdf"))
    plt.close(fig)
    print(f"[scaling-law] Figure written: {out_png} (+ .pdf)")


if __name__ == "__main__":
    main()
