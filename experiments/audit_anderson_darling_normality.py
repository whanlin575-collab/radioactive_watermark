"""
P0-#2: Anderson-Darling normality test for the H0 distribution of detection scores.

Audit context (V7):
    Theorem 1 step S1 assumes y_i = <z_i - mu_clean, v> ~ N(0, sigma^2) under H_0.
    This Gaussian assumption was never empirically verified.

What this script does:
    1. Walk all run roots, find every scores_<phase>_neg.npy
    2. For each, run scipy.stats.anderson(scores, dist='norm')
    3. Aggregate: how many cells reject normality at each significance level?
    4. Also report skewness, kurtosis, sample size

Decision (pre-registered):
    - If > 50% of cells reject normality at alpha=0.05 -> H0 Gaussian assumption FAILS
    - If 10-50% reject -> "approximately Gaussian"; standard t-test still OK
    - If < 10% reject -> Gaussian assumption HOLDS

Run-time: ~1 min CPU, no GPU.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy import stats as sp_stats


PHASE_RE = re.compile(r"scores_n(?P<n_ft>\d+)_wr(?P<wr>[\d.]+)_trial(?P<trial>\d+)_neg\.npy")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    cells: List[Dict] = []
    for root in [Path(r) for r in args.runs]:
        for path in root.rglob("scores_n*_wr*_trial*_neg.npy"):
            m = PHASE_RE.match(path.name)
            if not m:
                continue
            try:
                arr = np.load(path).astype(np.float64)
            except Exception as e:
                continue
            if len(arr) < 8:
                continue
            ad = sp_stats.anderson(arr, dist="norm")
            # AD critical values are at sig levels [15%, 10%, 5%, 2.5%, 1%]
            # statistic > critical[i] => reject normality at sig_levels[i]
            sigs = list(ad.significance_level)
            crits = list(ad.critical_values)
            stat = float(ad.statistic)
            rejected_at = None  # smallest alpha where we still reject
            for crit, sig in zip(crits, sigs):
                if stat > crit:
                    rejected_at = float(sig)
            cells.append({
                "run": str(root),
                "phase": path.stem,
                "n_ft": int(m["n_ft"]),
                "wr": float(m["wr"]),
                "trial": int(m["trial"]),
                "n_samples": int(len(arr)),
                "mean": float(arr.mean()),
                "std": float(arr.std(ddof=1)),
                "skewness": float(sp_stats.skew(arr)),
                "kurtosis": float(sp_stats.kurtosis(arr)),
                "AD_statistic": stat,
                "AD_critical_values": crits,
                "AD_significance_levels": sigs,
                "rejected_at_alpha_pct": rejected_at,  # None = not rejected even at 15%
            })
    if not cells:
        print("[ERROR] No cells found", file=sys.stderr)
        sys.exit(1)
    print(f"[AD-normality] tested {len(cells)} cells")

    # Aggregate
    n = len(cells)
    rej_at_5pct = sum(1 for c in cells
                      if c["rejected_at_alpha_pct"] is not None
                      and c["rejected_at_alpha_pct"] <= 5.0)
    rej_at_10pct = sum(1 for c in cells
                       if c["rejected_at_alpha_pct"] is not None
                       and c["rejected_at_alpha_pct"] <= 10.0)
    rej_at_15pct = sum(1 for c in cells
                       if c["rejected_at_alpha_pct"] is not None)
    pct_rej_5 = 100.0 * rej_at_5pct / n
    pct_rej_10 = 100.0 * rej_at_10pct / n
    skews = np.array([c["skewness"] for c in cells])
    kurts = np.array([c["kurtosis"] for c in cells])

    print(f"\n=== Anderson-Darling normality test summary ===")
    print(f"  cells tested:      {n}")
    print(f"  reject @ alpha=15%: {rej_at_15pct} ({100*rej_at_15pct/n:.1f}%)")
    print(f"  reject @ alpha=10%: {rej_at_10pct} ({pct_rej_10:.1f}%)")
    print(f"  reject @ alpha=5%:  {rej_at_5pct} ({pct_rej_5:.1f}%)")
    print(f"  skewness   median={np.median(skews):.3f}, p95=|{np.quantile(np.abs(skews), 0.95):.3f}|")
    print(f"  kurtosis   median={np.median(kurts):.3f}, p95=|{np.quantile(np.abs(kurts), 0.95):.3f}|")

    if pct_rej_5 > 50:
        verdict = "GAUSSIAN_ASSUMPTION_FAILS"
        msg = ">>> H0 Gaussian assumption FAILS. Theorem 1 step S1 must be rephrased."
    elif pct_rej_5 > 10:
        verdict = "APPROXIMATELY_GAUSSIAN"
        msg = ">>> H0 approximately Gaussian; t-test still robust per CLT."
    else:
        verdict = "GAUSSIAN_ASSUMPTION_HOLDS"
        msg = ">>> H0 Gaussian assumption empirically validated."
    print(f"\n  *** VERDICT: {verdict} ***")
    print(f"  {msg}")

    out = {
        "n_cells": n,
        "reject_at_alpha_5pct": rej_at_5pct,
        "reject_at_alpha_5pct_fraction": pct_rej_5 / 100.0,
        "reject_at_alpha_10pct": rej_at_10pct,
        "reject_at_alpha_10pct_fraction": pct_rej_10 / 100.0,
        "skewness_median": float(np.median(skews)),
        "skewness_abs_p95": float(np.quantile(np.abs(skews), 0.95)),
        "kurtosis_median": float(np.median(kurts)),
        "kurtosis_abs_p95": float(np.quantile(np.abs(kurts), 0.95)),
        "verdict": verdict,
        "thresholds": {
            "fails_if_pct_rej_5_gt": 50,
            "approx_if_pct_rej_5_in": "(10, 50]",
            "holds_if_pct_rej_5_le": 10,
        },
        "per_cell": cells[:50],  # keep first 50 for inspection, full set huge
        "n_per_cell_kept": min(50, len(cells)),
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2))
    print(f"\n[AD-normality] saved to {args.output}")


if __name__ == "__main__":
    main()
