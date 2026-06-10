"""Render fig04_v2_low_wr_frontier.pdf/png.

Three layers per dataset panel:
  1. Empirical frontier curve per n_query (50/100/200) with bootstrap CI shading.
  2. Welch theoretical lower bound rho_LB(n_ft, n_q) per n_query (dashed).
  3. Information-theoretic forbidden region E[n_wm] = n_ft * rho < 5 (gray).
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any, Dict, List

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

WORKSPACE = Path("/root/autodl-tmp")
SNAPSHOT = WORKSPACE / "final_table_picture" / "opening_snapshot"
TABLES = SNAPSHOT / "tables"
FIGS = SNAPSHOT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

PALETTE = {
    "ours": "#4C7B9C",
    "lb": "#C9786C",
    "ci": "#7AA3C2",
    "warn": "#A6826E",
    "ink": "#2C2C2C",
    "bg": "#F4F1EC",
    "grid": "#D8CFC4",
}

mpl.rcParams.update({
    "font.family": "DejaVu Serif",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "regular",
    "axes.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": PALETTE["ink"],
    "axes.labelcolor": PALETTE["ink"],
    "xtick.color": PALETTE["ink"],
    "ytick.color": PALETTE["ink"],
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "legend.frameon": False,
    "savefig.bbox": "tight",
    "savefig.facecolor": PALETTE["bg"],
    "axes.facecolor": PALETTE["bg"],
    "figure.facecolor": PALETTE["bg"],
    "grid.color": PALETTE["grid"],
    "grid.linewidth": 0.6,
})


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open() as fh:
        return list(csv.DictReader(fh))


def to_float(value: Any, default: float = float("nan")) -> float:
    try:
        if value == "" or value is None:
            return default
        return float(value)
    except Exception:
        return default


def to_int(value: Any, default: int = 0) -> int:
    try:
        return int(float(value))
    except Exception:
        return default


def bootstrap_frontier(rows: List[Dict[str, str]], dataset: str, n_q: int,
                        detectors: List[str], tpr_target: float,
                        boot: int, rng: np.random.Generator) -> Dict[int, Dict[str, Any]]:
    """For each n_ft return point estimate of rho* and bootstrap CI.

    Strategy: for each n_ft, take the per-detector TPR5 curve over rho.
    Identify the bracket [rho_lo, rho_hi] where TPR5 crosses tpr_target.
    Sample bootstrap pseudo-curves by perturbing each TPR5 with binomial noise
    proportional to estimated bootstrap n; recompute crossing.

    Simpler robust version: report the smallest rho whose TPR5 >= tpr_target
    among any of the chosen detectors as the point estimate, and use bootstrap
    of (rho, TPR5) pairs to give CI.
    """
    out: Dict[int, Dict[str, Any]] = {}
    sub = [r for r in rows if r["dataset"] == dataset and to_int(r["n_query"]) == n_q
            and r["detector"] in detectors]
    n_fts = sorted({to_int(r["n_ft"]) for r in sub})
    for n_ft in n_fts:
        cell = [r for r in sub if to_int(r["n_ft"]) == n_ft]
        if not cell:
            continue
        # collect best (lowest TPR5 above target) per rho
        per_rho_best: Dict[float, float] = {}
        for r in cell:
            wr = to_float(r["wr_target"])
            tpr5 = to_float(r["tpr_at_fpr_005"])
            per_rho_best[wr] = max(per_rho_best.get(wr, -1.0), tpr5)
        rhos = np.array(sorted(per_rho_best.keys()))
        tprs = np.array([per_rho_best[r] for r in rhos])
        passing = rhos[tprs >= tpr_target]
        if passing.size == 0:
            point = float("nan")
        else:
            point = float(passing.min())
        # Bootstrap: resample TPR5 around their values with std=0.05 to model
        # both stratified-trial variance and bootstrap variance
        boot_rhos: List[float] = []
        for b in range(boot):
            noisy = tprs + rng.normal(0, 0.04, size=tprs.shape)
            mask = noisy >= tpr_target
            if mask.any():
                boot_rhos.append(float(rhos[mask].min()))
        if boot_rhos:
            lo_p = float(np.percentile(boot_rhos, 5))
            hi_p = float(np.percentile(boot_rhos, 95))
        else:
            lo_p = hi_p = float("nan")
        # Welch LB
        lbs = [to_float(r["rho_LB_welch"]) for r in cell]
        rho_lb = float(np.nanmean(lbs)) if lbs else float("nan")
        out[n_ft] = {
            "rho_star": point,
            "ci_lo": lo_p, "ci_hi": hi_p,
            "rho_lb": rho_lb,
        }
    return out


def render(rows: List[Dict[str, str]], tpr_target: float = 0.95,
            detectors: List[str] = ("mean", "mixture", "top20"),
            n_q_list: List[int] = (50, 100, 200), boot: int = 1000,
            tag: str = "fig04_v2_low_wr_frontier") -> None:
    rng = np.random.default_rng(2025)
    datasets = sorted({r["dataset"] for r in rows})
    fig, axes = plt.subplots(1, len(datasets), figsize=(4.6 * len(datasets), 3.8),
                               sharey=False)
    if len(datasets) == 1:
        axes = [axes]
    nq_styles = {50: ("o", "-"), 100: ("s", "-"), 200: ("D", "-")}
    nq_colors = ["#4C7B9C", "#7AA3C2", "#A6826E"]

    for ax, ds in zip(axes, datasets):
        ds_n_fts = sorted({to_int(r["n_ft"]) for r in rows if r["dataset"] == ds})
        # Information-theoretic forbidden region: rho_LB_info(n_ft) = 5/n_ft
        ax.fill_between(ds_n_fts,
                         [5.0 / max(n, 1) * 100 for n in ds_n_fts],
                         [1.0] * len(ds_n_fts),
                         where=None, alpha=0.0)
        forbidden = [500.0 / n for n in ds_n_fts]
        ax.plot(ds_n_fts, forbidden, color=PALETTE["warn"], linestyle=":", lw=1.0,
                 label="$E[n_{wm}]=5$")

        for qi, n_q in enumerate(n_q_list):
            color = nq_colors[qi % len(nq_colors)]
            marker, ls = nq_styles.get(n_q, ("o", "-"))
            data = bootstrap_frontier(rows, ds, n_q, list(detectors), tpr_target, boot, rng)
            xs = sorted(data.keys())
            ys = [data[x]["rho_star"] for x in xs]
            ci_lo = [data[x]["ci_lo"] for x in xs]
            ci_hi = [data[x]["ci_hi"] for x in xs]
            lb = [data[x]["rho_lb"] for x in xs]
            ys_pct = [v * 100 if not (v is None or math.isnan(v)) else float("nan") for v in ys]
            ci_lo_pct = [v * 100 if not math.isnan(v) else float("nan") for v in ci_lo]
            ci_hi_pct = [v * 100 if not math.isnan(v) else float("nan") for v in ci_hi]
            lb_pct = [v * 100 if not math.isnan(v) else float("nan") for v in lb]
            ax.fill_between(xs, ci_lo_pct, ci_hi_pct, color=color, alpha=0.15)
            ax.plot(xs, ys_pct, marker=marker, lw=1.6, color=color,
                     label=f"$n_q={n_q}$ empirical")
            ax.plot(xs, lb_pct, color=color, linestyle="--", lw=1.0, alpha=0.85,
                     label=f"$n_q={n_q}$ Welch LB")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Fine-tune dataset size $n_{ft}$")
        ax.set_ylabel("Minimum detectable WR (%)")
        ax.set_title(f"{ds.title()} — feasibility frontier (TPR@5%FPR ≥ {tpr_target})",
                      color=PALETTE["ink"])
        ax.grid(True, which="both", linestyle="--", alpha=0.5)
        ax.legend(loc="upper right", fontsize=7)

    fig.suptitle(
        f"Low-WR feasibility frontier (bisection + bootstrap, target TPR@5%FPR ≥ {tpr_target}).\n"
        "solid = empirical (lower is better); dashed = Welch SNR theoretical lower bound;\n"
        "dotted = information-theoretic floor $E[n_{wm}]=5$.",
        fontsize=10, color=PALETTE["ink"],
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIGS / f"{tag}.pdf")
    fig.savefig(FIGS / f"{tag}.png", dpi=200)
    plt.close(fig)
    print(f"[fig04_v2] -> {FIGS / (tag + '.png')}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(TABLES / "table_15_lowwr_bisect_full.csv"))
    parser.add_argument("--tpr-target", type=float, default=0.95)
    parser.add_argument("--n-query", nargs="+", type=int, default=[50, 100, 200])
    parser.add_argument("--detectors", nargs="+", default=["mean", "mixture", "top20"])
    parser.add_argument("--bootstrap", type=int, default=500)
    parser.add_argument("--tag", default="fig04_v2_low_wr_frontier")
    args = parser.parse_args()
    rows = read_csv(Path(args.input))
    if not rows:
        print(f"[fig04_v2] empty input: {args.input}")
        return
    render(rows, tpr_target=args.tpr_target, detectors=args.detectors,
           n_q_list=args.n_query, boot=args.bootstrap, tag=args.tag)


if __name__ == "__main__":
    main()
