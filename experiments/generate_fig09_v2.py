"""fig09_v2: low-WR boundary heatmaps with n_query slicing and information-
theoretic forbidden zone overlay.

Layout: 3 datasets (rows: celeba / pokemon / wikiart) x 3 query budgets
(columns: n_q=50 / 100 / 200). Each panel shows TPR@5%FPR over (n_ft, rho)
grid. Cells in the information-theoretic forbidden zone (E[n_wm]<5) are
shaded with a hatched overlay; cells without data show "n/a".

Source: table_11_headline_sota_full.csv (cross-trial null + diagonal whitening).
Output: fig09_v2_low_wr_boundary_full.{pdf,png}.
"""
from __future__ import annotations

import argparse
import csv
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
    "ink": "#2C2C2C",
    "bg": "#F4F1EC",
    "grid": "#D8CFC4",
    "warn": "#A6826E",
    "neutral": "#6F6F6F",
}


CMAP = mpl.colors.LinearSegmentedColormap.from_list(
    "muted_auc", ["#F2EAE0", "#D6BBA0", "#A87C6E", "#5E5168"], N=256,
)


mpl.rcParams.update({
    "font.family": "DejaVu Serif",
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": PALETTE["ink"],
    "axes.labelcolor": PALETTE["ink"],
    "savefig.bbox": "tight",
    "savefig.facecolor": PALETTE["bg"],
    "axes.facecolor": PALETTE["bg"],
    "figure.facecolor": PALETTE["bg"],
})


def to_float(v: Any, default: float = float("nan")) -> float:
    try:
        if v == "" or v is None:
            return default
        return float(v)
    except Exception:
        return default


def to_int(v: Any, default: int = 0) -> int:
    try:
        return int(float(v))
    except Exception:
        return default


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",
                        default=str(TABLES / "table_11_headline_sota_full.csv"))
    parser.add_argument("--datasets", nargs="+",
                        default=["celeba", "pokemon", "wikiart"])
    parser.add_argument("--query-budgets", nargs="+", type=int,
                        default=[50, 100, 200])
    parser.add_argument("--metric", default="tpr_at_fpr_005",
                        help="Field to plot: tpr_at_fpr_005, tpr_at_fpr_001, auc")
    parser.add_argument("--metric-label", default="TPR@5%FPR")
    parser.add_argument("--detector-pref", nargs="+",
                        default=["mean", "mixture", "top20", "top10"],
                        help="Pick best score across these detectors per cell")
    parser.add_argument("--tag", default="fig09_v2_low_wr_boundary_full")
    args = parser.parse_args()

    if not Path(args.input).exists():
        print(f"[fig09_v2] missing {args.input}")
        return

    rows = list(csv.DictReader(open(args.input)))
    if not rows:
        print(f"[fig09_v2] empty input")
        return

    # Collect axes
    n_fts = sorted({to_int(r["n_ft"]) for r in rows})
    wrs = sorted({to_float(r["wr_target"]) for r in rows})
    datasets = args.datasets
    n_qs = args.query_budgets

    fig, axes = plt.subplots(len(datasets), len(n_qs),
                              figsize=(4.6 * len(n_qs), 3.4 * len(datasets)),
                              sharex=True, sharey=True)
    if len(datasets) == 1:
        axes = np.expand_dims(axes, 0)
    if len(n_qs) == 1:
        axes = np.expand_dims(axes, 1)

    last_im = None
    for ri, ds in enumerate(datasets):
        for ci, n_q in enumerate(n_qs):
            ax = axes[ri, ci]
            grid = np.full((len(n_fts), len(wrs)), np.nan)
            for r in rows:
                if r["dataset"] != ds:
                    continue
                if to_int(r["n_query"]) != n_q:
                    continue
                if r.get("detector") not in args.detector_pref:
                    continue
                ni = n_fts.index(to_int(r["n_ft"]))
                wi = wrs.index(to_float(r["wr_target"]))
                v = to_float(r.get(args.metric, ""))
                if np.isnan(v):
                    continue
                if np.isnan(grid[ni, wi]) or v > grid[ni, wi]:
                    grid[ni, wi] = v
            # Mask for missing cells (no data)
            empty_mask = np.isnan(grid)
            # Information-theoretic forbidden zone: E[n_wm] = n_ft * rho < 5
            forbidden = np.array([
                [n_fts[i] * wrs[j] < 5.0
                 for j in range(len(wrs))]
                for i in range(len(n_fts))
            ])
            # Background: show forbidden cells in light warn color even if no data
            ax.imshow(np.where(forbidden, 0.8, np.nan),
                      aspect="auto", origin="lower",
                      cmap=mpl.colors.ListedColormap([PALETTE["warn"]]),
                      vmin=0, vmax=1, alpha=0.35)
            # Background: empty cells (not forbidden) light grey
            empty_not_forbidden = empty_mask & (~forbidden)
            ax.imshow(np.where(empty_not_forbidden, 0.5, np.nan),
                      aspect="auto", origin="lower",
                      cmap=mpl.colors.ListedColormap([PALETTE["grid"]]),
                      vmin=0, vmax=1)
            im = ax.imshow(grid, aspect="auto", origin="lower",
                            cmap=CMAP, vmin=0.0, vmax=1.0)
            last_im = im
            ax.set_xticks(range(len(wrs)))
            ax.set_xticklabels([f"{w*100:g}%" for w in wrs],
                                rotation=0, fontsize=7)
            ax.set_yticks(range(len(n_fts)))
            ax.set_yticklabels([f"{n}" for n in n_fts], fontsize=7)
            if ri == len(datasets) - 1:
                ax.set_xlabel(r"Watermark rate $\rho$")
            if ci == 0:
                ax.set_ylabel(r"Fine-tune dataset size $n_{ft}$")
            for i in range(grid.shape[0]):
                for j in range(grid.shape[1]):
                    if not np.isnan(grid[i, j]):
                        ax.text(j, i, f"{grid[i,j]:.2f}",
                                ha="center", va="center", fontsize=7,
                                color="white" if grid[i, j] > 0.78
                                              else PALETTE["ink"])
                    elif forbidden[i, j]:
                        ax.text(j, i, "info", ha="center", va="center",
                                fontsize=6.5, color=PALETTE["warn"])
                    else:
                        ax.text(j, i, "n/a", ha="center", va="center",
                                fontsize=6.5, color=PALETTE["neutral"])
            ax.set_title(f"{ds.title()} | $n_q$={n_q}",
                         color=PALETTE["ink"], fontsize=9.5)
    fig.suptitle(
        f"Low-WR boundary ({args.metric_label}) over "
        r"$n_{ft}\times\rho\times n_q$. "
        r"Beige cells: info-theoretic forbidden zone $E[n_{wm}]<5$. "
        r"Grey cells: data not yet collected.",
        fontsize=10, color=PALETTE["ink"],
    )
    fig.tight_layout(rect=(0, 0, 0.95, 0.94))
    cbar_ax = fig.add_axes([0.96, 0.18, 0.012, 0.66])
    if last_im is not None:
        cb = fig.colorbar(last_im, cax=cbar_ax)
        cb.set_label(args.metric_label, color=PALETTE["ink"])
        cb.ax.tick_params(colors=PALETTE["ink"])
    fig.savefig(FIGS / f"{args.tag}.pdf")
    fig.savefig(FIGS / f"{args.tag}.png", dpi=200)
    plt.close(fig)
    print(f"[fig09_v2] -> {FIGS / (args.tag + '.png')}")


if __name__ == "__main__":
    main()
