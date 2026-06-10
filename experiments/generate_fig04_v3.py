"""Render fig04_v3_low_wr_frontier.pdf/png.

Frontier feasibility plot using `table_11_headline_sota_full.csv` (already covers
celeba + wikiart in 900+ rows). Pokemon rows will be picked up automatically once
the new pokemon sweep finishes and the table is regenerated.

Layers per dataset panel:
  1. Empirical frontier curve per n_query (50/100/200): smallest rho with
     TPR@5%FPR >= target across mean/top20/mixture detectors.
  2. Information-theoretic forbidden region E[n_wm] = 5/n_ft (dotted).
  3. (Optional) Welch SNR theoretical lower bound — disabled when bisect data
     is missing for the dataset.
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
    "axes.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": PALETTE["ink"],
    "axes.labelcolor": PALETTE["ink"],
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7,
    "legend.frameon": False,
    "savefig.bbox": "tight",
    "savefig.facecolor": PALETTE["bg"],
    "axes.facecolor": PALETTE["bg"],
    "figure.facecolor": PALETTE["bg"],
    "grid.color": PALETTE["grid"],
})


def to_float(x: Any, d: float = float("nan")) -> float:
    try:
        return float(x)
    except Exception:
        return d


def to_int(x: Any, d: int = 0) -> int:
    try:
        return int(float(x))
    except Exception:
        return d


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open() as f:
        return list(csv.DictReader(f))


def empirical_min_rho(rows: List[Dict[str, str]], dataset: str, n_q: int,
                      n_ft: int, target: float,
                      detectors: List[str]) -> float:
    """Smallest rho where any detector achieves TPR@5% >= target."""
    cell = [r for r in rows
            if r["dataset"] == dataset
            and to_int(r["n_ft"]) == n_ft
            and to_int(r["n_query"]) == n_q
            and r["detector"] in detectors]
    if not cell:
        return float("nan")
    best_per_rho: Dict[float, float] = {}
    for r in cell:
        wr = to_float(r["wr_target"])
        tpr = to_float(r["tpr_at_fpr_005"])
        if not math.isnan(wr) and not math.isnan(tpr):
            best_per_rho[wr] = max(best_per_rho.get(wr, -1.0), tpr)
    rhos = sorted(best_per_rho.keys())
    if not rhos:
        return float("nan")
    passing = [r for r in rhos if best_per_rho[r] >= target]
    return min(passing) if passing else float("nan")


def render(rows: List[Dict[str, str]], target: float = 0.95,
           n_q_list: List[int] = (50, 100, 200),
           detectors: List[str] = ("mean", "top10", "top20", "mixture"),
           tag: str = "fig04_v3_low_wr_frontier") -> None:
    datasets = sorted({r["dataset"] for r in rows})
    fig, axes = plt.subplots(1, len(datasets),
                             figsize=(4.6 * len(datasets), 3.8),
                             sharey=False)
    if len(datasets) == 1:
        axes = [axes]
    nq_colors = ["#4C7B9C", "#7AA3C2", "#A6826E"]
    nq_markers = ["o", "s", "D"]

    for ax, ds in zip(axes, datasets):
        ds_n_fts = sorted({to_int(r["n_ft"]) for r in rows if r["dataset"] == ds})
        forbidden = [500.0 / n for n in ds_n_fts]
        ax.plot(ds_n_fts, forbidden, color=PALETTE["warn"], linestyle=":",
                lw=1.0, label="$E[n_{wm}]=5$ floor")

        for qi, n_q in enumerate(n_q_list):
            xs = ds_n_fts
            ys = [empirical_min_rho(rows, ds, n_q, n, target, list(detectors))
                  for n in xs]
            ys_pct = [v * 100 if not math.isnan(v) else float("nan") for v in ys]
            color = nq_colors[qi % len(nq_colors)]
            marker = nq_markers[qi % len(nq_markers)]
            ax.plot(xs, ys_pct, color=color, marker=marker, lw=1.6,
                    label=f"$n_q={n_q}$ empirical")

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Fine-tune dataset size $n_{ft}$")
        ax.set_ylabel("Minimum detectable WR (%)")
        ax.set_title(f"{ds.title()} — feasibility frontier "
                     f"(TPR@5%FPR ≥ {target})", color=PALETTE["ink"])
        ax.grid(True, which="both", linestyle="--", alpha=0.5)
        ax.legend(loc="upper right", fontsize=7)

    fig.suptitle(
        f"Low-WR feasibility frontier (target TPR@5%FPR ≥ {target}); "
        "dotted = info-theoretic floor $E[n_{wm}]=5$.",
        fontsize=10, color=PALETTE["ink"],
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIGS / f"{tag}.pdf")
    fig.savefig(FIGS / f"{tag}.png", dpi=200)
    plt.close(fig)
    print(f"[fig04_v3] -> {FIGS / (tag + '.png')}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",
                        default=str(TABLES / "table_11_headline_sota_full.csv"))
    parser.add_argument("--target", type=float, default=0.95)
    parser.add_argument("--n-query", nargs="+", type=int, default=[50, 100, 200])
    parser.add_argument("--tag", default="fig04_v3_low_wr_frontier")
    args = parser.parse_args()
    rows = read_csv(Path(args.input))
    if not rows:
        print(f"[fig04_v3] empty input: {args.input}")
        return
    render(rows, target=args.target, n_q_list=args.n_query, tag=args.tag)


if __name__ == "__main__":
    main()
