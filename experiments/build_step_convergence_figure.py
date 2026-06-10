"""Aggregate step convergence sweep into table_17 + figure.

Reads checkpoints from RADIO_WORK_DIR-style step_conv_v1-5/s{steps}/results/
dwbench_wr_sweep/<dataset>/<ts>/checkpoint.json and produces:
  table_17_step_convergence.csv
  fig10_step_convergence.{pdf,png}
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


WORKSPACE = Path("/root/autodl-tmp")
RUNS = WORKSPACE / "runs"
SNAPSHOT = WORKSPACE / "final_table_picture" / "opening_snapshot"
TABLES = SNAPSHOT / "tables"
FIGS = SNAPSHOT / "figures"
TABLES.mkdir(parents=True, exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)


PALETTE = {
    "celeba": "#4C7B9C",
    "pokemon": "#A6826E",
    "wikiart": "#8AA682",
    "ink": "#2C2C2C",
    "bg": "#F4F1EC",
    "grid": "#D8CFC4",
}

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


def latest_run(parent: Path) -> Path | None:
    if not parent.is_dir():
        return None
    cands = [p for p in parent.iterdir() if p.is_dir() and p.name[:4].isdigit()]
    if not cands:
        return None
    return max(cands, key=lambda p: p.name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(RUNS / "step_conv_v1-5"))
    parser.add_argument("--datasets", nargs="+",
                        default=["celeba", "pokemon", "wikiart"])
    args = parser.parse_args()

    rows: List[Dict[str, Any]] = []
    root = Path(args.root)
    if not root.is_dir():
        raise SystemExit(f"step_conv root missing: {root}")

    for s_dir in sorted(root.glob("s*")):
        if not s_dir.is_dir():
            continue
        try:
            steps = int(s_dir.name[1:])
        except ValueError:
            continue
        for ds in args.datasets:
            run = latest_run(s_dir / "results" / "dwbench_wr_sweep" / ds)
            if run is None:
                continue
            ck = run / "checkpoint.json"
            if not ck.exists():
                continue
            data = json.loads(ck.read_text())
            for phase, payload in (data.get("results", {}) or {}).items():
                if not isinstance(payload, dict) or "metrics" not in payload:
                    continue
                m = payload["metrics"]
                rows.append({
                    "dataset": ds,
                    "total_steps": steps,
                    "trial": payload.get("trial", -1),
                    "n_ft": payload.get("n_ft"),
                    "wr_target": payload.get("wr_target"),
                    "auc": float(m.get("auc", 0.0)),
                    "tpr_at_fpr_001": float(m.get("tpr_at_fpr_001", 0.0)),
                    "tpr_at_fpr_005": float(m.get("tpr_at_fpr_005", 0.0)),
                    "p_value": float(m.get("p_value", 1.0)),
                    "wm_bias_norm": payload.get("wm_bias_norm", float("nan")),
                })
    out_csv = TABLES / "table_17_step_convergence.csv"
    with out_csv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=[
            "dataset", "total_steps", "trial", "n_ft", "wr_target",
            "auc", "tpr_at_fpr_001", "tpr_at_fpr_005", "p_value", "wm_bias_norm",
        ])
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"[step_conv] wrote {out_csv} ({len(rows)} rows)")
    if not rows:
        return

    # Aggregate: per (dataset, steps) compute mean ± std of metrics
    agg: Dict[Any, List[Dict[str, float]]] = {}
    for r in rows:
        key = (r["dataset"], r["total_steps"])
        agg.setdefault(key, []).append(r)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8), sharex=True)
    metrics = [("auc", "AUC"),
               ("tpr_at_fpr_001", "TPR@1%FPR"),
               ("tpr_at_fpr_005", "TPR@5%FPR")]
    for ax, (key, title) in zip(axes, metrics):
        for ds in args.datasets:
            xs = sorted({r["total_steps"] for r in rows if r["dataset"] == ds})
            ys = [float(np.mean([r[key] for r in agg.get((ds, x), [])])) for x in xs]
            yerr = [float(np.std([r[key] for r in agg.get((ds, x), [])])) for x in xs]
            ax.errorbar(xs, ys, yerr=yerr, marker="o", lw=1.6,
                        color=PALETTE.get(ds, "#888"), label=ds.title())
        ax.axvline(1500, color="#A6826E", linestyle=":", alpha=0.6,
                    label="b_w convergence (~1500)")
        ax.set_xscale("log")
        ax.set_xlabel("Total fine-tune steps")
        ax.set_ylabel(title)
        ax.set_title(title)
        ax.grid(True, which="both", linestyle="--", alpha=0.5)
        ax.legend(loc="lower right", fontsize=7)
    fig.suptitle("Step convergence: detection metrics vs total fine-tune steps "
                 "(n_ft=200, WR=1.0, 3 trials)",
                 fontsize=11, color=PALETTE["ink"])
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out_pdf = FIGS / "fig10_step_convergence.pdf"
    out_png = FIGS / "fig10_step_convergence.png"
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f"[step_conv] wrote {out_png}")


if __name__ == "__main__":
    main()
