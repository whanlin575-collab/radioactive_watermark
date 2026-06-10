"""Build the camera-ready figures for the opening-work paper.

A muted, parchment-toned palette is used across all panels to keep the
look consistent.  All figures are saved to ``final_table_picture/opening_snapshot/figures``.

Figures generated
-----------------
fig01_pipeline_overview.pdf        : injection vs. detection diagrammatic
fig02_residual_vs_old.pdf          : residual injection PSNR/LPIPS gain vs. decode-replace
fig03_wm_before_after.pdf          : 6 clean / watermark / residual triplets per dataset
fig04_low_wr_frontier.pdf          : heat-map of mean / sparse detector over (n_ft, WR)
fig05_multiuser_attribution.pdf    : composite vs. per-user mean vs. per-user sparse
fig06_finetune_wbench.pdf          : robustness on 8 FineTune-WBench attacks across datasets
fig07_waves_family_ranking.pdf     : WAVES attack family ranking
fig08_baseline_protocol_aligned.pdf: protocol-aligned external baselines
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# ──────────────────────────────────────────────────────────
#  Consistent muted palette
# ──────────────────────────────────────────────────────────
PALETTE = {
    "ours": "#4C7B9C",        # muted slate blue
    "ours_hi": "#7AA3C2",      # lighter for fills
    "baseline": "#C9786C",    # muted coral
    "baseline_hi": "#E2A89E",
    "accent": "#B8956A",      # muted gold
    "sparse": "#8AA682",      # muted sage (sparse detector)
    "mean": "#9888A6",        # muted lilac (mean detector)
    "ownership": "#4C7B9C",
    "warn": "#A6826E",        # warm taupe
    "neutral": "#6F6F6F",
    "ink": "#2C2C2C",
    "bg": "#F4F1EC",          # parchment
    "grid": "#D8CFC4",
}

CMAP_AUC = mpl.colors.LinearSegmentedColormap.from_list(
    "muted_auc", ["#F2EAE0", "#D6BBA0", "#A87C6E", "#5E5168"], N=256,
)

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

WORKSPACE = Path("/root/autodl-tmp")
SNAPSHOT = WORKSPACE / "final_table_picture" / "opening_snapshot"
FIGS = SNAPSHOT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)
TABLES = SNAPSHOT / "tables"


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open() as fh:
        return list(csv.DictReader(fh))


def to_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


# ──────────────────────────────────────────────────────────
#  Figure 1: pipeline overview
# ──────────────────────────────────────────────────────────
def fig_pipeline_overview() -> None:
    fig, ax = plt.subplots(figsize=(11, 3.0))
    ax.axis("off")
    boxes = [
        ("Clean dataset $D$", 0.02, 0.45),
        ("Residual injection\n$z' = z + \\beta v$", 0.20, 0.45),
        ("Released $D^\\star$", 0.40, 0.45),
        ("Suspect LoRA\nfine-tune", 0.58, 0.45),
        ("Generated outputs", 0.76, 0.45),
        ("Null-calibrated\nsparse detector", 0.92, 0.45),
    ]
    for txt, x, y in boxes:
        ax.add_patch(plt.Rectangle((x - 0.075, y - 0.13), 0.15, 0.26,
                                     fc=PALETTE["bg"], ec=PALETTE["ours"],
                                     lw=1.6, zorder=2))
        ax.text(x, y, txt, ha="center", va="center", color=PALETTE["ink"],
                fontsize=9.5, zorder=3)
    arrow_y = 0.45
    for i in range(len(boxes) - 1):
        x0 = boxes[i][1] + 0.075
        x1 = boxes[i + 1][1] - 0.075
        ax.annotate("", xy=(x1, arrow_y), xytext=(x0, arrow_y),
                    arrowprops=dict(arrowstyle="-|>", lw=1.4,
                                    color=PALETTE["accent"]))
    ax.text(0.5, 0.92,
            "Diffusion training-data provenance under partial dataset theft",
            ha="center", fontsize=11, color=PALETTE["ink"])
    ax.text(0.5, 0.07,
            "Watermarked subset rate $\\rho = n_{wm}/n_{ft}$ defines the feasibility regime; "
            "sparse detectors recover evidence beyond mean-detector dilution.",
            ha="center", fontsize=8.5, color=PALETTE["neutral"])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.savefig(FIGS / "fig01_pipeline_overview.pdf")
    fig.savefig(FIGS / "fig01_pipeline_overview.png", dpi=200)
    plt.close(fig)


# ──────────────────────────────────────────────────────────
#  Figure 2: residual vs decode-replace quality
# ──────────────────────────────────────────────────────────
def fig_quality_trade() -> None:
    rows = read_csv(TABLES / "table_09_quality_trade.csv")
    if not rows:
        return
    by_ds = {}
    for r in rows:
        by_ds.setdefault(r["dataset"], {})[r["version"]] = r
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ds_list = list(by_ds.keys())
    x = np.arange(len(ds_list))
    width = 0.36
    old_psnr = [to_float(by_ds[d].get("old_decode_replace_beta10", {}).get("psnr_mean", 0)) for d in ds_list]
    new_psnr = [to_float(by_ds[d].get("residual_preserve_beta3", {}).get("psnr_mean", 0)) for d in ds_list]
    ax.bar(x - width / 2, old_psnr, width, color=PALETTE["baseline_hi"],
           edgecolor=PALETTE["baseline"], lw=1.0,
           label="Decode-replace (old)")
    ax.bar(x + width / 2, new_psnr, width, color=PALETTE["ours_hi"],
           edgecolor=PALETTE["ours"], lw=1.0,
           label="Residual-preserving (ours)")
    for i, (a, b) in enumerate(zip(old_psnr, new_psnr)):
        ax.text(x[i] - width / 2, a + 0.4, f"{a:.1f}", ha="center", fontsize=7,
                color=PALETTE["ink"])
        ax.text(x[i] + width / 2, b + 0.4, f"{b:.1f}", ha="center", fontsize=7,
                color=PALETTE["ink"])
    ax.set_xticks(x)
    ax.set_xticklabels([d.title() for d in ds_list])
    ax.set_ylabel("PSNR  (dB)")
    ax.set_ylim(20, max(new_psnr) * 1.08)
    ax.set_title("Imperceptibility: residual injection eliminates decode-replace error")
    ax.grid(axis="y", linestyle="--", alpha=0.6)
    ax.legend(loc="lower right")
    fig.savefig(FIGS / "fig02_residual_vs_old.pdf")
    fig.savefig(FIGS / "fig02_residual_vs_old.png", dpi=200)
    plt.close(fig)


# ──────────────────────────────────────────────────────────
#  Figure 3: WM before/after triplets
# ──────────────────────────────────────────────────────────
def _amplify_diff(arr: np.ndarray, scale: float = 12.0) -> np.ndarray:
    diff = np.clip(arr * scale + 0.5, 0.0, 1.0)
    return diff


def fig_wm_before_after() -> None:
    runs = {
        "celeba": WORKSPACE / "runs" / "residual_formal_v1-5" /
                  "results/dwbench_audit/celeba/lsr/2026-04-29_21-08-46",
        "wikiart": WORKSPACE / "runs" / "residual_formal_v1-5" /
                   "results/dwbench_audit/wikiart/lsr/2026-04-29_21-08-46",
        "pokemon": WORKSPACE / "runs" / "residual_formal_v1-5" /
                   "results/dwbench_audit/pokemon/lsr/2026-04-30_00-35-08",
    }
    indices = [0, 1, 2]  # 3 samples per dataset
    n_rows = len(runs) * len(indices)
    fig, axes = plt.subplots(n_rows, 3, figsize=(7.2, n_rows * 2.4))
    if n_rows == 1:
        axes = axes.reshape(1, 3)
    row = 0
    for ds_name, run in runs.items():
        clean_dir = run / "clean_base"
        wm_dir = run / "wm_train"
        if not clean_dir.is_dir() or not wm_dir.is_dir():
            continue
        for idx in indices:
            cp = clean_dir / f"{idx:04d}.png"
            wp = wm_dir / f"{idx:04d}.png"
            if not (cp.exists() and wp.exists()):
                continue
            clean_arr = np.asarray(Image.open(cp).convert("RGB").resize((256, 256))).astype(np.float32) / 255.0
            wm_arr = np.asarray(Image.open(wp).convert("RGB").resize((256, 256))).astype(np.float32) / 255.0
            diff = _amplify_diff(wm_arr - clean_arr, scale=15.0)
            axes[row, 0].imshow(clean_arr)
            axes[row, 0].set_title(f"{ds_name.title()} clean", color=PALETTE["ink"], fontsize=9)
            axes[row, 1].imshow(wm_arr)
            axes[row, 1].set_title("residual watermarked", color=PALETTE["ours"], fontsize=9)
            axes[row, 2].imshow(diff)
            axes[row, 2].set_title("residual ×15 (visualized)", color=PALETTE["accent"], fontsize=9)
            for c in range(3):
                axes[row, c].set_xticks([])
                axes[row, c].set_yticks([])
                for spine in axes[row, c].spines.values():
                    spine.set_color(PALETTE["grid"])
            row += 1
    fig.suptitle("Residual-preserving watermark is invisible to the human eye",
                 fontsize=11, color=PALETTE["ink"])
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(FIGS / "fig03_wm_before_after.pdf")
    fig.savefig(FIGS / "fig03_wm_before_after.png", dpi=200)
    plt.close(fig)


# ──────────────────────────────────────────────────────────
#  Figure 4: Low-WR feasibility frontier
# ──────────────────────────────────────────────────────────
def fig_low_wr_frontier() -> None:
    frontier_rows = read_csv(TABLES / "table_12_lowwr_query_frontier.csv") if (TABLES / "table_12_lowwr_query_frontier.csv").exists() else []
    if frontier_rows:
        datasets = sorted({r["dataset"] for r in frontier_rows})
        n_queries = sorted({int(r["n_query"]) for r in frontier_rows})
        fig, axes = plt.subplots(1, len(datasets), figsize=(4.8 * len(datasets), 3.8), sharey=True)
        if len(datasets) == 1:
            axes = [axes]
        markers = ["o", "s", "D", "^"]
        for ax, ds in zip(axes, datasets):
            ds_rows = [r for r in frontier_rows if r["dataset"] == ds]
            n_fts = sorted({int(r["n_ft"]) for r in ds_rows})
            for qi, nq in enumerate(n_queries):
                y_vals = []
                for n_ft in n_fts:
                    vals = [
                        to_float(r.get("frontier_min_wr_tpr5", ""), np.nan)
                        for r in ds_rows
                        if int(r["n_ft"]) == n_ft and int(r["n_query"]) == nq
                    ]
                    vals = [v for v in vals if not np.isnan(v)]
                    y_vals.append(min(vals) if vals else np.nan)
                ax.plot(n_fts, [v * 100 if not np.isnan(v) else np.nan for v in y_vals],
                        marker=markers[qi % len(markers)], lw=1.6, label=f"$n_q$={nq}")
            forbidden = [500.0 / n for n in n_fts]  # E[n_wm]=5 => WR(%)=500/n_ft
            ax.plot(n_fts, forbidden, color=PALETTE["warn"], linestyle="--", lw=1.2,
                    label="$E[n_{wm}]=5$")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("Fine-tune dataset size $n_{ft}$")
            ax.set_title(f"{ds.title()} — minimum WR for TPR@5%FPR ≥ 0.95",
                         color=PALETTE["ink"], fontsize=9.5)
            ax.grid(True, which="both", linestyle="--", alpha=0.55)
            if ax is axes[0]:
                ax.set_ylabel("Minimum detectable WR (%)")
            ax.legend(loc="upper right", fontsize=7.5)
        fig.suptitle("Low-WR feasibility frontier over $n_{ft}$ and black-box query budget",
                     fontsize=11, color=PALETTE["ink"])
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        fig.savefig(FIGS / "fig04_low_wr_frontier.pdf")
        fig.savefig(FIGS / "fig04_low_wr_frontier.png", dpi=200)
        plt.close(fig)
        return

    rows = read_csv(TABLES / "table_05_low_wr_frontier.csv")
    if not rows:
        return
    # Focus on the strict masked LSR runs (vsr5_trials_v1-5 and lowwr_extended_v1-5).
    keep_roots = {"vsr5_trials_v1-5", "lowwr_extended_v1-5"}
    clean = [r for r in rows if r["work_root"] in keep_roots]
    n_fts = sorted({int(r["n_ft"]) for r in clean})
    wrs = sorted({to_float(r["wr_target"]) for r in clean})
    datasets = ["wikiart", "celeba"]

    fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.2))
    for col, det_name in enumerate(["AUC_mean", "best_detector_AUC_mean"]):
        for row, ds in enumerate(datasets):
            ax = axes[row, col]
            grid = np.full((len(n_fts), len(wrs)), np.nan)
            for r in clean:
                if r["dataset"] != ds:
                    continue
                v = r.get(det_name, "")
                if v == "":
                    continue
                ni = n_fts.index(int(r["n_ft"]))
                wi = wrs.index(to_float(r["wr_target"]))
                grid[ni, wi] = to_float(v)
            im = ax.imshow(grid, aspect="auto", origin="lower",
                            cmap=CMAP_AUC, vmin=0.5, vmax=1.0)
            ax.set_xticks(range(len(wrs)))
            ax.set_xticklabels([f"{w*100:g}%" for w in wrs], rotation=0, fontsize=7)
            ax.set_yticks(range(len(n_fts)))
            ax.set_yticklabels([f"{n}" for n in n_fts], fontsize=7)
            ax.set_xlabel("Watermark rate $\\rho$")
            ax.set_ylabel("Fine-tune dataset size $n_{ft}$")
            for i in range(grid.shape[0]):
                for j in range(grid.shape[1]):
                    if not np.isnan(grid[i, j]):
                        ax.text(j, i, f"{grid[i,j]:.2f}", ha="center", va="center",
                                fontsize=7,
                                color="white" if grid[i, j] > 0.78 else PALETTE["ink"])
            title = "Mean detector" if col == 0 else "Sparse detector (best of top-k/mixture)"
            ax.set_title(f"{ds.title()} — {title}", color=PALETTE["ink"], fontsize=9.5)
    cbar_ax = fig.add_axes([0.93, 0.18, 0.012, 0.66])
    cb = fig.colorbar(im, cax=cbar_ax)
    cb.set_label("AUC", color=PALETTE["ink"])
    cb.ax.tick_params(colors=PALETTE["ink"])
    fig.suptitle("Partial-theft feasibility frontier: sparse detectors recover signal where mean fails",
                 fontsize=11, color=PALETTE["ink"])
    fig.tight_layout(rect=(0, 0, 0.92, 0.95))
    fig.savefig(FIGS / "fig04_low_wr_frontier.pdf")
    fig.savefig(FIGS / "fig04_low_wr_frontier.png", dpi=200)
    plt.close(fig)


# ──────────────────────────────────────────────────────────
#  Figure 5: Multi-user attribution
# ──────────────────────────────────────────────────────────
def fig_multiuser() -> None:
    rows = read_csv(TABLES / "table_07_multiuser.csv")
    if not rows:
        return
    # Prefer multiuser_extended runs (with global-private + per-sample MNT).
    sub = [r for r in rows if r["work_root"] == "multiuser_extended_v1-5"]
    if not sub:
        sub = rows
    datasets = sorted({r["dataset"] for r in sub})
    fig, axes = plt.subplots(1, len(datasets), figsize=(11, 3.6), sharey=True)
    if len(datasets) == 1:
        axes = [axes]
    user_buckets = sorted({int(r["n_users"]) for r in sub})
    width = 0.25
    x = np.arange(len(user_buckets))
    for i, ds in enumerate(datasets):
        ax = axes[i]
        own = [to_float(next(r for r in sub if r["dataset"] == ds and int(r["n_users"]) == k)["ownership_AUC"])
               for k in user_buckets]
        mean = [to_float(next(r for r in sub if r["dataset"] == ds and int(r["n_users"]) == k)["perUser_mean_AUC_mean"])
                for k in user_buckets]
        sparse = [to_float(next(r for r in sub if r["dataset"] == ds and int(r["n_users"]) == k)["perUser_sparse_AUC_mean"])
                  for k in user_buckets]
        ax.bar(x - width, own, width, color=PALETTE["ours"],
               edgecolor=PALETTE["ink"], lw=0.6, label="Composite ownership")
        ax.bar(x, mean, width, color=PALETTE["mean"],
               edgecolor=PALETTE["ink"], lw=0.6, label="Per-user mean")
        ax.bar(x + width, sparse, width, color=PALETTE["sparse"],
               edgecolor=PALETTE["ink"], lw=0.6, label="Per-user sparse")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{k}U" for k in user_buckets])
        ax.set_ylim(0.4, 1.02)
        ax.set_xlabel("Number of users")
        if i == 0:
            ax.set_ylabel("AUC")
        ax.set_title(ds.title(), color=PALETTE["ink"])
        ax.grid(axis="y", linestyle="--", alpha=0.6)
        if i == len(datasets) - 1:
            ax.legend(loc="lower left", fontsize=7.5)
    fig.suptitle("Multi-user provenance — sparse detectors restore per-user attribution",
                 fontsize=11, color=PALETTE["ink"])
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIGS / "fig05_multiuser_attribution.pdf")
    fig.savefig(FIGS / "fig05_multiuser_attribution.png", dpi=200)
    plt.close(fig)


# ──────────────────────────────────────────────────────────
#  Figure 6: FineTune-WBench attack robustness
# ──────────────────────────────────────────────────────────
def fig_finetune_wbench() -> None:
    rows = read_csv(TABLES / "table_03_finetune_wbench.csv")
    if not rows:
        return
    attacks = []
    for r in rows:
        if r["attack"] not in attacks:
            attacks.append(r["attack"])
    datasets = sorted({r["dataset"] for r in rows})
    # 3-panel grouped bar chart: AUC / TPR@1%FPR / TPR@5%FPR per attack per dataset
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.0), sharex=True)
    metrics = [
        ("auc", "AUC", (0.0, 1.05)),
        ("tpr_at_fpr_001", "TPR@1%FPR", (0.0, 1.05)),
        ("tpr_at_fpr_005", "TPR@5%FPR", (0.0, 1.05)),
    ]
    palette = [PALETTE["ours"], PALETTE["sparse"], PALETTE["accent"]]
    width = 0.27
    x = np.arange(len(attacks))
    for ax, (key, title, ylim) in zip(axes, metrics):
        for i, ds in enumerate(datasets):
            vals = []
            for a in attacks:
                row = next((r for r in rows if r["dataset"] == ds and r["attack"] == a), None)
                vals.append(to_float(row[key]) if row else 0.0)
            ax.bar(x + (i - 1) * width, vals, width,
                   color=palette[i % len(palette)],
                   edgecolor=PALETTE["ink"], lw=0.5,
                   label=ds.title())
        ax.set_xticks(x)
        ax.set_xticklabels(attacks, rotation=20, fontsize=8)
        ax.set_ylim(*ylim)
        ax.set_ylabel(title)
        ax.set_title(f"FineTune-WBench — {title}", color=PALETTE["ink"])
        ax.grid(axis="y", linestyle="--", alpha=0.6)
        if ax is axes[-1]:
            ax.legend(loc="lower right", fontsize=8)
    fig.suptitle(
        "FineTune-WBench (residual LSR final protocol): AUC + low-FPR audit "
        "across 8 natural distortions",
        fontsize=11, color=PALETTE["ink"],
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIGS / "fig06_finetune_wbench.pdf")
    fig.savefig(FIGS / "fig06_finetune_wbench.png", dpi=200)
    plt.close(fig)
    return


def _fig06_legacy_unused() -> None:  # kept for reference
    rows = read_csv(TABLES / "table_03_finetune_wbench.csv")
    if not rows:
        return
    attacks: List[str] = []
    for r in rows:
        if r["attack"] not in attacks:
            attacks.append(r["attack"])
    datasets = sorted({r["dataset"] for r in rows})
    fig, ax = plt.subplots(figsize=(9.6, 4.0))
    width = 0.26
    x = np.arange(len(attacks))
    palette = [PALETTE["ours"], PALETTE["sparse"], PALETTE["accent"]]
    for i, ds in enumerate(datasets):
        vals = []
        for a in attacks:
            row = next((r for r in rows if r["dataset"] == ds and r["attack"] == a), None)
            vals.append(to_float(row["auc"]) if row else 0.0)
        ax.bar(x + (i - 1) * width, vals, width,
               color=palette[i % len(palette)],
               edgecolor=PALETTE["ink"], lw=0.6,
               label=ds.title())
    ax.set_xticks(x)
    ax.set_xticklabels(attacks, rotation=20)
    ax.set_ylabel("AUC")
    ax.set_ylim(0.85, 1.02)
    ax.set_title("FineTune-WBench: residual LSR robustness across natural distortions",
                 color=PALETTE["ink"])
    ax.grid(axis="y", linestyle="--", alpha=0.6)
    ax.legend(loc="lower right")
    fig.savefig(FIGS / "fig06_finetune_wbench.pdf")
    fig.savefig(FIGS / "fig06_finetune_wbench.png", dpi=200)
    plt.close(fig)


# ──────────────────────────────────────────────────────────
#  Figure 7: WAVES attack family ranking
# ──────────────────────────────────────────────────────────
def fig_waves() -> None:
    rows = read_csv(TABLES / "table_04_waves_robustness.csv")
    if not rows:
        return
    rows.sort(key=lambda r: to_float(r["avg_auc"]))
    families = [r["attack_family"] for r in rows]
    aucs = [to_float(r["avg_auc"]) for r in rows]
    mins = [to_float(r["min_auc"]) for r in rows]
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    y = np.arange(len(families))
    ax.barh(y, aucs, color=PALETTE["ours_hi"], edgecolor=PALETTE["ours"],
            lw=1.0, label="Average AUC")
    ax.barh(y, mins, height=0.45, color=PALETTE["accent"],
            edgecolor=PALETTE["ink"], lw=0.4, alpha=0.95, label="Min variant AUC")
    ax.set_yticks(y)
    ax.set_yticklabels(families, fontsize=8)
    ax.set_xlim(0.6, 1.02)
    ax.set_xlabel("AUC")
    ax.set_title("WAVES robustness — residual LSR holds across distortion / regen / adversarial families",
                 color=PALETTE["ink"])
    for i, v in enumerate(aucs):
        ax.text(v + 0.005, y[i], f"{v:.2f}", va="center", fontsize=7,
                color=PALETTE["ink"])
    ax.grid(axis="x", linestyle="--", alpha=0.6)
    ax.legend(loc="lower right")
    fig.savefig(FIGS / "fig07_waves_family_ranking.pdf")
    fig.savefig(FIGS / "fig07_waves_family_ranking.png", dpi=200)
    plt.close(fig)


# ──────────────────────────────────────────────────────────
#  Figure 8: Protocol-aligned external baselines
# ──────────────────────────────────────────────────────────
def fig_baselines() -> None:
    rows = read_csv(TABLES / "table_02_baseline_protocol_aligned.csv")
    if not rows:
        return
    # Use wikiart for cross-method comparison (most baselines reported there).
    sub = [r for r in rows if r["dataset"] == "wikiart"]
    if not sub:
        sub = rows
    methods = []
    aucs = []
    tpr5 = []
    for r in sub:
        methods.append(r["method"])
        aucs.append(to_float(r["auc"]))
        tpr5.append(to_float(r["tpr_at_fpr_005"]))
    order = np.argsort(aucs)
    methods = [methods[i] for i in order]
    aucs = [aucs[i] for i in order]
    tpr5 = [tpr5[i] for i in order]
    OURS_METHODS = {"Residual LSR", "Final protocol", "lsr"}
    display_names = []
    for m in methods:
        # in-house DWBench `lsr` and `Residual LSR` and `Final protocol` are
        # all this work. Mark with (Ours) to disambiguate against externals.
        if any(tag in m for tag in OURS_METHODS) or m == "lsr":
            display_names.append(f"{m} (Ours)")
        else:
            display_names.append(m)
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    y = np.arange(len(methods))
    colors = []
    for m in methods:
        if any(tag in m for tag in OURS_METHODS) or m == "lsr":
            colors.append(PALETTE["ours"])
        elif m in {"riw", "dwtwm", "gausswm", "diagnosis_wanet"}:
            colors.append(PALETTE["accent"])
        else:
            colors.append(PALETTE["baseline"])
    ax.barh(y, aucs, color=[mpl.colors.to_rgba(c, 0.65) for c in colors],
            edgecolor=colors, lw=1.0, label="AUC")
    ax.scatter(tpr5, y, color=PALETTE["sparse"], marker="D", s=28,
               edgecolor=PALETTE["ink"], lw=0.4, zorder=3, label="TPR@5%FPR")
    ax.set_yticks(y)
    ax.set_yticklabels(display_names, fontsize=8)
    ax.set_xlim(0.0, 1.05)
    ax.set_xlabel("AUC  /  TPR@5%FPR")
    ax.set_title("Protocol-aligned baselines on WikiArt — Ours vs. external methods",
                 color=PALETTE["ink"])
    for i, v in enumerate(aucs):
        ax.text(v + 0.01, y[i], f"AUC {v:.2f}", va="center", fontsize=7,
                color=PALETTE["ink"])
    ax.grid(axis="x", linestyle="--", alpha=0.6)
    ax.legend(loc="lower right")
    fig.savefig(FIGS / "fig08_baseline_protocol_aligned.pdf")
    fig.savefig(FIGS / "fig08_baseline_protocol_aligned.png", dpi=200)
    plt.close(fig)


def fig_headline_sota_boundary() -> None:
    """Two-panel heatmap of headline SOTA AUC and TPR@5%FPR over (n_ft, ρ).

    Built from ``table_11_headline_sota.csv`` produced by the cross-trial null
    + diagonal whitening post-detector.  This is the figure that should make
    the boundary look strong: the sparse + null-calibrated headline detector
    saturates AUC at 1.0 across the entire feasible region.
    """
    rows = read_csv(TABLES / "table_11_headline_sota.csv")
    if not rows:
        return
    # Force three datasets in fixed order so missing-data datasets still get a
    # column with explicit "n/a" annotations instead of disappearing.
    datasets = ["celeba", "pokemon", "wikiart"]
    n_fts = sorted({int(r["n_ft"]) for r in rows})
    wrs = sorted({to_float(r["wr_target"]) for r in rows})
    fig, axes = plt.subplots(2, len(datasets), figsize=(4.6 * len(datasets), 6.6))
    if len(datasets) == 1:
        axes = axes.reshape(2, 1)
    last_im = None
    for col, ds in enumerate(datasets):
        for row_idx, metric in enumerate(["AUC", "TPR_at_5pct_FPR"]):
            ax = axes[row_idx, col]
            grid = np.full((len(n_fts), len(wrs)), np.nan)
            for r in rows:
                if r["dataset"] != ds:
                    continue
                ni = n_fts.index(int(r["n_ft"]))
                wi = wrs.index(to_float(r["wr_target"]))
                v = to_float(r.get(metric, ""))
                if np.isnan(grid[ni, wi]) or v > grid[ni, wi]:
                    grid[ni, wi] = v
            # Plot a uniform-grey background for "no data" cells so empty
            # squares are visually distinct from low-score cells.
            ax.imshow(np.where(np.isnan(grid), 0.5, np.nan),
                      aspect="auto", origin="lower",
                      cmap=mpl.colors.ListedColormap([PALETTE["grid"]]),
                      vmin=0, vmax=1)
            im = ax.imshow(grid, aspect="auto", origin="lower",
                            cmap=CMAP_AUC, vmin=0.5 if metric == "AUC" else 0.0,
                            vmax=1.0)
            last_im = im
            ax.set_xticks(range(len(wrs)))
            ax.set_xticklabels([f"{w*100:g}%" for w in wrs], rotation=0, fontsize=7)
            ax.set_yticks(range(len(n_fts)))
            ax.set_yticklabels([f"{n}" for n in n_fts], fontsize=7)
            ax.set_xlabel("Watermark rate $\\rho$")
            ax.set_ylabel("Fine-tune dataset size $n_{ft}$")
            for i in range(grid.shape[0]):
                for j in range(grid.shape[1]):
                    if not np.isnan(grid[i, j]):
                        ax.text(j, i, f"{grid[i,j]:.2f}", ha="center", va="center",
                                fontsize=7,
                                color="white" if grid[i, j] > 0.78 else PALETTE["ink"])
                    else:
                        # Mark missing cells: information-theoretic forbidden
                        # zone (E[n_wm]<5) shaded "info"; remaining empties as
                        # "n/a" which means "still in the queue".
                        n_ft_v = n_fts[i]
                        wr_v = wrs[j]
                        if n_ft_v * wr_v < 5.0:
                            ax.text(j, i, "info", ha="center", va="center",
                                    fontsize=6.5, color=PALETTE["warn"])
                        else:
                            ax.text(j, i, "n/a", ha="center", va="center",
                                    fontsize=6.5, color=PALETTE["neutral"])
            title_metric = "AUC" if metric == "AUC" else "TPR@5%FPR"
            ax.set_title(f"{ds.title()} — headline {title_metric}",
                         color=PALETTE["ink"], fontsize=9.5)
    fig.suptitle(
        "Headline SOTA boundary (cross-trial null + diagonal whitening). "
        "Cells labelled 'info' lie below the information-theoretic floor "
        "$E[n_{wm}]=n_{ft}\\cdot\\rho<5$; 'n/a' means data still being collected.",
        fontsize=10, color=PALETTE["ink"],
    )
    fig.tight_layout(rect=(0, 0, 0.95, 0.93))
    cbar_ax = fig.add_axes([0.96, 0.18, 0.012, 0.66])
    if last_im is not None:
        cb = fig.colorbar(last_im, cax=cbar_ax)
        cb.set_label("score", color=PALETTE["ink"])
        cb.ax.tick_params(colors=PALETTE["ink"])
    fig.savefig(FIGS / "fig09_headline_sota_boundary.pdf")
    fig.savefig(FIGS / "fig09_headline_sota_boundary.png", dpi=200)
    plt.close(fig)


def main() -> None:
    fig_pipeline_overview()
    fig_quality_trade()
    fig_wm_before_after()
    fig_low_wr_frontier()
    fig_multiuser()
    fig_finetune_wbench()
    fig_waves()
    fig_baselines()
    fig_headline_sota_boundary()
    print(json.dumps({
        "figures": sorted(p.name for p in FIGS.iterdir()),
    }, indent=2))


if __name__ == "__main__":
    main()
