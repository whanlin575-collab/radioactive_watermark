"""
Leaderboard Generation & Performance vs Quality Visualization
==============================================================

Reads WAVES robustness results and generates:
  1. Watermark Detection Leaderboard (ranked by attack potency)
  2. User Identification Leaderboard
  3. Performance vs Quality 2D plots (WAVES-style)
  4. Attack visualization montage

Usage:
  python run_leaderboard_viz.py
  python run_leaderboard_viz.py --results-dir results/waves_robustness/2026-04-29_*/
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(os.environ.get("RADIO_WORK_DIR", PROJECT_ROOT))

import numpy as np

def P(m): print(m, flush=True)

# ════════════════════════════════════════════════════════════════════
#  WAVES Quality Normalization
# ════════════════════════════════════════════════════════════════════

def normalize_quality(psnr: float, lpips: float = -1) -> float:
    """
    Normalize quality degradation to [0, 1] range (WAVES convention).
    Higher = more degradation.

    WAVES uses multiple metrics (PSNR, SSIM, LPIPS, FID, aesthetics).
    We approximate with PSNR and LPIPS for simplicity.
    """
    if psnr <= 0:
        return 1.0
    psnr_norm = max(0, min(1, 1 - (psnr - 10) / 40))  # 50dB→0, 10dB→1
    if lpips >= 0:
        lpips_norm = max(0, min(1, lpips / 0.5))  # 0→0, 0.5→1
        return (psnr_norm + lpips_norm) / 2
    return psnr_norm


def compute_avg_performance(results: Dict) -> float:
    """Average detection performance across all strength levels."""
    d = results.get("detection", {})
    return d.get("auc", 0)


def compute_q_at_p(attacks_by_name: Dict[str, List[Dict]], threshold: float) -> float:
    """Quality score at given performance threshold (WAVES Q@P metric)."""
    for entry in sorted(attacks_by_name, key=lambda e: e.get("quality_norm", 0)):
        if entry.get("detection", {}).get("auc", 0) <= threshold:
            return entry.get("quality_norm", float("inf"))
    return float("inf")


# ════════════════════════════════════════════════════════════════════
#  Leaderboard Builder
# ════════════════════════════════════════════════════════════════════

def build_leaderboard(results_path: str) -> Tuple[Dict, List[Dict]]:
    """Build WAVES-style leaderboard from results JSON."""
    with open(results_path) as f:
        data = json.load(f)

    baseline = data.get("baseline", {})
    attacks = data.get("attacks", {})

    # Group by attack family
    families: Dict[str, List[Dict]] = {}
    for key, entry in attacks.items():
        if "error" in entry:
            continue
        name = entry.get("attack", key.split("__")[0])
        d = entry.get("detection", {})
        q = entry.get("quality", {})
        q_norm = normalize_quality(q.get("psnr_mean", 0), q.get("lpips_mean", -1))

        row = {
            "key": key,
            "attack": name,
            "variant": entry.get("variant", ""),
            "strength": entry.get("strength_idx", 0),
            "auc": d.get("auc", 0),
            "tpr_001": d.get("tpr_at_fpr_001", 0),
            "tpr_005": d.get("tpr_at_fpr_005", 0),
            "t_stat": d.get("t_statistic", 0),
            "psnr": q.get("psnr_mean", 0),
            "lpips": q.get("lpips_mean", -1),
            "quality_norm": q_norm,
        }
        families.setdefault(name, []).append(row)

    # Per-family summary
    leaderboard = []
    for name, entries in families.items():
        avg_p = np.mean([e["auc"] for e in entries])
        avg_q = np.mean([e["quality_norm"] for e in entries])
        q_07 = compute_q_at_p(entries, 0.7)
        q_04 = compute_q_at_p(entries, 0.4)

        leaderboard.append({
            "attack": name,
            "avg_performance": float(avg_p),
            "avg_quality_deg": float(avg_q),
            "q_at_07p": float(q_07),
            "q_at_04p": float(q_04),
            "n_variants": len(entries),
            "entries": entries,
        })

    leaderboard.sort(key=lambda x: x["avg_performance"])
    for i, entry in enumerate(leaderboard):
        entry["rank"] = i + 1

    return {"baseline": baseline, "params": data.get("params", {})}, leaderboard


def print_detection_leaderboard(meta: Dict, board: List[Dict]):
    """Print WAVES-style detection leaderboard."""
    P(f"\n{'='*90}")
    P(f"  Leaderboard for Watermark Detection — Training Data Provenance (LSR)")
    P(f"{'='*90}")

    baseline = meta.get("baseline", {})
    if baseline:
        P(f"\n  Reference: No-attack baseline AUC={baseline.get('auc', 0):.4f} "
          f"TPR@1%={baseline.get('tpr_at_fpr_001', 0):.2%} "
          f"t={baseline.get('t_statistic', 0):.2f}")

    P(f"\n  {'Rank':>4} | {'Attack':<24} | {'Q@0.7P':>7} | {'Q@0.4P':>7} | {'Avg P':>6} | {'Avg Q':>6} | {'#':>2}")
    P(f"  {'-'*4}-+-{'-'*24}-+-{'-'*7}-+-{'-'*7}-+-{'-'*6}-+-{'-'*6}-+-{'-'*2}")

    for entry in board:
        q07 = f"{entry['q_at_07p']:.3f}" if entry['q_at_07p'] < 100 else "inf"
        q04 = f"{entry['q_at_04p']:.3f}" if entry['q_at_04p'] < 100 else "inf"
        P(f"  {entry['rank']:>4} | {entry['attack']:<24} | {q07:>7} | {q04:>7} | "
          f"{entry['avg_performance']:>6.3f} | {entry['avg_quality_deg']:>6.3f} | {entry['n_variants']:>2}")

    # Detailed per-variant table
    P(f"\n  Detailed results per attack variant:")
    P(f"  {'Attack':<24} | {'Variant':<8} | {'AUC':>6} | {'TPR@1%':>7} | {'t-stat':>7} | {'PSNR':>6} | {'LPIPS':>6}")
    P(f"  {'-'*24}-+-{'-'*8}-+-{'-'*6}-+-{'-'*7}-+-{'-'*7}-+-{'-'*6}-+-{'-'*6}")

    for family in board:
        for e in sorted(family["entries"], key=lambda x: x["strength"]):
            lpips_s = f"{e['lpips']:.4f}" if e['lpips'] >= 0 else "n/a"
            P(f"  {e['attack']:<24} | {e['variant']:<8} | {e['auc']:>6.4f} | "
              f"{e['tpr_001']:>6.2%} | {e['t_stat']:>7.2f} | {e['psnr']:>6.1f} | {lpips_s:>6}")


def generate_plots(meta: Dict, board: List[Dict], output_dir: str):
    """Generate Performance vs Quality plots."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
    except ImportError:
        P("  [WARN] matplotlib not available, skipping plots")
        return

    os.makedirs(output_dir, exist_ok=True)

    # Color scheme by attack category
    color_map = {
        "Dist-": "#1f77b4",
        "DistCom-": "#ff7f0e",
        "Regen-": "#2ca02c",
        "Rinse-": "#d62728",
        "AdvEmb": "#9467bd",
    }
    def get_color(name):
        for prefix, color in color_map.items():
            if name.startswith(prefix):
                return color
        return "#7f7f7f"

    marker_map = {
        "Dist-": "o",
        "DistCom-": "s",
        "Regen-": "^",
        "Rinse-": "D",
        "AdvEmb": "v",
    }
    def get_marker(name):
        for prefix, marker in marker_map.items():
            if name.startswith(prefix):
                return marker
        return "x"

    # Performance vs Quality 2D plot
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))

    for family in board:
        name = family["attack"]
        color = get_color(name)
        marker = get_marker(name)

        qs = [e["quality_norm"] for e in family["entries"]]
        ps = [e["auc"] for e in family["entries"]]

        ax.scatter(qs, ps, c=color, marker=marker, s=80, alpha=0.7, zorder=3,
                   label=name, edgecolors="black", linewidth=0.5)

        if len(qs) > 1:
            order = np.argsort(qs)
            ax.plot([qs[i] for i in order], [ps[i] for i in order],
                    c=color, alpha=0.4, linewidth=1, zorder=2)

    ax.axhline(y=1.0, color="green", linestyle="--", alpha=0.3, label="Perfect Detection")
    ax.axhline(y=0.5, color="red", linestyle="--", alpha=0.3, label="Random Guess")

    ax.set_xlabel("Quality Degradation (normalized, higher = more degradation)", fontsize=12)
    ax.set_ylabel("Detection Performance (AUC)", fontsize=12)
    ax.set_title("Performance vs Quality — WAVES-Style Robustness (Training Data Provenance)", fontsize=14)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.1)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left", fontsize=8, ncol=2)

    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "perf_vs_quality.png"), dpi=150)
    fig.savefig(os.path.join(output_dir, "perf_vs_quality.pdf"))
    plt.close(fig)
    P(f"  Saved perf_vs_quality.png/pdf")

    # Attack potency bar chart
    fig, ax = plt.subplots(1, 1, figsize=(14, 6))
    names = [f["attack"] for f in board]
    avg_ps = [f["avg_performance"] for f in board]
    colors = [get_color(n) for n in names]

    bars = ax.barh(range(len(names)), avg_ps, color=colors, alpha=0.8, edgecolor="black", linewidth=0.5)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlabel("Average Detection AUC (higher = watermark more robust)", fontsize=11)
    ax.set_title("Attack Potency Ranking — LSR Radioactive Watermark", fontsize=13)
    ax.axvline(x=0.5, color="red", linestyle="--", alpha=0.3)
    ax.axvline(x=1.0, color="green", linestyle="--", alpha=0.3)
    ax.set_xlim(0, 1.1)
    ax.invert_yaxis()

    for i, (bar, val) in enumerate(zip(bars, avg_ps)):
        ax.text(val + 0.01, i, f"{val:.3f}", va="center", fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "attack_potency.png"), dpi=150)
    fig.savefig(os.path.join(output_dir, "attack_potency.pdf"))
    plt.close(fig)
    P(f"  Saved attack_potency.png/pdf")

    # Per-attack strength sweep
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    sweep_families = [f for f in board if len(f["entries"]) >= 3][:6]
    for ax_i, family in enumerate(sweep_families):
        ax = axes[ax_i]
        entries = sorted(family["entries"], key=lambda e: e["strength"])
        xs = list(range(len(entries)))
        aucs = [e["auc"] for e in entries]
        labels = [e["variant"] for e in entries]

        ax.plot(xs, aucs, "o-", color=get_color(family["attack"]), linewidth=2, markersize=8)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=8, rotation=15)
        ax.set_ylabel("AUC")
        ax.set_title(family["attack"], fontsize=11)
        ax.set_ylim(-0.05, 1.1)
        ax.axhline(y=0.5, color="red", linestyle="--", alpha=0.3)
        ax.grid(True, alpha=0.3)

    for ax_i in range(len(sweep_families), len(axes)):
        axes[ax_i].set_visible(False)

    fig.suptitle("Detection AUC vs Attack Strength", fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "strength_sweeps.png"), dpi=150)
    plt.close(fig)
    P(f"  Saved strength_sweeps.png")


# ════════════════════════════════════════════════════════════════════
#  Main
# ════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default=None,
                        help="Path to waves_robustness run directory")
    parser.add_argument("--results-json", default=None,
                        help="Direct path to waves_results.json")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--compare-baselines", nargs="*", default=None,
                        help="Paths to baseline checkpoint.json files for comparison")
    args = parser.parse_args()

    # Auto-detect
    if args.results_json is None:
        search_dir = args.results_dir or os.path.join(os.getcwd(), "results", "waves_robustness")
        if os.path.isfile(os.path.join(search_dir, "waves_results.json")):
            args.results_json = os.path.join(search_dir, "waves_results.json")
        elif os.path.isdir(search_dir):
            runs = sorted([d for d in Path(search_dir).iterdir() if d.is_dir()])
            for r in reversed(runs):
                jp = r / "waves_results.json"
                if jp.exists():
                    args.results_json = str(jp)
                    break

    if args.results_json is None or not os.path.exists(args.results_json):
        P("[ERR] No waves_results.json found. Run run_waves_robustness.py first.")
        sys.exit(1)

    P(f"[LOAD] {args.results_json}")
    meta, board = build_leaderboard(args.results_json)

    print_detection_leaderboard(meta, board)

    output_dir = args.output_dir or os.path.join(
        os.path.dirname(args.results_json), "plots")
    P(f"\n[PLOTS] Generating visualizations → {output_dir}")
    generate_plots(meta, board, output_dir)

    # Save leaderboard JSON
    lb_path = os.path.join(output_dir, "leaderboard.json")
    with open(lb_path, "w") as f:
        json.dump({"meta": meta, "leaderboard": board}, f, indent=2, default=str)
    P(f"  Saved {lb_path}")

    # Cross-comparison with baselines
    if args.compare_baselines:
        P(f"\n{'='*72}")
        P(f"  Cross-Method Comparison (LSR vs Baselines)")
        P(f"{'='*72}")
        P(f"\n  {'Method':<20} | {'AUC':>6} | {'TPR@1%':>7} | {'t-stat':>7}")
        P(f"  {'-'*20}-+-{'-'*6}-+-{'-'*7}-+-{'-'*7}")

        lsr_baseline = meta.get("baseline", {})
        P(f"  {'LSR (ours)':<20} | {lsr_baseline.get('auc',0):>6.4f} | "
          f"{lsr_baseline.get('tpr_at_fpr_001',0):>6.2%} | "
          f"{lsr_baseline.get('t_statistic',0):>7.2f}")

        for bp in args.compare_baselines:
            try:
                with open(bp) as f:
                    bdata = json.load(f)
                method = os.path.basename(os.path.dirname(os.path.dirname(bp)))
                last_phase = {}
                for key in ["P5_radioactive_detect", "P6_radioactive_decode", "P5_detect"]:
                    if key in bdata.get("results", {}):
                        last_phase = bdata["results"][key]
                        break
                P(f"  {method:<20} | {last_phase.get('auc',0):>6.4f} | "
                  f"{last_phase.get('tpr_at_fpr_001',0):>6.2%} | "
                  f"{last_phase.get('t_statistic',0):>7.2f}")
            except Exception as e:
                P(f"  [ERR] {bp}: {e}")

    P(f"\n[DONE] Leaderboard and visualization complete")
