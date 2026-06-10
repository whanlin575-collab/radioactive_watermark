"""
Generate paper figures from JSON outputs instead of hardcoded arrays.
"""

from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "results" / "figures"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "text.usetex": False,
})

SAMPLE_IDS = [0, 5, 10, 20, 33]
SAMPLE_PROMPTS = [
    "A man in a suit\nstanding near parked cars",
    "A surfer carrying\na surfboard in the ocean",
    "A kitchen with cabinets\nand a stainless-steel sink",
    "A baseball player\nswinging a bat",
    "A teddy bear sitting\nin front of bookshelves",
]


def _latest_dir(parent: Path) -> Path:
    runs = sorted([p for p in parent.iterdir() if p.is_dir()])
    if not runs:
        raise FileNotFoundError(f"No run directories under {parent}")
    return runs[-1]


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _resolve_lsr_dir() -> Path:
    return _latest_dir(ROOT / "results" / "lsr")


def _resolve_sota_summary() -> dict | None:
    runs = sorted((ROOT / "results" / "multibit_sota").glob("*/table_ready_summary.json"))
    if not runs:
        return None
    return _load_json(runs[-1])


def _resolve_decay_json() -> dict:
    path = ROOT / "results" / "security" / "decay_curve" / "decay_results.json"
    return _load_json(path)


def _resolve_adaptive_json() -> dict:
    path = ROOT / "results" / "security" / "adaptive_whitebox_v3" / "comparison_summary.json"
    return _load_json(path)


def _resolve_multiuser_json() -> dict:
    path = ROOT / "results" / "security" / "critical_experiments" / "all_results.json"
    return _load_json(path)


def fig_quality() -> None:
    data_dir = _resolve_lsr_dir()
    n = len(SAMPLE_IDS)
    fig, axes = plt.subplots(2, n, figsize=(7.0, 2.8))
    for col, (sid, prompt) in enumerate(zip(SAMPLE_IDS, SAMPLE_PROMPTS)):
        clean_path = data_dir / "clean_base" / f"{sid:04d}.png"
        wm_path = data_dir / "wm_spectral" / f"{sid:04d}.png"
        clean_img = Image.open(clean_path).convert("RGB")
        wm_img = Image.open(wm_path).convert("RGB")
        axes[0, col].imshow(np.array(clean_img))
        axes[0, col].set_xticks([])
        axes[0, col].set_yticks([])
        axes[0, col].set_title(prompt, fontsize=6.5, pad=3, linespacing=1.15)
        axes[1, col].imshow(np.array(wm_img))
        axes[1, col].set_xticks([])
        axes[1, col].set_yticks([])
    axes[0, 0].set_ylabel("Clean", fontsize=9, fontweight="bold")
    axes[1, 0].set_ylabel("Ours", fontsize=9, fontweight="bold")
    plt.subplots_adjust(wspace=0.04, hspace=0.15)
    path = OUT_DIR / "fig_quality.pdf"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"[OK] {path}")


def fig_decay() -> None:
    decay = _resolve_decay_json()
    points = decay["decay_points"]
    steps = [p["step"] for p in points]
    scores = [p["mean_score"] for p in points]
    t_stats = [p["t_statistic"] for p in points]

    fig, ax1 = plt.subplots(figsize=(3.4, 2.2))
    color_score = "#2166ac"
    color_tstat = "#b2182b"
    ax1.plot(steps, scores, "o-", color=color_score, linewidth=1.5, markersize=4, label="Mean score", zorder=5)
    ax1.set_xlabel("Clean fine-tuning steps")
    ax1.set_ylabel("Mean detection score", color=color_score)
    ax1.tick_params(axis="y", labelcolor=color_score)
    ax1.set_ylim(0, max(max(scores) * 1.2, 5))
    ax1.axhline(y=2.33, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
    ax2 = ax1.twinx()
    ax2.plot(steps, t_stats, "s--", color=color_tstat, linewidth=1.2, markersize=3.5, label="$t$-statistic", zorder=4)
    ax2.set_ylabel("$t$-statistic", color=color_tstat)
    ax2.tick_params(axis="y", labelcolor=color_tstat)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=7, framealpha=0.9)
    ax1.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    fig.tight_layout()
    path = OUT_DIR / "fig_decay.pdf"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"[OK] {path}")


def fig_adaptive() -> None:
    adaptive = _resolve_adaptive_json()
    aware = [r for r in adaptive["results"] if r["mode"] == "aware"]
    blind = [r for r in adaptive["results"] if r["mode"] == "blind"]
    aware_lpips = [0.0] + [r["mean_lpips"] for r in aware]
    aware_auc = [adaptive["baseline"]["auc"]] + [r["auc"] for r in aware]
    blind_lpips = [0.0] + [r["mean_lpips"] for r in blind]
    blind_auc = [adaptive["baseline"]["auc"]] + [r["auc"] for r in blind]

    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    ax.plot(aware_lpips, aware_auc, "D-", color="#d73027", linewidth=1.8, markersize=5, label="Key-aware (carrier known)", zorder=5)
    ax.plot(blind_lpips, blind_auc, "o-", color="#4575b4", linewidth=1.8, markersize=5, label="Key-blind (carrier secret)", zorder=5)
    ax.fill_between(blind_lpips, blind_auc, alpha=0.08, color="#4575b4")
    ax.axhline(y=0.5, color="gray", linestyle=":", linewidth=0.8, alpha=0.6)
    ax.text(max(blind_lpips) * 0.7, 0.42, "random guess", fontsize=6.5, color="gray", ha="center")
    ax.set_xlabel("Mean LPIPS (attack strength)")
    ax.set_ylabel("AUC (detection)")
    ax.set_ylim(-0.05, 1.08)
    ax.legend(loc="center left", fontsize=7, framealpha=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    path = OUT_DIR / "fig_adaptive.pdf"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"[OK] {path}")


def fig_multiuser() -> None:
    multi = _resolve_multiuser_json()["multiuser"]["user_tests"]
    users = [r["K"] for r in multi]
    accuracy = [100.0 * r["attribution_accuracy"] for r in multi]
    true_sc = [r["true_mean_score"] for r in multi]
    max_decoy = [r["max_decoy_score"] for r in multi]

    fig, ax1 = plt.subplots(figsize=(3.4, 2.2))
    ax1.semilogx(users, true_sc, "o-", color="#2166ac", linewidth=1.5, markersize=5, label="True carrier score", zorder=5)
    ax1.semilogx(users, max_decoy, "s--", color="#e66101", linewidth=1.5, markersize=5, label="Max decoy score", zorder=5)
    ax1.fill_between(users, max_decoy, true_sc, alpha=0.12, color="#1a9850")
    ax1.axhline(y=2.33, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
    ax1.set_xlabel("Number of users $K$")
    ax1.set_ylabel("Detection score")
    ax1.legend(loc="lower right", fontsize=7, framealpha=0.9)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    fig.tight_layout()
    path = OUT_DIR / "fig_multiuser.pdf"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"[OK] {path}")


def fig_payload_queries() -> None:
    summary = _resolve_sota_summary()
    if not summary or not summary.get("payload_table"):
        print("[SKIP] fig_payload_queries.pdf (no multibit summary yet)")
        return
    rows = summary["payload_table"]
    selected_bits = sorted(set(r["logical_bits"] for r in rows))
    fig, ax = plt.subplots(figsize=(3.6, 2.4))
    for n_bits in selected_bits:
        subset = sorted([r for r in rows if r["logical_bits"] == n_bits], key=lambda r: r["query_budget"])
        ax.plot(
            [r["query_budget"] for r in subset],
            [1.0 - r["bit_error_rate"] for r in subset],
            marker="o",
            linewidth=1.5,
            label=f"{n_bits} bits",
        )
    ax.set_xlabel("Query budget")
    ax.set_ylabel("Logical bit accuracy")
    ax.set_ylim(0.0, 1.05)
    ax.legend(loc="lower right", fontsize=7, framealpha=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    path = OUT_DIR / "fig_payload_queries.pdf"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"[OK] {path}")


def fig_payload_capacity() -> None:
    summary = _resolve_sota_summary()
    if not summary or not summary.get("payload_table"):
        print("[SKIP] fig_payload_capacity.pdf (no multibit summary yet)")
        return
    rows = summary["payload_table"]
    grouped = {}
    for row in rows:
        grouped.setdefault(row["logical_bits"], []).append(row)
    bits = sorted(grouped)
    best_payload = [max(float(r["payload_recovered"]) for r in grouped[b]) for b in bits]
    best_ber = [min(r["bit_error_rate"] for r in grouped[b]) for b in bits]

    fig, ax1 = plt.subplots(figsize=(3.6, 2.4))
    ax1.plot(bits, best_payload, "o-", color="#2166ac", linewidth=1.5, label="Payload success")
    ax1.set_xlabel("Logical payload bits")
    ax1.set_ylabel("Payload success", color="#2166ac")
    ax1.tick_params(axis="y", labelcolor="#2166ac")
    ax1.set_ylim(-0.05, 1.05)
    ax2 = ax1.twinx()
    ax2.plot(bits, best_ber, "s--", color="#b2182b", linewidth=1.2, label="Best BER")
    ax2.set_ylabel("BER", color="#b2182b")
    ax2.tick_params(axis="y", labelcolor="#b2182b")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=7, framealpha=0.9)
    ax1.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    fig.tight_layout()
    path = OUT_DIR / "fig_payload_capacity.pdf"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"[OK] {path}")


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig_quality()
    fig_decay()
    fig_adaptive()
    fig_multiuser()
    fig_payload_queries()
    fig_payload_capacity()
    print(f"\nAll figures saved to {OUT_DIR}/")
