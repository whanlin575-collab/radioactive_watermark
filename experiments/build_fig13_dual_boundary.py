"""
fig13_dual_boundary.png — Moody-style auditability phase diagram.

The previous figure was an (n_ft, rho) heatmap.  This version makes the
paper's core claim explicit:

  x-axis: expected watermark occupancy n_wm = rho * n_ft
  y-axis: black-box audit budget / query count
  color: measured AUC
  regimes: impossible (<5), transition (5..100), reliable (>=100)

The right panel overlays the private-key boundary: controlled approximate-v
erasure shows how detection degrades as an attacker obtains a carrier estimate
with increasing cosine overlap.

This is intentionally an empirical chart for the SD1.x/LoRA threat model, not
a universal Moody diagram for all generative models.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SNAPSHOT = Path("/root/autodl-tmp/final_table_picture/opening_snapshot")
TABLES = SNAPSHOT / "tables"
FIGS = SNAPSHOT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

# Muted, publication-quality palette
C_IMPOSSIBLE = "#D4A0A0"      # soft rose for zone 1
C_TRANSITION = "#E8D49C"      # soft amber for zone 2
C_RELIABLE   = "#A0CFA0"      # soft green for zone 3
C_ATTACKER_LINE = "#8B4040"   # darker rose
C_RELIABLE_LINE = "#3B7A3B"   # darker green
C_AUDITOR_LINE = "#2B5C9E"    # muted blue
C_INK = "#333333"
MARKERS = {"celeba": "o", "pokemon": "s", "wikiart": "^"}


def g_lambda(rho, lam=0.05):
    return np.sqrt(rho) / (np.sqrt(rho) + (1.0 + lam) * (1.0 - rho))


def n_audit_min_theory(rho, sigma_null=0.675, delta=6.0, alpha=0.01, beta=0.30,
                       C_WBI_at_rho1=0.91, A_LoRA_exp=0.30):
    from scipy.stats import norm
    z_a = norm.ppf(1 - alpha)
    z_b = norm.ppf(1 - beta)
    C_WBI = C_WBI_at_rho1 * np.power(np.maximum(rho, 1e-9), A_LoRA_exp)
    mu_1 = C_WBI * delta * g_lambda(rho)
    return (z_a + z_b) ** 2 * sigma_null ** 2 / np.maximum(mu_1, 1e-9) ** 2


def _float(row: dict, key: str, default: float = np.nan) -> float:
    try:
        return float(row.get(key, default))
    except (TypeError, ValueError):
        return default


def _load_attack_boundary() -> tuple[np.ndarray, np.ndarray, list[str]]:
    path = TABLES / "boundary_attack_ablation_pokemon_n500_wr1.json"
    if not path.exists():
        return np.array([]), np.array([]), []
    blob = json.loads(path.read_text())
    xs, ys, labels = [], [], []
    for name, metrics in blob.get("scenarios", {}).items():
        if name.startswith("approx_v_cos_"):
            xs.append(float(metrics["cos_to_true_v"]))
            ys.append(float(metrics["auc"]))
            labels.append(name.replace("approx_v_", ""))
    order = np.argsort(xs)
    return np.array(xs)[order], np.array(ys)[order], [labels[i] for i in order]


def main():
    merged = TABLES / "table_11_headline_sota_with_fillna.csv"
    src = merged if merged.exists() else (TABLES / "table_11_headline_sota.csv")
    rows = list(csv.DictReader(open(src)))
    print(f"[fig13] reading {src.name}: {len(rows)} rows")
    if not rows:
        print("[ERROR] empty CSV")
        sys.exit(1)

    points = []
    for r in rows:
        auc = _float(r, "AUC")
        if np.isnan(auc):
            continue
        n_ft = int(float(r["n_ft"]))
        wr = float(r["wr_target"])
        n_wm = max(1e-6, n_ft * wr)
        n_query = max(1.0, _float(r, "best_n_query", 100.0))
        points.append({**r, "auc": auc, "n_wm": n_wm, "n_query": n_query})

    if not points:
        print("[ERROR] no measured AUC points")
        sys.exit(1)

    fig, (ax, ax_key) = plt.subplots(1, 2, figsize=(12.8, 5.2),
                                     gridspec_kw={"width_ratios": [1.55, 1.0]})
    fig.patch.set_facecolor("white")

    # Left panel: the actual auditability map.
    xmin = min(p["n_wm"] for p in points) * 0.7
    xmax = max(p["n_wm"] for p in points) * 1.4
    ymin, ymax = 8, 650
    ax.axvspan(xmin, 5, color=C_IMPOSSIBLE, alpha=0.30, label=r"impossible: $n_{wm}<5$")
    ax.axvspan(5, 100, color=C_TRANSITION, alpha=0.30, label=r"transition: $5\leq n_{wm}<100$")
    ax.axvspan(100, xmax, color=C_RELIABLE, alpha=0.25, label=r"reliable: $n_{wm}\geq100$")
    ax.axvline(5, color=C_ATTACKER_LINE, ls="--", lw=1.6)
    ax.axvline(100, color=C_RELIABLE_LINE, ls="-.", lw=1.6)

    cmap = plt.get_cmap("RdYlGn")
    last_scatter = None
    for ds, marker in MARKERS.items():
        ds_points = [p for p in points if p["dataset"] == ds]
        if not ds_points:
            continue
        last_scatter = ax.scatter(
            [p["n_wm"] for p in ds_points],
            [p["n_query"] for p in ds_points],
            c=[p["auc"] for p in ds_points],
            cmap=cmap,
            vmin=0.5,
            vmax=1.0,
            marker=marker,
            s=54,
            edgecolor="black",
            linewidth=0.35,
            alpha=0.92,
            label=ds.title(),
            zorder=4,
        )

    # Query-budget curve family anchored at n_wm=100 and n_audit=100.
    nwm_curve = np.geomspace(max(xmin, 1e-2), xmax, 400)
    reliable_p = 0.6709001032297496
    pooled_p = 0.7852546558497203
    ax.plot(nwm_curve, 100 * (nwm_curve / 100.0) ** (-2 * reliable_p),
            color=C_AUDITOR_LINE, lw=2.0, label=r"reliable-zone $n_{audit}\propto n_{wm}^{-1.34}$")
    ax.plot(nwm_curve, 100 * (nwm_curve / 100.0) ** (-2 * pooled_p),
            color=C_AUDITOR_LINE, lw=1.2, ls=":", label=r"pooled fit $n_{audit}\propto n_{wm}^{-1.57}$")
    for q in [50, 100, 200, 500]:
        ax.axhline(q, color="#777777", lw=0.6, ls=":", zorder=1)
        ax.text(xmax * 0.96, q * 1.03, f"{q} queries", ha="right", va="bottom",
                fontsize=7, color="#555555")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_xlabel(r"Expected watermark occupancy $n_{wm}=\rho n_{ft}$")
    ax.set_ylabel(r"Audit budget $n_{audit}$ / measured best query count")
    ax.set_title("Empirical Auditability Phase Diagram", fontweight="bold", color=C_INK)
    ax.grid(True, which="both", color="#dddddd", lw=0.5, alpha=0.7)
    ax.legend(loc="lower left", fontsize=7.2, framealpha=0.88)
    if last_scatter is not None:
        cb = fig.colorbar(last_scatter, ax=ax, fraction=0.046, pad=0.012)
        cb.set_label("AUC")

    # Right panel: private-key curve family.
    xs, ys, labels = _load_attack_boundary()
    ax_key.set_title("Private-Key Boundary", fontweight="bold", color=C_INK)
    if xs.size:
        ax_key.plot(xs, ys, color=C_ATTACKER_LINE, lw=2.0, marker="o",
                    label="controlled approx-v erasure")
        for x, y in zip(xs, ys):
            ax_key.text(x, y + 0.025, f"{x:.2f}", ha="center", fontsize=7)
    ax_key.axhline(0.5, color="#888888", lw=1.0, ls=":", label="chance")
    ax_key.axhline(0.8, color=C_TRANSITION, lw=1.2, ls="--", label="AUC 0.8")
    ax_key.set_xlim(0.0, 1.0)
    ax_key.set_ylim(0.45, 1.02)
    ax_key.set_xlabel(r"Carrier estimate cosine $c=\langle\hat v,v\rangle$")
    ax_key.set_ylabel("AUC after erasure")
    ax_key.grid(True, color="#dddddd", lw=0.5, alpha=0.7)
    ax_key.legend(loc="lower left", fontsize=7.2, framealpha=0.88)
    ax_key.text(
        0.03, 0.53,
        r"ideal residual signal $\sim 1-c^2$" + "\n"
        "random-v: no effect\nknown-v: first-order evidence removed",
        fontsize=8,
        color=C_INK,
        bbox=dict(facecolor="white", edgecolor="#cccccc", alpha=0.86),
    )

    fig.suptitle(
        "Auditability map = occupancy floor × black-box query budget × private-key boundary",
        fontsize=11,
        color=C_INK,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIGS / "fig13_dual_boundary.pdf")
    fig.savefig(FIGS / "fig13_dual_boundary.png", dpi=220)
    plt.close(fig)
    print(f"[fig13] saved to {FIGS / 'fig13_dual_boundary.png'}")


if __name__ == "__main__":
    main()
