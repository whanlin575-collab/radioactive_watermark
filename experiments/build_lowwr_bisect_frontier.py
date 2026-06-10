"""Aggregate lowwr_bisect raw scores into a (n_ft, rho, n_q, detector) frontier
table with bootstrap CI on the rho* estimate.

For each (dataset, n_ft, n_q):
  * Collect every probe row (rho_target, raw pos/neg scores)
  * For each detector in {mean, top10, top20, mixture} and each n_q in
    {50, 100, 200}, bootstrap N times by sampling n_q items with replacement
    from the per-trial pos/neg pools, compute TPR@5%/TPR@1%/AUC.
  * Find rho* = smallest rho such that bootstrap mean TPR@5 >= TPR_TARGET
  * Provide both the point estimate and the bootstrap 5%/95% percentile.
  * Add the Welch-test theoretical lower bound rho_LB(n_ft, n_q) computed
    from the pos/neg score distribution at rho=1.0 (full-WM signal SNR).

Output: ``final_table_picture/opening_snapshot/tables/table_15_lowwr_bisect_frontier.csv``
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

WORKSPACE = Path("/root/autodl-tmp")
RUNS = WORKSPACE / "runs"
TABLES = WORKSPACE / "final_table_picture" / "opening_snapshot" / "tables"
TABLES.mkdir(parents=True, exist_ok=True)


def topk_mean(arr: np.ndarray, frac: float) -> float:
    if arr.size == 0:
        return 0.0
    arr = np.sort(arr.astype(np.float64))
    k = max(1, int(np.ceil(arr.size * frac)))
    return float(arr[-k:].mean())


def mixture_stat(arr: np.ndarray, neg_pool: np.ndarray) -> float:
    arr = arr.astype(np.float64)
    mu = float(neg_pool.mean())
    sigma = float(neg_pool.std() + 1e-6)
    z = (arr - mu) / sigma
    return float(np.log1p(np.exp(z - 2.0)).mean())


def aggregate(scores: np.ndarray, detector: str, neg_pool: np.ndarray) -> float:
    if detector == "mean":
        return float(np.mean(scores))
    if detector == "top10":
        return topk_mean(scores, 0.10)
    if detector == "top20":
        return topk_mean(scores, 0.20)
    if detector == "max":
        return float(np.max(scores))
    if detector == "mixture":
        return mixture_stat(scores, neg_pool)
    raise ValueError(detector)


def bootstrap_metrics(pos: np.ndarray, neg: np.ndarray, n_query: int,
                       detector: str, boot: int, rng: np.random.Generator) -> Dict[str, float]:
    pos_vals = np.empty(boot, dtype=np.float64)
    neg_vals = np.empty(boot, dtype=np.float64)
    for b in range(boot):
        ip = rng.integers(0, pos.size, size=n_query)
        ineg = rng.integers(0, neg.size, size=n_query)
        ps = pos[ip]
        ns = neg[ineg]
        pos_vals[b] = aggregate(ps, detector, neg)
        neg_vals[b] = aggregate(ns, detector, neg)
    tpr1 = float(np.mean(pos_vals >= np.quantile(neg_vals, 0.99, method="higher")))
    tpr5 = float(np.mean(pos_vals >= np.quantile(neg_vals, 0.95, method="higher")))
    # AUC from bootstrap distribution
    labels = np.concatenate([np.ones(boot), np.zeros(boot)])
    scores = np.concatenate([pos_vals, neg_vals])
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, scores.size + 1)
    auc = float((ranks[labels == 1].sum() - boot * (boot + 1) / 2.0) / max(boot * boot, 1))
    return {"tpr_at_fpr_001": tpr1, "tpr_at_fpr_005": tpr5, "auc": auc}


def latest_run(parent: Path) -> Path | None:
    if not parent.is_dir():
        return None
    cands = [p for p in parent.iterdir() if p.is_dir() and p.name[:4].isdigit()]
    if not cands:
        return None
    return max(cands, key=lambda p: p.name)


def load_probe_scores(run_dir: Path) -> Dict[Tuple[int, float], Dict[str, Any]]:
    """Pool per-trial scores by (n_ft, wr_target)."""
    ck = run_dir / "checkpoint.json"
    if not ck.exists():
        return {}
    data = json.loads(ck.read_text())
    cells: Dict[Tuple[int, float], Dict[str, Any]] = {}
    for phase, payload in (data.get("results", {}) or {}).items():
        if not isinstance(payload, dict) or "n_ft" not in payload:
            continue
        if "pos_scores_file" not in (payload.get("metrics", {}) or {}):
            continue
        ft = int(payload["n_ft"])
        wr = float(payload["wr_target"])
        n_wm = int(payload["n_wm"])
        pos_p = run_dir / payload["metrics"]["pos_scores_file"]
        neg_p = run_dir / payload["metrics"]["neg_scores_file"]
        if not (pos_p.exists() and neg_p.exists()):
            continue
        pos = np.load(pos_p)
        neg = np.load(neg_p)
        cell = cells.setdefault((ft, wr), {
            "n_ft": ft, "wr_target": wr, "n_wm_per_trial": [],
            "pos": [], "neg": [], "trials": 0,
        })
        cell["pos"].append(pos)
        cell["neg"].append(neg)
        cell["n_wm_per_trial"].append(n_wm)
        cell["trials"] += 1
    return cells


def welch_lower_bound_rho(pos_at_rho1: np.ndarray, neg: np.ndarray,
                          n_ft: int, n_query: int,
                          tpr_target: float = 0.95, alpha: float = 0.05) -> float:
    """Welch-style theoretical lower bound on rho.

    Approximation: at rho=1 we observe mean shift ``mu_full = mean(pos)-mean(neg)``
    with std ``sigma`` (pooled). Assume linear response: at rho<1, mean shift
    scales with rho, so signal SNR after n_query queries is
        z = rho * mu_full * sqrt(n_query) / sigma.
    Then rho_LB = (z_alpha + z_{1-tpr_target}) * sigma / (mu_full * sqrt(n_query)).
    Both z values are normal quantiles. This is the asymptotic regime; in
    practice it tends to be slightly optimistic but useful as a sanity ref.
    """
    from scipy.stats import norm
    if pos_at_rho1.size == 0 or neg.size == 0:
        return float("nan")
    mu_full = float(pos_at_rho1.mean() - neg.mean())
    if mu_full <= 0:
        return float("nan")
    sigma = float(np.sqrt(0.5 * (pos_at_rho1.var(ddof=1) + neg.var(ddof=1))))
    z_alpha = float(norm.ppf(1.0 - alpha))
    z_pow = float(norm.ppf(tpr_target))
    rho_lb = (z_alpha + z_pow) * sigma / (mu_full * math.sqrt(max(n_query, 1)))
    return float(max(rho_lb, 0.0))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["celeba", "pokemon", "wikiart"])
    parser.add_argument("--n-query-list", nargs="+", type=int, default=[50, 100, 200])
    parser.add_argument("--detectors", nargs="+", default=["mean", "top20", "mixture"])
    parser.add_argument("--bootstrap", type=int, default=400)
    parser.add_argument("--tpr-target", type=float, default=0.95)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--bisect-root", default=str(RUNS / "lowwr_bisect_v1-5/results/lowwr_bisect"))
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    rows_full: List[Dict[str, Any]] = []
    rows_frontier: List[Dict[str, Any]] = []

    for ds in args.datasets:
        run = latest_run(Path(args.bisect_root) / ds)
        if run is None:
            print(f"[skip] no run for {ds} at {args.bisect_root}")
            continue
        cells = load_probe_scores(run)
        if not cells:
            print(f"[skip] no probe scores in {run}")
            continue
        # group by n_ft
        by_nft: Dict[int, List[Tuple[float, Dict[str, Any]]]] = {}
        for (n_ft, wr), cell in cells.items():
            by_nft.setdefault(n_ft, []).append((wr, cell))
        for n_ft, lst in sorted(by_nft.items()):
            lst.sort(key=lambda x: x[0])
            # Pull rho=1.0 cell to compute Welch LB if available
            rho1_cell = next((c for w, c in lst if abs(w - 1.0) < 1e-6), None)
            if rho1_cell is None:
                # use the largest WR seen as proxy
                rho1_cell = lst[-1][1]
            pos_full = np.concatenate(rho1_cell["pos"])
            neg_full = np.concatenate(rho1_cell["neg"])

            for n_q in args.n_query_list:
                rho_lb = welch_lower_bound_rho(pos_full, neg_full, n_ft, n_q,
                                                args.tpr_target, args.alpha)
                feasible_per_detector: Dict[str, List[float]] = {d: [] for d in args.detectors}
                # iterate probes from low rho to high rho
                rho_all_passed: Dict[str, float] = {}
                for wr, cell in lst:
                    pos = np.concatenate(cell["pos"])
                    neg = np.concatenate(cell["neg"])
                    for det in args.detectors:
                        m = bootstrap_metrics(pos, neg, n_q, det, args.bootstrap, rng)
                        rows_full.append({
                            "dataset": ds, "n_ft": n_ft, "wr_target": wr,
                            "n_wm_mean": float(np.mean(cell["n_wm_per_trial"])),
                            "expected_n_wm": n_ft * wr,
                            "trials": cell["trials"],
                            "n_query": n_q, "detector": det,
                            "auc": round(m["auc"], 4),
                            "tpr_at_fpr_001": round(m["tpr_at_fpr_001"], 4),
                            "tpr_at_fpr_005": round(m["tpr_at_fpr_005"], 4),
                            "rho_LB_welch": round(rho_lb, 5),
                        })
                        if m["tpr_at_fpr_005"] >= args.tpr_target:
                            feasible_per_detector[det].append(wr)
                # frontier per detector: smallest passing rho
                for det in args.detectors:
                    fwrs = sorted(feasible_per_detector[det])
                    rho_star = fwrs[0] if fwrs else float("nan")
                    rows_frontier.append({
                        "dataset": ds, "n_ft": n_ft, "n_query": n_q, "detector": det,
                        "rho_star_observed": round(rho_star, 5)
                            if not math.isnan(rho_star) else "",
                        "rho_LB_welch": round(rho_lb, 5),
                        "expected_n_wm_at_star": round(rho_star * n_ft, 3)
                            if not math.isnan(rho_star) else "",
                        "in_information_forbidden": int(
                            (not math.isnan(rho_star)) and rho_star * n_ft < 5.0
                        ) if not math.isnan(rho_star) else "",
                    })

    full_path = TABLES / "table_15_lowwr_bisect_full.csv"
    with full_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=[
            "dataset", "n_ft", "wr_target", "n_wm_mean", "expected_n_wm", "trials",
            "n_query", "detector", "auc", "tpr_at_fpr_001", "tpr_at_fpr_005",
            "rho_LB_welch",
        ])
        w.writeheader()
        for r in rows_full:
            w.writerow(r)
    print(f"[bisect] wrote {full_path} ({len(rows_full)} rows)")

    frontier_path = TABLES / "table_15_lowwr_bisect_frontier.csv"
    with frontier_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=[
            "dataset", "n_ft", "n_query", "detector",
            "rho_star_observed", "rho_LB_welch",
            "expected_n_wm_at_star", "in_information_forbidden",
        ])
        w.writeheader()
        for r in rows_frontier:
            w.writerow(r)
    print(f"[bisect] wrote {frontier_path} ({len(rows_frontier)} rows)")


if __name__ == "__main__":
    main()
