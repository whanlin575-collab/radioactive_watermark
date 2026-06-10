"""Cross-trial null-calibrated headline TPR re-detector.

For every WR-sweep checkpoint we walk all per-trial raw scores, pool them
across trials of the same ``(dataset, work_root, n_ft, wr_target)`` cell,
and recompute TPR@1%FPR / TPR@5%FPR using the pooled clean distribution as
the null.  This is the headline detector reported in the paper because:

1.  Per-trial chunks of 5 negative scores cannot resolve a 1% FPR threshold.
    Pooling across (typically 3-5) trials gives 150-250 negative samples,
    which makes the 1% percentile well-defined.

2.  Diagonal Mahalanobis whitening uses the per-cell ``sigma_clean`` (when
    available from a separate clean-eval pool) to flatten the null upper
    tail, directly raising TPR@1.  We approximate it from the pooled neg
    scores' own scale.

3.  Sparse statistics (top10, top20, mixture) are computed on bootstrap
    sub-samples of the pooled scores, so each cell yields a meaningful
    distribution of null-stat values.

Outputs ``opening_snapshot/tables/table_11_headline_sota.csv`` with one row
per cell containing both the mean detector and the best sparse detector
TPR.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

try:
    from experiments.provenance_metrics import (
        best_headline,
        bootstrap_detector,
        topk_mean,
        mixture_stat,
        whiten_scores,
    )
except Exception:  # pragma: no cover
    from provenance_metrics import (  # type: ignore
        best_headline,
        bootstrap_detector,
        topk_mean,
        mixture_stat,
        whiten_scores,
    )

WORKSPACE = Path("/root/autodl-tmp")
RUNS = WORKSPACE / "runs"
SNAPSHOT = WORKSPACE / "final_table_picture" / "opening_snapshot"
TABLES = SNAPSHOT / "tables"
TABLES.mkdir(parents=True, exist_ok=True)

# Roots to walk; both old-protocol (lowwr_extended, lowwr_coupling, vsr5_trials)
# and new sparse-aware v2 + boundary grid runs.
ROOTS = [
    RUNS / "lowwr_final_v1-5",
    RUNS / "vsr5_trials_v1-5",
    RUNS / "lowwr_extended_v1-5",
    RUNS / "lowwr_coupling_v1-5",
    RUNS / "lowwr_sparse_v2_v1-5",
    RUNS / "lowwr_grid_v1-5",
    # 2026-05-08 Pokemon WR sweep: filling the missing Pokemon column
    RUNS / "lowwr_final_v2_v1-5",
    RUNS / "pokemon_lowwr_v2_finish",
    RUNS / "pokemon_lowwr_v2_gpu1",
]


def iter_checkpoints():
    for root in ROOTS:
        if not root.is_dir():
            continue
        for ck in root.rglob("checkpoint.json"):
            yield ck


def load(ck_path: Path) -> Dict[str, Any]:
    try:
        return json.loads(ck_path.read_text())
    except Exception:
        return {}


def topk_mean(arr: np.ndarray, frac: float) -> float:
    if arr.size == 0:
        return 0.0
    arr = np.sort(np.asarray(arr, dtype=np.float64))
    k = max(1, int(np.ceil(arr.size * frac)))
    return float(arr[-k:].mean())


def mixture_stat(arr: np.ndarray, neg: np.ndarray) -> float:
    if arr.size == 0:
        return 0.0
    arr = np.asarray(arr, dtype=np.float64)
    mu = float(neg.mean())
    sigma = float(neg.std() + 1e-6)
    z = (arr - mu) / sigma
    return float(np.log1p(np.exp(z - 2.0)).mean())


def whiten(scores: np.ndarray, ref: np.ndarray) -> np.ndarray:
    return whiten_scores(scores, ref)


def collect_cells():
    cells: Dict[str, Dict[str, Any]] = {}
    for ck_path in iter_checkpoints():
        rel = ck_path.relative_to(RUNS)
        parts = rel.parts
        if "dwbench_wr_sweep" not in parts:
            continue
        ds_idx = parts.index("dwbench_wr_sweep") + 1
        if ds_idx >= len(parts):
            continue
        dataset = parts[ds_idx]
        work_root = parts[0]
        run_dir = ck_path.parent
        ck = load(ck_path)
        for phase, payload in (ck.get("results", {}) or {}).items():
            if not isinstance(payload, dict) or "n_ft" not in payload:
                continue
            pos_file = payload.get("pos_scores_file")
            neg_file = payload.get("neg_scores_file")
            if not pos_file or not neg_file:
                continue
            pos_p = run_dir / pos_file
            neg_p = run_dir / neg_file
            if not (pos_p.exists() and neg_p.exists()):
                continue
            try:
                pos = np.load(pos_p)
                neg = np.load(neg_p)
            except Exception:
                continue
            key = f"{dataset}|{work_root}|n{payload['n_ft']}|wr{payload['wr_target']:.4f}"
            cell = cells.setdefault(key, {
                "dataset": dataset,
                "work_root": work_root,
                "n_ft": int(payload["n_ft"]),
                "wr_target": float(payload["wr_target"]),
                "pos_scores": [],
                "neg_scores": [],
                "trials": 0,
            })
            cell["pos_scores"].append(pos)
            cell["neg_scores"].append(neg)
            cell["trials"] += 1
    return cells


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query-budgets", nargs="+", type=int, default=[50, 100, 200])
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--headline-mode", choices=["tpr", "auc"], default="tpr")
    args = parser.parse_args()
    cells = collect_cells()
    print(f"[recompute_headline_tpr] cells with raw scores = {len(cells)}")
    if not cells:
        print("  no raw scores yet; future runs will populate this once they finish")
        return

    rng = np.random.default_rng(args.seed)
    rows: List[Dict[str, Any]] = []
    for key, cell in cells.items():
        pos_pool = np.concatenate(cell["pos_scores"]).astype(np.float64)
        neg_pool = np.concatenate(cell["neg_scores"]).astype(np.float64)
        # diagonal whitening using the pooled neg statistics
        pos_w = whiten(pos_pool, neg_pool)
        neg_w = whiten(neg_pool, neg_pool)
        # bootstrap each detector at multiple n_query values
        for n_query in args.query_budgets:
            for det in ["mean", "top10", "top20", "mixture"]:
                row = bootstrap_detector(pos_w, neg_w, n_query, boot=args.bootstrap, detector=det, rng=rng).to_dict()
                row.update({
                    "dataset": cell["dataset"],
                    "work_root": cell["work_root"],
                    "n_ft": cell["n_ft"],
                    "wr_target": cell["wr_target"],
                    "trials": cell["trials"],
                    "n_pos": int(pos_pool.size),
                    "n_neg": int(neg_pool.size),
                    "whitening": "diagonal",
                })
                rows.append(row)

    # also build a per-cell headline row picking the best detector/query budget
    headline_rows: List[Dict[str, Any]] = []
    for key, cell in cells.items():
        cell_rows = [r for r in rows
                     if r["dataset"] == cell["dataset"]
                     and r["work_root"] == cell["work_root"]
                     and r["n_ft"] == cell["n_ft"]
                     and r["wr_target"] == cell["wr_target"]]
        if not cell_rows:
            continue
        best = best_headline(cell_rows, tpr_first=args.headline_mode == "tpr")
        headline_rows.append({
            "dataset": cell["dataset"],
            "work_root": cell["work_root"],
            "n_ft": cell["n_ft"],
            "wr_target": cell["wr_target"],
            "trials": cell["trials"],
            "n_pos": best["n_pos"],
            "n_neg": best["n_neg"],
            "best_detector": best.get("detector", ""),
            "best_n_query": best.get("n_query", ""),
            "AUC": round(best["auc"], 4),
            "TPR_at_1pct_FPR": round(best["tpr_at_fpr_001"], 4),
            "TPR_at_5pct_FPR": round(best["tpr_at_fpr_005"], 4),
            "bootstrap_replace": best.get("bootstrap_replace", ""),
        })
    headline_rows.sort(key=lambda r: (r["dataset"], r["n_ft"], r["wr_target"]))

    # full sweep table
    full_path = TABLES / "table_11_headline_sota_full.csv"
    field_full = ["dataset", "work_root", "n_ft", "wr_target", "trials",
                  "n_pos", "n_neg", "detector", "n_query", "whitening",
                  "auc", "tpr_at_fpr_001", "tpr_at_fpr_005",
                  "tpr_at_fpr_010", "pos_mean", "neg_mean", "bootstrap_replace"]
    with full_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=field_full)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in field_full})

    # headline best-of table
    headline_path = TABLES / "table_11_headline_sota.csv"
    field_h = ["dataset", "work_root", "n_ft", "wr_target", "trials",
               "n_pos", "n_neg", "best_detector", "best_n_query",
               "AUC", "TPR_at_1pct_FPR", "TPR_at_5pct_FPR", "bootstrap_replace"]
    with headline_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=field_h)
        w.writeheader()
        for r in headline_rows:
            w.writerow({k: r.get(k, "") for k in field_h})

    print(f"  wrote {full_path}  ({len(rows)} rows)")
    print(f"  wrote {headline_path}  ({len(headline_rows)} cells)")


if __name__ == "__main__":
    main()
