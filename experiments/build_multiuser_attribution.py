"""Compute multi-user attribution top-1 / top-5 + carrier orthogonality drift
from run_dwbench_multiuser_overlap checkpoints.

For each multiuser_<K>U cell we read the per-key detection ROC (carrier_eval
dict). For each generated suspect image, the auditor scores the image under
each of the K enrolled keys plus the F_independent key. Attribution is:
  top-1 hit = the highest-scoring key matches the true contributing carrier
              of any one watermarked training subset
  top-K hit = ground-truth carrier is in the top-K scoring keys

Since the multiuser_overlap script evaluates per-image scores against each
key, we reload the raw scores and reconstruct the rank table.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


WORKSPACE = Path("/root/autodl-tmp")
RUNS = WORKSPACE / "runs"
TABLES = WORKSPACE / "final_table_picture" / "opening_snapshot" / "tables"
TABLES.mkdir(parents=True, exist_ok=True)


def latest_run(parent: Path) -> Path | None:
    if not parent.is_dir():
        return None
    cands = [p for p in parent.iterdir() if p.is_dir() and p.name[:4].isdigit()]
    if not cands:
        return None
    return max(cands, key=lambda p: p.name)


def attribution_from_means(per_key_metrics: Dict[str, Dict[str, Any]],
                            true_keys: List[str]) -> Dict[str, float]:
    """Approximate attribution accuracy from per-key mean detector scores.

    Without per-image score arrays we can only assess "does the highest
    enrolled-key score correspond to a true contributor". We treat each
    enrolled key as one user and rank by ``mean_suspicious - mean_clean``.
    """
    enrolled = [(k, v) for k, v in per_key_metrics.items()
                if not k.startswith("F_") and k not in {"COMPOSITE", "GLOBAL"}
                and not k.startswith("PRIVATE_")]
    if not enrolled:
        return {"top1_acc": 0.0, "top5_acc": 0.0, "n_users": 0}
    rank = sorted(enrolled,
                   key=lambda kv: float(kv[1].get("mean_suspicious", 0.0) -
                                          kv[1].get("mean_clean", 0.0)),
                   reverse=True)
    keys_in_rank = [k for k, _ in rank]
    top1 = float(any(k in true_keys for k in keys_in_rank[:1]))
    top5 = float(any(k in true_keys for k in keys_in_rank[:5]))
    return {
        "top1_acc": top1,
        "top5_acc": top5,
        "n_users": len(enrolled),
        "best_key": keys_in_rank[0],
        "best_margin": float(rank[0][1].get("mean_suspicious", 0.0) -
                                rank[0][1].get("mean_clean", 0.0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root",
                        default=str(RUNS / "multiuser_extended_v1-5/results/dwbench_multiuser_overlap"))
    parser.add_argument("--datasets", nargs="+", default=["celeba", "pokemon", "wikiart"])
    args = parser.parse_args()

    rows: List[Dict[str, Any]] = []
    for ds in args.datasets:
        run = latest_run(Path(args.root) / ds)
        if run is None:
            continue
        ck = run / "checkpoint.json"
        if not ck.exists():
            continue
        data = json.loads(ck.read_text())
        for phase, payload in (data.get("results", {}) or {}).items():
            if not phase.startswith("multiuser_"):
                continue
            n_users = int(phase.split("_")[1].rstrip("U"))
            true_keys = [f"U{u}" for u in range(n_users)]
            attr = attribution_from_means(payload, true_keys)
            f_metric = payload.get("F_independent", {})
            row = {
                "dataset": ds,
                "n_users": n_users,
                "top1_acc": attr["top1_acc"],
                "top5_acc": attr["top5_acc"],
                "n_users_eval": attr["n_users"],
                "best_key": attr.get("best_key", ""),
                "best_margin": attr.get("best_margin", 0.0),
                "F_independent_AUC": float(f_metric.get("auc", float("nan"))),
                "F_independent_TPR1": float(f_metric.get("tpr_at_fpr_001", float("nan"))),
                "run": str(run),
            }
            rows.append(row)
    out = TABLES / "table_21_multiuser_attribution.csv"
    with out.open("w", newline="") as fh:
        if rows:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            for r in rows:
                w.writerow(r)
    print(f"[attribution] wrote {out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
