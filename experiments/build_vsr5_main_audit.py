"""DWBench-style VSR ≥ 5 trials main audit summary.

DWBench requires 5 independent trials per configuration to estimate VSR
(Verification Success Rate = fraction of trials with p < 0.01 and
AUC ≥ AUC_THRESHOLD). Our final_protocol main audit was 1 trial; we
augment by reusing per-trial raw scores from lowwr_bisect at WR=1.0
(which trains 5 LoRAs per dataset under the same protocol) and report:

  table_18_main_audit_vsr5.csv
    dataset, n_trials, mean_AUC, std_AUC, mean_TPR1, std_TPR1,
    mean_TPR5, std_TPR5, VSR_p<0.01_AUC>=0.7, VSR_p<0.01_AUC>=0.9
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


def load_trials_from_bisect(bisect_root: Path, ds: str, wr: float = 1.0,
                              n_ft_list: List[int] = (100, 200, 500)) -> List[Dict]:
    """Load all trials at the requested WR from lowwr_bisect, across n_ft_list.

    Returns list of dicts with metrics + auc + p_value + tpr.
    """
    trials = []
    run = latest_run(bisect_root / ds)
    if run is None:
        return trials
    ck = run / "checkpoint.json"
    if not ck.exists():
        return trials
    data = json.loads(ck.read_text())
    for phase, payload in (data.get("results", {}) or {}).items():
        if not isinstance(payload, dict) or "metrics" not in payload:
            continue
        if abs(payload.get("wr_target", -1) - wr) > 1e-6:
            continue
        if payload.get("n_ft") not in n_ft_list:
            continue
        m = payload["metrics"]
        trials.append({
            "n_ft": int(payload["n_ft"]),
            "wr": float(payload["wr_target"]),
            "trial": int(payload.get("trial", -1)),
            "auc": float(m.get("auc", 0.0)),
            "p_value": float(m.get("p_value", 1.0)),
            "tpr_at_fpr_001": float(m.get("tpr_at_fpr_001", 0.0)),
            "tpr_at_fpr_005": float(m.get("tpr_at_fpr_005", 0.0)),
        })
    return trials


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bisect-root", default=str(RUNS / "lowwr_bisect_v1-5/results/lowwr_bisect"))
    parser.add_argument("--datasets", nargs="+", default=["celeba", "pokemon", "wikiart"])
    parser.add_argument("--p-thresh", type=float, default=0.01)
    parser.add_argument("--auc-thresh-loose", type=float, default=0.7)
    parser.add_argument("--auc-thresh-strict", type=float, default=0.9)
    args = parser.parse_args()

    rows: List[Dict[str, Any]] = []
    for ds in args.datasets:
        trials = load_trials_from_bisect(Path(args.bisect_root), ds, wr=1.0)
        if not trials:
            print(f"[skip] no trials for {ds}")
            continue
        aucs = np.array([t["auc"] for t in trials])
        ps = np.array([t["p_value"] for t in trials])
        tpr1 = np.array([t["tpr_at_fpr_001"] for t in trials])
        tpr5 = np.array([t["tpr_at_fpr_005"] for t in trials])
        vsr_loose = float(np.mean((ps < args.p_thresh) & (aucs >= args.auc_thresh_loose)))
        vsr_strict = float(np.mean((ps < args.p_thresh) & (aucs >= args.auc_thresh_strict)))
        rows.append({
            "dataset": ds,
            "n_trials": int(aucs.size),
            "AUC_mean": round(float(aucs.mean()), 4),
            "AUC_std": round(float(aucs.std()), 4),
            "TPR1_mean": round(float(tpr1.mean()), 4),
            "TPR1_std": round(float(tpr1.std()), 4),
            "TPR5_mean": round(float(tpr5.mean()), 4),
            "TPR5_std": round(float(tpr5.std()), 4),
            f"VSR_p<{args.p_thresh}_AUC>={args.auc_thresh_loose}": round(vsr_loose, 4),
            f"VSR_p<{args.p_thresh}_AUC>={args.auc_thresh_strict}": round(vsr_strict, 4),
        })
    out = TABLES / "table_18_main_audit_vsr5.csv"
    with out.open("w", newline="") as fh:
        if rows:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            for r in rows:
                w.writerow(r)
    print(f"[vsr5] wrote {out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
