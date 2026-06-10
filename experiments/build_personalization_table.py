"""Aggregate finetuning_coverage results into table_22_personalization.csv.

Reads the latest run_finetuning_coverage checkpoint and reports
  c1_lora_n5 / n10 / n30 / c2_dreambooth_n30 / c3_textual_inversion_n30
with AUC / TPR@1%FPR / TPR@5%FPR + p-value + steps.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root",
                        default=str(RUNS / "personalization_final_v1-5/results/finetuning_coverage"))
    args = parser.parse_args()

    run = latest_run(Path(args.root))
    if run is None:
        print(f"[skip] no personalization run in {args.root}")
        return
    ck = run / "checkpoint.json"
    if not ck.exists():
        print(f"[skip] no checkpoint.json in {run}")
        return
    data = json.loads(ck.read_text())
    rows: List[Dict[str, Any]] = []
    for phase, payload in (data.get("results", {}) or {}).items():
        if not isinstance(payload, dict):
            continue
        m = payload.get("metrics", payload)
        rows.append({
            "regime": phase,
            "n_train": payload.get("n", "" if not isinstance(payload, dict) else ""),
            "epochs": payload.get("epochs", ""),
            "steps": payload.get("steps", ""),
            "auc": round(float(m.get("auc", 0.0)), 4),
            "tpr_at_fpr_001": round(float(m.get("tpr_at_fpr_001", 0.0)), 4),
            "tpr_at_fpr_005": round(float(m.get("tpr_at_fpr_005", 0.0)), 4),
            "p_value": round(float(m.get("p_value", 1.0)), 6),
            "t_statistic": round(float(m.get("t_statistic", 0.0)), 3),
            "run": str(run),
        })
    out = TABLES / "table_22_personalization.csv"
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=[
            "regime", "n_train", "epochs", "steps", "auc",
            "tpr_at_fpr_001", "tpr_at_fpr_005", "p_value", "t_statistic", "run",
        ])
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"[personalization] wrote {out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
