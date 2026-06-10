"""Build WR x n_ft x n_query feasibility frontier tables.

Input: ``table_11_headline_sota_full.csv`` from ``recompute_headline_tpr.py``.
Output: ``table_12_lowwr_query_frontier.csv`` with the smallest detectable WR
for each dataset, n_ft, and query budget under TPR@5 and TPR@1 gates.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any, Dict, Iterable, List


WORKSPACE = Path("/root/autodl-tmp")
TABLES = WORKSPACE / "final_table_picture" / "opening_snapshot" / "tables"


def _float(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except Exception:
        return default


def _int(v: Any, default: int = 0) -> int:
    try:
        return int(float(v))
    except Exception:
        return default


def read_rows(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def write_rows(path: Path, fieldnames: Iterable[str], rows: Iterable[Dict[str, Any]]) -> None:
    rows = list(rows)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tpr5-target", type=float, default=0.95)
    parser.add_argument("--tpr1-target", type=float, default=0.90)
    parser.add_argument("--input", default=str(TABLES / "table_11_headline_sota_full.csv"))
    parser.add_argument("--output", default=str(TABLES / "table_12_lowwr_query_frontier.csv"))
    args = parser.parse_args()

    rows = read_rows(Path(args.input))
    grouped: Dict[tuple, List[Dict[str, str]]] = {}
    for row in rows:
        key = (row["dataset"], _int(row["n_ft"]), _int(row["n_query"]))
        grouped.setdefault(key, []).append(row)

    out: List[Dict[str, Any]] = []
    for (dataset, n_ft, n_query), cell_rows in sorted(grouped.items()):
        candidates = []
        for row in cell_rows:
            tpr1 = _float(row.get("tpr_at_fpr_001"))
            tpr5 = _float(row.get("tpr_at_fpr_005"))
            auc = _float(row.get("auc"), 0.5)
            wr = _float(row.get("wr_target"))
            expected_wm = n_ft * wr
            feasible_tpr5 = tpr5 >= args.tpr5_target
            feasible_tpr1 = tpr1 >= args.tpr1_target
            if feasible_tpr5:
                candidates.append((wr, row, feasible_tpr1, expected_wm))
            out.append({
                "dataset": dataset,
                "n_ft": n_ft,
                "n_query": n_query,
                "wr_target": wr,
                "detector": row.get("detector", ""),
                "auc": round(auc, 4),
                "tpr_at_fpr_001": round(tpr1, 4),
                "tpr_at_fpr_005": round(tpr5, 4),
                "passes_tpr5_gate": int(feasible_tpr5),
                "passes_tpr1_gate": int(feasible_tpr1),
                "expected_n_wm": round(expected_wm, 3),
                "information_forbidden": int(expected_wm < 5.0),
                "frontier_min_wr_tpr5": "",
                "frontier_min_wr_tpr1_and_tpr5": "",
            })

        if not candidates:
            continue
        min_tpr5 = min(wr for wr, _, _, _ in candidates)
        tpr1_candidates = [wr for wr, _, ok_tpr1, _ in candidates if ok_tpr1]
        min_both = min(tpr1_candidates) if tpr1_candidates else ""
        for row in out:
            if row["dataset"] == dataset and row["n_ft"] == n_ft and row["n_query"] == n_query:
                row["frontier_min_wr_tpr5"] = min_tpr5
                row["frontier_min_wr_tpr1_and_tpr5"] = min_both

    write_rows(
        Path(args.output),
        [
            "dataset", "n_ft", "n_query", "wr_target", "detector", "auc",
            "tpr_at_fpr_001", "tpr_at_fpr_005", "passes_tpr5_gate",
            "passes_tpr1_gate", "expected_n_wm", "information_forbidden",
            "frontier_min_wr_tpr5", "frontier_min_wr_tpr1_and_tpr5",
        ],
        out,
    )
    print(f"[build_lowwr_query_frontier] wrote {args.output} ({len(out)} rows)")


if __name__ == "__main__":
    main()
