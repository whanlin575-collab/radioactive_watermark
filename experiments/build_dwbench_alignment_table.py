"""Build DWBench / FineTune-WBench alignment tables (Acc + TPR@5%FPR).

Both benchmarks use Acc (detection accuracy at fixed threshold) as headline,
which is more lenient than our TPR@1%/TPR@5% audit. To answer reviewers
"why your TPR is lower than DiffusionShield's 100% Acc", we report both
metrics in an Appendix table per dataset and per fine-tune method.

Acc definition (matching DWBench Eq.):
  threshold = median(neg_scores)  # or any fixed threshold from training set
  Acc = ( #pos_above_thr + #neg_below_thr ) / (n_pos + n_neg)

For our LSR scores we use thr = mean(neg_scores) + 0.0  (matching the
"sample significance" convention in DWBench Section 4.4).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np

WORKSPACE = Path("/root/autodl-tmp")
RUNS = WORKSPACE / "runs"
TABLES = WORKSPACE / "final_table_picture" / "opening_snapshot" / "tables"
TABLES.mkdir(parents=True, exist_ok=True)


def acc_from_scores(pos: np.ndarray, neg: np.ndarray) -> float:
    """Acc with median-of-neg threshold (DWBench-style sample significance)."""
    if pos.size == 0 or neg.size == 0:
        return 0.0
    thr = float(np.median(neg))
    correct_pos = int((pos >= thr).sum())
    correct_neg = int((neg < thr).sum())
    return float((correct_pos + correct_neg) / (pos.size + neg.size))


def acc_at_fpr(pos: np.ndarray, neg: np.ndarray, alpha: float = 0.05) -> Dict[str, float]:
    """Acc at threshold that yields target FPR alpha on neg pool."""
    if pos.size == 0 or neg.size == 0:
        return {"acc": 0.0, "tpr": 0.0, "thr": float("inf")}
    thr = float(np.quantile(neg, 1.0 - alpha, method="higher"))
    tpr = float((pos >= thr).mean())
    fpr = float((neg >= thr).mean())
    acc = float(((pos >= thr).sum() + (neg < thr).sum()) / (pos.size + neg.size))
    return {"acc": acc, "tpr": tpr, "fpr": fpr, "thr": thr}


def load_run_scores(run_dir: Path, phase_keys: List[str]) -> Dict[str, Dict[str, np.ndarray]]:
    """Load raw pos/neg scores for given phase keys from a run dir."""
    out = {}
    ck = run_dir / "checkpoint.json"
    if not ck.exists():
        return out
    data = json.loads(ck.read_text())
    for k in phase_keys:
        payload = (data.get("results", {}) or {}).get(k)
        if not isinstance(payload, dict):
            continue
        pos_p = payload.get("pos_scores_file")
        neg_p = payload.get("neg_scores_file")
        if not pos_p or not neg_p:
            continue
        try:
            pos = np.load(run_dir / pos_p)
            neg = np.load(run_dir / neg_p)
        except Exception:
            continue
        out[k] = {"pos": pos, "neg": neg, "metric": payload}
    return out


def latest_run(parent: Path) -> Path | None:
    if not parent.is_dir():
        return None
    cands = [p for p in parent.iterdir() if p.is_dir() and p.name[:4].isdigit()]
    if not cands:
        return None
    return max(cands, key=lambda p: p.name)


def write_csv(path: Path, fieldnames: List[str], rows: Iterable[Dict[str, Any]]) -> int:
    rows = list(rows)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return len(rows)


def round4(v: float) -> float:
    return float(np.round(v, 4))


def build_dwbench_audit_alignment() -> int:
    """Map our final-protocol DWBench audit to (Acc, TPR@5%) per dataset."""
    rows: List[Dict[str, Any]] = []
    for ds in ["celeba", "pokemon", "wikiart"]:
        for tag, parent in [
            ("Final protocol (ours)", RUNS / "final_protocol_v1-5/results/dwbench_audit" / ds / "lsr"),
            ("Residual LSR β=3", RUNS / "residual_formal_v1-5/results/dwbench_audit" / ds / "lsr"),
        ]:
            run = latest_run(parent)
            if run is None:
                continue
            scores = load_run_scores(run, ["P3_finetune_detect"])
            payload = scores.get("P3_finetune_detect")
            if not payload:
                continue
            pos = payload["pos"]
            neg = payload["neg"]
            metric = payload["metric"]
            acc_med = acc_from_scores(pos, neg)
            acc05 = acc_at_fpr(pos, neg, 0.05)
            acc01 = acc_at_fpr(pos, neg, 0.01)
            rows.append({
                "dataset": ds,
                "method": tag,
                "Acc_median_neg": round4(acc_med),
                "Acc_at_5pct_FPR": round4(acc05["acc"]),
                "TPR_at_5pct_FPR": round4(acc05["tpr"]),
                "Acc_at_1pct_FPR": round4(acc01["acc"]),
                "TPR_at_1pct_FPR": round4(acc01["tpr"]),
                "AUC": round4(metric.get("auc", 0.0)),
                "run": str(run),
            })
    n = write_csv(
        TABLES / "table_13_dwbench_acc_alignment.csv",
        ["dataset", "method", "Acc_median_neg",
         "Acc_at_5pct_FPR", "TPR_at_5pct_FPR",
         "Acc_at_1pct_FPR", "TPR_at_1pct_FPR", "AUC", "run"],
        rows,
    )
    return n


def build_finetune_wbench_alignment() -> int:
    """Map our 8-attack finetune-WBench results to (Acc, TPR@5%, TPR@1%, AUC) table."""
    rows: List[Dict[str, Any]] = []
    candidates = [
        ("Robust (ours)", RUNS / "finetune_wbench_robust_v1-5/results/finetune_wbench_robust"),
        ("Per-attack (ours)", RUNS / "finetune_wbench_final_v1-5/results/finetune_wbench_attacks"),
    ]
    attack_list = ["jpeg50", "jpeg75", "noise002", "noise005",
                   "blur2", "blur5", "vae", "vae2x"]
    for ds in ["celeba", "pokemon", "wikiart"]:
        for tag, base in candidates:
            run = latest_run(base / ds) if (base / ds).is_dir() else None
            if run is None:
                continue
            scores = load_run_scores(run, attack_list)
            for atk in attack_list:
                payload = scores.get(atk)
                if not payload:
                    continue
                pos = payload["pos"]
                neg = payload["neg"]
                metric = payload["metric"]
                acc_med = acc_from_scores(pos, neg)
                acc05 = acc_at_fpr(pos, neg, 0.05)
                acc01 = acc_at_fpr(pos, neg, 0.01)
                rows.append({
                    "dataset": ds,
                    "method": tag,
                    "attack": atk,
                    "Acc_median_neg": round4(acc_med),
                    "Acc_at_5pct_FPR": round4(acc05["acc"]),
                    "TPR_at_5pct_FPR": round4(acc05["tpr"]),
                    "Acc_at_1pct_FPR": round4(acc01["acc"]),
                    "TPR_at_1pct_FPR": round4(acc01["tpr"]),
                    "AUC": round4(metric.get("auc", 0.0)),
                    "run": str(run),
                })
    return write_csv(
        TABLES / "table_14_finetune_wbench_acc_alignment.csv",
        ["dataset", "method", "attack", "Acc_median_neg",
         "Acc_at_5pct_FPR", "TPR_at_5pct_FPR",
         "Acc_at_1pct_FPR", "TPR_at_1pct_FPR", "AUC", "run"],
        rows,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["audit", "wbench", "all"], default="all")
    args = parser.parse_args()
    if args.task in ("audit", "all"):
        n = build_dwbench_audit_alignment()
        print(f"[align] DWBench audit alignment rows={n}")
    if args.task in ("wbench", "all"):
        n = build_finetune_wbench_alignment()
        print(f"[align] FineTune-WBench attack alignment rows={n}")


if __name__ == "__main__":
    main()
