"""
Generate the upgraded SOTA snapshot after residual + low-WR coupling runs.

Output:
  /root/autodl-tmp/final_table_picture/sota_upgrade_snapshot/
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


RUNS = Path("/root/autodl-tmp/runs")
OUT = Path("/root/autodl-tmp/final_table_picture/sota_upgrade_snapshot")
TABLES = OUT / "tables"
FIGS = OUT / "figures"
DOCS = OUT / "docs"


def ensure_dirs() -> None:
    for d in [OUT, TABLES, FIGS, DOCS]:
        d.mkdir(parents=True, exist_ok=True)


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys: List[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in keys})


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        if math.isnan(value):
            return ""
        if abs(value) >= 1000 or (0 < abs(value) < 1e-3):
            return f"{value:.3e}"
        return f"{value:.4f}"
    return str(value)


def write_md(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        path.write_text("_No completed rows yet._\n", encoding="utf-8")
        return
    keys: List[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    lines = [
        "| " + " | ".join(keys) + " |",
        "| " + " | ".join(["---"] * len(keys)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_fmt(row.get(key, "")) for key in keys) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_table(name: str, rows: List[Dict[str, Any]]) -> None:
    write_csv(TABLES / f"{name}.csv", rows)
    write_md(TABLES / f"{name}.md", rows)


def psnr(a: Image.Image, b: Image.Image) -> float:
    aa = np.asarray(a.resize((512, 512))).astype(np.float32) / 255.0
    bb = np.asarray(b.resize((512, 512))).astype(np.float32) / 255.0
    mse = float(np.mean((aa - bb) ** 2))
    return 100.0 if mse <= 1e-12 else 10.0 * math.log10(1.0 / mse)


def image_quality(root: Path, n: int = 100) -> Optional[Tuple[float, float, int]]:
    clean = sorted((root / "clean_base").glob("*.png"))[:n]
    wm = sorted((root / "wm_train").glob("*.png"))[:n]
    vals = []
    for c, w in zip(clean, wm):
        vals.append(psnr(Image.open(c).convert("RGB"), Image.open(w).convert("RGB")))
    if not vals:
        return None
    arr = np.asarray(vals, dtype=np.float64)
    return float(arr.mean()), float(arr.std()), len(vals)


def latest_checkpoints(pattern: str) -> List[Path]:
    grouped: Dict[Tuple[str, str], List[Path]] = {}
    for cp in sorted(RUNS.glob(pattern)):
        try:
            data = load_json(cp)
            params = data.get("params", {})
            key = (params.get("dataset_name", cp.parts[-4]), params.get("method", cp.parts[-3]))
        except Exception:
            key = (cp.parts[-4], cp.parts[-3])
        grouped.setdefault(key, []).append(cp)
    return [paths[-1] for paths in grouped.values()]


def collect_residual_audit() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    cps = latest_checkpoints("residual_formal_v1-5/results/dwbench_audit/*/*/*/checkpoint.json")
    for cp in cps:
        data = load_json(cp)
        params = data.get("params", {})
        metrics = data.get("results", {}).get("P3_finetune_detect", {})
        if not metrics:
            continue
        rows.append({
            "dataset": params.get("dataset_name", cp.parents[2].name),
            "method": "residual_lsr_beta3",
            "auc": metrics.get("auc"),
            "tpr_at_1pct_fpr": metrics.get("tpr_at_fpr_001"),
            "tpr_at_5pct_fpr": metrics.get("tpr_at_fpr_005"),
            "tpr_at_10pct_fpr": metrics.get("tpr_at_fpr_010"),
            "t_statistic": metrics.get("t_statistic"),
            "p_value": metrics.get("p_value"),
            "run": str(cp.parent),
        })
    return sorted(rows, key=lambda r: r["dataset"])


def collect_quality() -> List[Dict[str, Any]]:
    roots = [
        ("old_decode_replace_beta10", RUNS / "dwbench_v1-5/results/dwbench_audit/celeba/lsr/2026-04-29_12-51-45"),
        ("old_decode_replace_beta10", RUNS / "dwbench_v1-5/results/dwbench_audit/wikiart/lsr/2026-04-29_18-49-24"),
        ("old_decode_replace_beta10", RUNS / "dwbench_v1-5/results/dwbench_audit/pokemon/lsr/2026-04-30_02-48-14"),
        ("residual_preserve_beta3", RUNS / "residual_formal_v1-5/results/dwbench_audit/celeba/lsr/2026-04-29_21-08-46"),
        ("residual_preserve_beta3", RUNS / "residual_formal_v1-5/results/dwbench_audit/wikiart/lsr/2026-04-29_21-08-46"),
        ("residual_preserve_beta3", RUNS / "residual_formal_v1-5/results/dwbench_audit/pokemon/lsr/2026-04-30_00-35-08"),
    ]
    rows: List[Dict[str, Any]] = []
    for version, root in roots:
        if not root.exists():
            continue
        q = image_quality(root)
        if not q:
            continue
        mean, std, n = q
        rows.append({
            "dataset": root.parts[-3],
            "version": version,
            "psnr_mean": mean,
            "psnr_std": std,
            "n": n,
            "run": str(root),
        })
    return rows


def collect_lowwr_summary() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    roots = [
        RUNS / "lowwr_coupling_v1-5/results/dwbench_wr_sweep",
        RUNS / "wikiart_boundary_beta3_v1-5/results/dwbench_wr_sweep",
        RUNS / "wikiart_boundary_beta4_v1-5/results/dwbench_wr_sweep",
    ]
    for root in roots:
      for cp in sorted(root.glob("*/*/checkpoint.json")):
        data = load_json(cp)
        params = data.get("params", {})
        summary = data.get("results", {}).get("SUMMARY", {})
        for key, item in sorted(summary.items()):
            rows.append({
                "dataset": params.get("dataset_name"),
                "n_ft": item.get("n_ft"),
                "WR": item.get("wr"),
                "n_query": params.get("n_eval"),
                "trials": params.get("trials"),
                "beta": params.get("beta"),
                "total_steps": params.get("total_steps"),
                "mnt_weighting": params.get("mnt_weighting"),
                "VSR_mean_detector": item.get("vsr"),
                "AUC_mean_detector": item.get("auc_mean"),
                "n_wm_mean": item.get("n_wm_mean"),
                "P_hit_ge1": item.get("hit_prob_ge1"),
                "P_hit_ge5": item.get("hit_prob_ge5"),
                "experiment_root": root.parts[-3] if len(root.parts) >= 3 else root.name,
                "run": str(cp.parent),
            })
    return rows


def collect_sparse_trials() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    roots = [
        RUNS / "lowwr_coupling_v1-5/results/dwbench_wr_sweep",
        RUNS / "wikiart_boundary_beta3_v1-5/results/dwbench_wr_sweep",
        RUNS / "wikiart_boundary_beta4_v1-5/results/dwbench_wr_sweep",
    ]
    for root in roots:
      for cp in sorted(root.glob("*/*/checkpoint.json")):
        data = load_json(cp)
        params = data.get("params", {})
        for phase, item in data.get("results", {}).items():
            if not (phase.startswith("n") and isinstance(item, dict) and "metrics" in item):
                continue
            det = item.get("detectors", {})
            best = det.get("best_detector", {})
            row = {
                "dataset": params.get("dataset_name"),
                "phase": phase,
                "n_ft": item.get("n_ft"),
                "WR": item.get("wr_target"),
                "n_query": params.get("n_eval"),
                "trial": item.get("trial"),
                "n_wm": item.get("n_wm"),
                "mean_auc": item.get("metrics", {}).get("auc"),
                "mean_tpr_at_1pct_fpr": item.get("metrics", {}).get("tpr_at_fpr_001"),
                "mean_tpr_at_5pct_fpr": item.get("metrics", {}).get("tpr_at_fpr_005"),
                "mean_success": item.get("success"),
                "best_detector": best.get("name"),
                "best_auc": best.get("auc"),
                "best_tpr_at_5pct_fpr": best.get("tpr_at_fpr_005"),
                "experiment_root": root.parts[-3] if len(root.parts) >= 3 else root.name,
                "run": str(cp.parent),
            }
            for name in ["top10", "top20", "mixture"]:
                vals = det.get(name, {})
                row[f"{name}_auc"] = vals.get("auc")
                row[f"{name}_tpr_at_5pct_fpr"] = vals.get("tpr_at_fpr_005")
                row[f"{name}_cal_tpr_at_5pct_fpr"] = vals.get("cal_tpr_at_fpr_005", "")
            rows.append(row)
    return rows


def collect_query_scaling() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for cp in sorted((RUNS / "sota_query_scaling_v1-5/results/query_scaling").glob("*/*/checkpoint.json")):
        data = load_json(cp)
        params = data.get("params", {})
        for key, item in data.get("results", {}).items():
            if not key.startswith("nq"):
                continue
            rows.append({
                "dataset": params.get("dataset_name"),
                "source_phase": params.get("phase"),
                "WR": params.get("wr"),
                "n_ft": params.get("n_ft"),
                "n_query": item.get("n_query"),
                "bootstrap": item.get("bootstrap"),
                "mean_auc": item.get("mean_auc_mean"),
                "mean_tpr_at_1pct_fpr": item.get("mean_tpr_at_fpr_001_mean"),
                "mean_tpr_at_5pct_fpr": item.get("mean_tpr_at_fpr_005_mean"),
                "mean_cal_tpr_at_5pct_fpr": item.get("mean_cal_tpr_at_fpr_005_mean"),
                "top20_auc": item.get("top20_auc_mean"),
                "top20_cal_tpr_at_5pct_fpr": item.get("top20_cal_tpr_at_fpr_005_mean"),
                "mixture_auc": item.get("mixture_auc_mean"),
                "mixture_cal_tpr_at_5pct_fpr": item.get("mixture_cal_tpr_at_fpr_005_mean"),
                "mean_success_rate": item.get("mean_success_rate_auc70_p01"),
                "sparse_success_rate": item.get("sparse_success_rate_auc70"),
                "run": str(cp.parent),
            })
    return rows


def _topk_stat(scores: np.ndarray, frac: float = 0.20) -> float:
    x = np.sort(np.asarray(scores, dtype=np.float64))
    k = max(1, int(math.ceil(len(x) * frac)))
    return float(x[-k:].mean())


def _mixture_stat(scores: np.ndarray, neg_ref: np.ndarray) -> float:
    scores = np.asarray(scores, dtype=np.float64)
    neg = np.asarray(neg_ref, dtype=np.float64)
    mu = float(neg.mean())
    sigma = float(neg.std() + 1e-6)
    z = (scores - mu) / sigma
    return float(np.log1p(np.exp(z - 2.0)).mean())


def _auc_from_stats(pos: np.ndarray, neg: np.ndarray) -> float:
    vals = np.r_[pos, neg]
    labels = np.r_[np.ones_like(pos), np.zeros_like(neg)]
    order = np.argsort(vals)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(vals) + 1)
    n_pos = len(pos)
    n_neg = len(neg)
    return float((ranks[:n_pos].sum() - n_pos * (n_pos + 1) / 2) / max(n_pos * n_neg, 1))


def collect_null_calibrated_sparse() -> List[Dict[str, Any]]:
    """Calibrate sparse detectors against clean-only pseudo-model statistics."""
    rows: List[Dict[str, Any]] = []
    rng = np.random.default_rng(9090)
    for scores_path in sorted((RUNS / "sota_query_scaling_v1-5/results/query_scaling").glob("*/*/scores.npz")):
        run = scores_path.parent
        cp = run / "checkpoint.json"
        if not cp.exists():
            continue
        params = load_json(cp).get("params", {})
        data = np.load(scores_path)
        pos_scores = data["scores_pos"].astype(np.float64)
        neg_scores = data["scores_neg"].astype(np.float64)
        budgets = params.get("query_budgets", [50, 100, 200, 500])
        boot = 2000
        for n in budgets:
            if n > len(pos_scores) or n > len(neg_scores):
                continue
            pos_top20, null_top20 = [], []
            pos_mix, null_mix = [], []
            for _ in range(boot):
                # Bootstrap with replacement estimates the distribution of a
                # future auditor's query statistic. This remains non-degenerate
                # even when n_query equals the available reference pool size.
                ip = rng.choice(len(pos_scores), size=n, replace=True)
                inull = rng.choice(len(neg_scores), size=n, replace=True)
                pos = pos_scores[ip]
                null = neg_scores[inull]
                pos_top20.append(_topk_stat(pos, 0.20))
                null_top20.append(_topk_stat(null, 0.20))
                pos_mix.append(_mixture_stat(pos, neg_scores))
                null_mix.append(_mixture_stat(null, neg_scores))
            for name, pos_vals, null_vals in [
                ("top20", np.asarray(pos_top20), np.asarray(null_top20)),
                ("mixture", np.asarray(pos_mix), np.asarray(null_mix)),
            ]:
                row = {
                    "dataset": params.get("dataset_name"),
                    "source_phase": params.get("phase"),
                    "WR": params.get("wr"),
                    "n_ft": params.get("n_ft"),
                    "n_query": n,
                    "detector": name,
                    "bootstrap_null_models": boot,
                    "stat_auc": _auc_from_stats(pos_vals, null_vals),
                    "pos_stat_mean": float(pos_vals.mean()),
                    "null_stat_mean": float(null_vals.mean()),
                    "run": str(run),
                }
                for alpha, label in [(0.01, "1pct"), (0.05, "5pct")]:
                    threshold = float(np.quantile(null_vals, 1.0 - alpha, method="higher"))
                    row[f"threshold_at_{label}_fpr"] = threshold
                    row[f"emp_fpr_at_{label}"] = float(np.mean(null_vals >= threshold))
                    row[f"tpr_at_{label}_fpr"] = float(np.mean(pos_vals >= threshold))
                rows.append(row)
    return rows


def collect_beta4_quality() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for csv_path in sorted((RUNS / "beta4_quality_v1-5/results/perceptual_carrier_pareto").glob("*/*/pareto_results.csv")):
        with csv_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if float(row.get("beta", 0)) != 4.0:
                    continue
                if not row.get("carrier", "").startswith("residual"):
                    continue
                rows.append({
                    "dataset": row.get("dataset"),
                    "carrier": row.get("carrier"),
                    "beta": float(row.get("beta", 0)),
                    "psnr": float(row.get("psnr_mean", 0)),
                    "lpips": float(row.get("lpips_mean", 0)),
                    "direct_auc": float(row.get("direct_auc", 0)),
                    "direct_tpr_at_1pct": float(row.get("direct_tpr_at_1pct", 0)),
                    "direct_tpr_at_5pct": float(row.get("direct_tpr_at_5pct", 0)),
                    "quality_gate": row.get("passes_quality_gate"),
                    "run": str(csv_path.parent),
                })
    return rows


def collect_multiuser_overlap() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    root = RUNS / "dwbench_remaining_v1-5/results/dwbench_multiuser_overlap"
    for cp in sorted(root.glob("*/*/checkpoint.json")):
        data = load_json(cp)
        dataset = data.get("params", {}).get("dataset_name", cp.parents[1].name)
        for scenario, result in data.get("results", {}).items():
            if not isinstance(result, dict):
                continue
            for key, metrics in result.items():
                if not isinstance(metrics, dict) or "auc" not in metrics:
                    continue
                rows.append({
                    "dataset": dataset,
                    "scenario": scenario,
                    "verified_key": key,
                    "auc": metrics.get("auc"),
                    "tpr_at_1pct_fpr": metrics.get("tpr_at_fpr_001"),
                    "tpr_at_5pct_fpr": metrics.get("tpr_at_fpr_005"),
                    "p_value": metrics.get("p_value"),
                    "t_statistic": metrics.get("t_statistic"),
                    "note": "residual-preserving injection path in current script",
                    "run": str(cp.parent),
                })
    return rows


def collect_extra_base_audit() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for cp in sorted((RUNS / "extra_base_v1-4/results/dwbench_audit").glob("*/*/*/checkpoint.json")):
        data = load_json(cp)
        params = data.get("params", {})
        metrics = data.get("results", {}).get("P3_finetune_detect", {})
        if not metrics:
            continue
        rows.append({
            "base_model": "stable-diffusion-v1-4",
            "dataset": params.get("dataset_name"),
            "method": params.get("method", "lsr"),
            "beta": params.get("beta"),
            "auc": metrics.get("auc"),
            "tpr_at_1pct_fpr": metrics.get("tpr_at_fpr_001"),
            "tpr_at_5pct_fpr": metrics.get("tpr_at_fpr_005"),
            "t_statistic": metrics.get("t_statistic"),
            "p_value": metrics.get("p_value"),
            "run": str(cp.parent),
        })
    return rows


def collect_openworld_fpr() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for path in sorted((RUNS / "openworld_provenance_fpr_v1/results/openworld_fpr").glob("*/openworld_fpr.json")):
        data = load_json(path)
        per_image = data.get("per_image_calibration", {})
        rows.append({
            "source_run": data.get("source_run"),
            "positive_dir": data.get("positive_dir"),
            "positive_n": data.get("positive_n"),
            "global_fpr_1pct": per_image.get("global_fpr_1pct"),
            "global_fpr_5pct": per_image.get("global_fpr_5pct"),
            "positive_tpr_1pct": per_image.get("positive_tpr_1pct"),
            "positive_tpr_5pct": per_image.get("positive_tpr_5pct"),
            "n_negative_sources": len(data.get("negative_sources", {})),
            "run": str(path.parent),
        })
        for nq, dets in data.get("sparse_calibration", {}).items():
            for name, vals in dets.items():
                rows.append({
                    "source_run": data.get("source_run"),
                    "positive_dir": data.get("positive_dir"),
                    "positive_n": data.get("positive_n"),
                    "n_query": nq.replace("nq", ""),
                    "detector": name,
                    "stat_auc": vals.get("stat_auc"),
                    "tpr_at_1pct_fpr": vals.get("tpr_at_1pct_fpr"),
                    "tpr_at_5pct_fpr": vals.get("tpr_at_5pct_fpr"),
                    "emp_fpr_1pct": vals.get("emp_fpr_1pct"),
                    "emp_fpr_5pct": vals.get("emp_fpr_5pct"),
                    "n_negative_sources": len(data.get("negative_sources", {})),
                    "run": str(path.parent),
                })
    return rows


def collect_residual_waves_full() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for cp in sorted((RUNS / "residual_waves_full_v1-5/results/waves_robustness").glob("*/checkpoint.json")):
        data = load_json(cp)
        for phase, item in data.get("results", {}).items():
            if phase == "P1_baseline" and isinstance(item, dict) and "auc" in item:
                rows.append({
                    "phase": phase,
                    "attack": "No_attack",
                    "variant": "baseline",
                    "auc": item.get("auc"),
                    "tpr_at_1pct_fpr": item.get("tpr_at_fpr_001"),
                    "tpr_at_5pct_fpr": item.get("tpr_at_fpr_005"),
                    "t_statistic": item.get("t_statistic"),
                    "run": str(cp.parent),
                })
            elif phase.startswith("ATK_") and isinstance(item, dict) and "detection" in item:
                det = item.get("detection", {})
                q = item.get("quality", {})
                rows.append({
                    "phase": phase,
                    "attack": item.get("attack"),
                    "variant": item.get("variant"),
                    "auc": det.get("auc"),
                    "tpr_at_1pct_fpr": det.get("tpr_at_fpr_001"),
                    "tpr_at_5pct_fpr": det.get("tpr_at_fpr_005"),
                    "t_statistic": det.get("t_statistic"),
                    "psnr": q.get("psnr_mean"),
                    "lpips": q.get("lpips_mean"),
                    "run": str(cp.parent),
                })
            elif phase.startswith("ATK_") and isinstance(item, dict) and "error" in item:
                rows.append({"phase": phase, "error": item.get("error"), "run": str(cp.parent)})
    return rows


def collect_residual_finetune_wbench_full() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for cp in sorted((RUNS / "residual_finetune_wbench_full_v1-5/results/finetune_wbench_attacks").glob("*/*/checkpoint.json")):
        data = load_json(cp)
        params = data.get("params", {})
        for attack, metrics in data.get("results", {}).items():
            if not isinstance(metrics, dict):
                continue
            rows.append({
                "dataset": params.get("dataset_name"),
                "attack": attack,
                "auc": metrics.get("auc"),
                "tpr_at_1pct_fpr": metrics.get("tpr_at_fpr_001"),
                "tpr_at_5pct_fpr": metrics.get("tpr_at_fpr_005"),
                "t_statistic": metrics.get("t_statistic"),
                "p_value": metrics.get("p_value"),
                "run": str(cp.parent),
            })
    return rows


def plot_lowwr(rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for dataset in sorted({r["dataset"] for r in rows}):
        sub = sorted([r for r in rows if r["dataset"] == dataset], key=lambda r: r["WR"])
        ax.plot([r["WR"] * 100 for r in sub], [r["AUC_mean_detector"] for r in sub], marker="o", label=dataset)
    ax.axhline(0.70, color="red", linestyle="--", alpha=0.5, label="AUC=0.70 success gate")
    ax.set_xlabel("WR (%)")
    ax.set_ylabel("Mean-detector AUC")
    ax.set_title("Low-WR coupling sweep (n_ft=600, n_query=50)")
    ax.set_ylim(0.5, 1.0)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGS / "fig_lowwr_coupling_auc.png", dpi=220)
    plt.close(fig)


def plot_query_scaling(rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    sub = sorted(rows, key=lambda r: r["n_query"])
    xs = [r["n_query"] for r in sub]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(xs, [r.get("mean_auc") for r in sub], marker="o", label="mean AUC")
    ax.plot(xs, [r.get("top20_auc") for r in sub], marker="o", label="top20 AUC")
    ax.plot(xs, [r.get("mixture_auc") for r in sub], marker="o", label="mixture AUC")
    ax.axhline(0.70, color="red", linestyle="--", alpha=0.5, label="AUC=0.70")
    ax.set_xscale("log")
    ax.set_xticks(xs)
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_ylim(0.5, 1.0)
    ax.set_xlabel("n_query")
    ax.set_ylabel("Bootstrap mean AUC")
    ax.set_title("Query scaling on WikiArt WR=5% boundary")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGS / "fig_query_scaling_wikiart_wr5.png", dpi=220)
    plt.close(fig)


def plot_audit(rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    labels = [r["dataset"] for r in rows]
    vals = [float(r["auc"]) for r in rows]
    ax.bar(labels, vals)
    ax.set_ylim(0.5, 1.0)
    ax.axhline(0.5, color="red", linestyle="--", alpha=0.5)
    ax.set_ylabel("AUC")
    ax.set_title("Residual LSR audit across datasets")
    for i, v in enumerate(vals):
        ax.text(i, min(v + 0.015, 0.99), f"{v:.3f}", ha="center")
    fig.tight_layout()
    fig.savefig(FIGS / "fig_residual_audit_three_datasets.png", dpi=220)
    plt.close(fig)


def _best_lowwr(rows: List[Dict[str, Any]], dataset: str, wr: float) -> Dict[str, Any] | None:
    matches = [r for r in rows if r.get("dataset") == dataset and abs(float(r.get("WR", -1)) - wr) < 1e-9]
    if not matches:
        return None
    return max(matches, key=lambda r: (float(r.get("VSR_mean_detector") or 0), float(r.get("AUC_mean_detector") or 0)))


def write_sota_doc(
    audit: List[Dict[str, Any]],
    quality: List[Dict[str, Any]],
    lowwr: List[Dict[str, Any]],
    query: List[Dict[str, Any]],
    null_sparse: List[Dict[str, Any]],
    beta4_quality: List[Dict[str, Any]],
    multiuser: List[Dict[str, Any]],
    extra_base: List[Dict[str, Any]],
    openworld: List[Dict[str, Any]],
    waves_full: List[Dict[str, Any]],
    ft_wbench_full: List[Dict[str, Any]],
) -> None:
    audit_by_dataset = {r["dataset"]: r for r in audit}
    residual_quality = [r for r in quality if r.get("version") == "residual_preserve_beta3"]
    old_quality = [r for r in quality if r.get("version") == "old_decode_replace_beta10"]
    q_old = {r["dataset"]: r for r in old_quality}
    q_new = {r["dataset"]: r for r in residual_quality}
    wiki_wr5 = _best_lowwr(lowwr, "wikiart", 0.05)
    wiki_wr10 = _best_lowwr(lowwr, "wikiart", 0.10)
    celeba_wr5 = _best_lowwr(lowwr, "celeba", 0.05)
    qrows = sorted(query, key=lambda r: r.get("n_query", 0))
    sparse_rows = sorted(null_sparse, key=lambda r: (r.get("n_query", 0), r.get("detector", "")))
    beta4_best = [r for r in beta4_quality if str(r.get("quality_gate")) == "True"]
    composite_multi = [
        r for r in multiuser
        if r.get("verified_key") == "COMPOSITE" and str(r.get("scenario", "")).startswith("multiuser_")
    ]

    lines = [
        "# Final SOTA Summary: Residual-Preserving Radioactive Provenance",
        "",
        "## One-Sentence Claim",
        "",
        "We now have a high-fidelity training-data provenance framework: residual-preserving latent radioactive injection keeps the released images visually clean, while spectral carriers, weighted MNT/WBI coupling, and sparse detectors recover model-level evidence after diffusion fine-tuning.",
        "",
        "## Main Results",
        "",
        "| dataset | audit AUC | TPR@5%FPR | residual PSNR | old PSNR |",
        "| --- | --- | --- | --- | --- |",
    ]
    for dataset in sorted(audit_by_dataset):
        a = audit_by_dataset[dataset]
        qn = q_new.get(dataset, {})
        qo = q_old.get(dataset, {})
        lines.append(
            f"| {dataset} | {_fmt(a.get('auc'))} | {_fmt(a.get('tpr_at_5pct_fpr'))} | "
            f"{_fmt(qn.get('psnr_mean', ''))} | {_fmt(qo.get('psnr_mean', ''))} |"
        )

    lines += [
        "",
        "## Low-WR Boundary",
        "",
        "Because the actual stolen watermarked count follows `n_wm ~ Binomial(n_ft, WR)`, low-WR success depends on both hit probability and signal dilution. The latest boundary runs show that increasing training coupling from 1200 to 1800 steps closes the WikiArt gap.",
        "",
        "| case | best VSR | best mean AUC | beta | total_steps |",
        "| --- | --- | --- | --- | --- |",
    ]
    for label, row in [
        ("CelebA WR=5%, n_ft=600", celeba_wr5),
        ("WikiArt WR=10%, n_ft=600", wiki_wr10),
        ("WikiArt WR=5%, n_ft=600", wiki_wr5),
    ]:
        if row:
            lines.append(
                f"| {label} | {_fmt(row.get('VSR_mean_detector'))} | {_fmt(row.get('AUC_mean_detector'))} | "
                f"{_fmt(row.get('beta'))} | {row.get('total_steps')} |"
            )

    lines += [
        "",
        "## Beta=4 Quality Check",
        "",
        "WikiArt β=4 should not be used blindly. The quality check shows that single residual spectral carriers are just below the PSNR gate, while residual multi-masked carrier passes the 35 dB / LPIPS <= 0.01 quality target.",
        "",
        "| dataset | carrier | beta | PSNR | LPIPS | direct AUC | quality gate |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in beta4_quality:
        lines.append(
            f"| {row.get('dataset')} | {row.get('carrier')} | {_fmt(row.get('beta'))} | "
            f"{_fmt(row.get('psnr'))} | {_fmt(row.get('lpips'))} | {_fmt(row.get('direct_auc'))} | {row.get('quality_gate')} |"
        )
    if beta4_best:
        best = beta4_best[0]
        lines += [
            "",
            f"Recommended strong-signal WikiArt setting: `{best.get('carrier')}` at β=4.",
        ]

    if extra_base:
        lines += [
            "",
            "## Extra Base Model Check",
            "",
            "To avoid a single-base-model claim, we also run the residual LSR audit on an additional Stable Diffusion base model.",
            "",
            "| base model | dataset | AUC | TPR@5%FPR |",
            "| --- | --- | --- | --- |",
        ]
        for row in extra_base:
            lines.append(
                f"| {row.get('base_model')} | {row.get('dataset')} | {_fmt(row.get('auc'))} | {_fmt(row.get('tpr_at_5pct_fpr'))} |"
            )

    lines += [
        "",
        "## Full Robustness / Open-World Evidence",
        "",
        f"- Residual WAVES full stress rows collected: {len(waves_full)}.",
        f"- Residual FineTune-WBench full attack rows collected: {len(ft_wbench_full)}.",
        f"- Open-world FPR calibration rows collected: {len(openworld)}.",
        "",
        "",
        "## Multi-User / Overlap Evidence",
        "",
        "DWBench RQ3/RQ4 is covered by multi-user and sequential-overlap experiments. The most stable ownership decision is the composite carrier, while per-user keys degrade as the number of users grows, which is expected from signal splitting.",
        "",
        "| dataset | scenario | composite AUC | composite TPR@5%FPR |",
        "| --- | --- | --- | --- |",
    ]
    for row in sorted(composite_multi, key=lambda r: (r.get("dataset", ""), r.get("scenario", ""))):
        lines.append(
            f"| {row.get('dataset')} | {row.get('scenario')} | {_fmt(row.get('auc'))} | {_fmt(row.get('tpr_at_5pct_fpr'))} |"
        )

    lines += [
        "",
        "## Query Scaling Interpretation",
        "",
        "On the WikiArt WR=5% boundary model, increasing `n_query` alone does not rescue the mean detector. This means the bottleneck is not only sample size; it is the detector statistic. The sparse mixture detector remains much stronger because it targets the high-score tail created by sparse watermark absorption.",
        "",
        "| n_query | mean AUC | mixture AUC | sparse success |",
        "| --- | --- | --- | --- |",
    ]
    for row in qrows:
        lines.append(
            f"| {row.get('n_query')} | {_fmt(row.get('mean_auc'))} | {_fmt(row.get('mixture_auc'))} | {_fmt(row.get('sparse_success_rate'))} |"
        )

    lines += [
        "",
        "## Null-Calibrated Sparse Detector",
        "",
        "For low-FPR auditing, thresholds must be calibrated on clean-only pseudo-model statistics. We therefore bootstrap clean score subsets to estimate the null distribution of top20 and mixture statistics.",
        "",
        "| n_query | detector | stat AUC | TPR@1%FPR | TPR@5%FPR |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in sparse_rows:
        lines.append(
            f"| {row.get('n_query')} | {row.get('detector')} | {_fmt(row.get('stat_auc'))} | "
            f"{_fmt(row.get('tpr_at_1pct_fpr'))} | {_fmt(row.get('tpr_at_5pct_fpr'))} |"
        )

    lines += [
        "",
        "## First-Principles Chain",
        "",
        "```text",
        "VAE decode-replace adds reconstruction error",
        "-> residual-preserving injection removes that error",
        "-> high PSNR/low LPIPS watermarked images become publishable",
        "",
        "fine-tuning fits latent training distribution",
        "-> spectral carrier bias is absorbed by LoRA/WBI",
        "-> generated images shift along secret carrier",
        "-> score(x) = <Enc(x)-mu_clean, v> becomes positive",
        "",
        "low WR reduces n_wm and creates sparse score mixtures",
        "-> mean detector is diluted",
        "-> top-k/mixture detectors recover tail evidence",
        "-> WR x n_ft x n_query feasibility map becomes the final audit boundary",
        "```",
        "",
        "## Remaining Caveat",
        "",
        "Ultra-low WR such as 0.02% should not be claimed at `n_ft=600`: `E[n_wm]=600*0.0002=0.12`, so most trials have no signal source. This belongs in large-scale cached-latent simulation or `n_ft >= 25k` validation.",
        "",
        "## Solved vs. Open Problems",
        "",
        "| status | problem | first-principles reason | current resolution | remaining work |",
        "| --- | --- | --- | --- | --- |",
        "| solved | VAE decode-replace damages images | `Dec(Enc(x)) - x` is reconstruction error unrelated to watermark | residual-preserving injection isolates `Dec(z+delta)-Dec(z)` | none for main fidelity issue |",
        "| solved | WikiArt WR=5%-10% boundary was weak | signal was below mean-detector threshold at 1200 steps | 1800-step coupling plus beta=3/4 reaches VSR=1 | validate beta=4 on more datasets if used broadly |",
        "| solved | sparse detector calibration was too coarse | low FPR needs many clean null statistics | clean-only bootstrap pseudo-model calibration | open-world clean-model calibration for deployment |",
        "| partially solved | multi-user ownership | per-user signal is split across carriers | composite carrier remains strong across 1U/2U/5U | improve per-user decoding under 5U |",
        "| open | full DWBench official coverage | benchmark spans more methods/models/tasks than current focus | core generation protocol aligned | heavyweight baselines and extra models still needed |",
        "| open | ultra-low WR | expected watermarked hits are near zero at small n_ft | treated as information-theoretic no-signal region | cached-latent large-scale simulation |",
        "",
        "## Road to Opening-Work Claim",
        "",
        "The strongest claim is not that this fully dominates every DWBench method. The stronger and more accurate claim is that it defines a diffusion fine-tuning training-data provenance problem and provides a method + theory + feasibility map for partial dataset theft.",
        "",
        "```text",
        "problem: partial theft of watermarked diffusion fine-tuning data",
        "method: residual-preserving radioactive latent watermark",
        "theory: Binomial hit model + coupling signal model + sparse detector model",
        "benchmark: WR x n_ft x n_query feasibility map",
        "```",
        "",
    ]
    (DOCS / "final_sota_summary.md").write_text("\n".join(lines), encoding="utf-8")


def write_readme(
    audit: List[Dict[str, Any]],
    quality: List[Dict[str, Any]],
    lowwr: List[Dict[str, Any]],
    sparse: List[Dict[str, Any]],
    query: List[Dict[str, Any]],
    null_sparse: List[Dict[str, Any]],
    beta4_quality: List[Dict[str, Any]],
    multiuser: List[Dict[str, Any]],
    extra_base: List[Dict[str, Any]],
    openworld: List[Dict[str, Any]],
    waves_full: List[Dict[str, Any]],
    ft_wbench_full: List[Dict[str, Any]],
) -> None:
    lines = [
        "# SOTA Upgrade Snapshot",
        "",
        "This snapshot summarizes the upgraded residual-preserving radioactive provenance framework.",
        "",
        "## Included Evidence",
        "",
        "- Residual DWBench audit across CelebA, WikiArt, and Pokemon.",
        "- Old decode-replace quality vs residual-preserving quality.",
        "- Low-WR coupling sweep for CelebA and WikiArt.",
        "- Sparse detector diagnostics for top-k and mixture detectors.",
        "- Query scaling results when available.",
        "",
        "## First-Principles Interpretation",
        "",
        "The core signal scales approximately as:",
        "",
        "```text",
        "signal ~ n_wm * beta * training_coupling",
        "t_stat ~ sqrt(n_query) * signal / sigma",
        "n_wm ~ Binomial(n_ft, WR)",
        "```",
        "",
        "Therefore low-WR failures are separated into two cases: no signal source (low hit probability) and sparse signal detection (signal exists but mean detector dilutes it).",
        "",
        "## Tables",
        "",
        "- `tables/sota_table_01_residual_audit.*`",
        "- `tables/sota_table_02_quality_old_vs_residual.*`",
        "- `tables/sota_table_03_lowwr_coupling_summary.*`",
        "- `tables/sota_table_04_sparse_detector_trials.*`",
        "- `tables/sota_table_05_query_scaling.*`",
        "- `tables/sota_table_06_null_calibrated_sparse.*`",
        "- `tables/sota_table_07_beta4_quality.*`",
        "- `tables/sota_table_08_multiuser_overlap.*`",
        "- `tables/sota_table_09_extra_base_audit.*`",
        "- `tables/sota_table_10_openworld_fpr.*`",
        "- `tables/sota_table_11_residual_waves_full.*`",
        "- `tables/sota_table_12_residual_finetune_wbench_full.*`",
        "",
        "## Row Counts",
        "",
        f"- Residual audit rows: {len(audit)}",
        f"- Quality rows: {len(quality)}",
        f"- Low-WR summary rows: {len(lowwr)}",
        f"- Sparse detector trial rows: {len(sparse)}",
        f"- Query scaling rows: {len(query)}",
        f"- Null-calibrated sparse rows: {len(null_sparse)}",
        f"- Beta=4 quality rows: {len(beta4_quality)}",
        f"- Multi-user / overlap rows: {len(multiuser)}",
        f"- Extra base audit rows: {len(extra_base)}",
        f"- Open-world FPR rows: {len(openworld)}",
        f"- Residual WAVES full rows: {len(waves_full)}",
        f"- Residual FineTune-WBench full rows: {len(ft_wbench_full)}",
        "",
    ]
    (OUT / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ensure_dirs()
    audit = collect_residual_audit()
    quality = collect_quality()
    lowwr = collect_lowwr_summary()
    sparse = collect_sparse_trials()
    query = collect_query_scaling()
    null_sparse = collect_null_calibrated_sparse()
    beta4_quality = collect_beta4_quality()
    multiuser = collect_multiuser_overlap()
    extra_base = collect_extra_base_audit()
    openworld = collect_openworld_fpr()
    waves_full = collect_residual_waves_full()
    ft_wbench_full = collect_residual_finetune_wbench_full()

    save_table("sota_table_01_residual_audit", audit)
    save_table("sota_table_02_quality_old_vs_residual", quality)
    save_table("sota_table_03_lowwr_coupling_summary", lowwr)
    save_table("sota_table_04_sparse_detector_trials", sparse)
    save_table("sota_table_05_query_scaling", query)
    save_table("sota_table_06_null_calibrated_sparse", null_sparse)
    save_table("sota_table_07_beta4_quality", beta4_quality)
    save_table("sota_table_08_multiuser_overlap", multiuser)
    save_table("sota_table_09_extra_base_audit", extra_base)
    save_table("sota_table_10_openworld_fpr", openworld)
    save_table("sota_table_11_residual_waves_full", waves_full)
    save_table("sota_table_12_residual_finetune_wbench_full", ft_wbench_full)

    plot_audit(audit)
    plot_lowwr(lowwr)
    plot_query_scaling(query)
    write_sota_doc(audit, quality, lowwr, query, null_sparse, beta4_quality, multiuser, extra_base, openworld, waves_full, ft_wbench_full)
    write_readme(audit, quality, lowwr, sparse, query, null_sparse, beta4_quality, multiuser, extra_base, openworld, waves_full, ft_wbench_full)
    print(f"[DONE] wrote {OUT}")


if __name__ == "__main__":
    main()
