"""
Generate final paper-style tables and figures from completed experiments.

Output folder:
  /root/autodl-tmp/final_table_picture

The script is intentionally defensive: it only summarizes completed
checkpoints and marks missing/running items as pending in README.md.
"""
from __future__ import annotations

import csv
import glob
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


RUNS = Path("/root/autodl-tmp/runs")
OUT = Path("/root/autodl-tmp/final_table_picture")
TABLES = OUT / "tables"
FIGS = OUT / "figures"
VIZ = OUT / "visualizations"


def load_json(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def ensure_dirs() -> None:
    for d in [OUT, TABLES, FIGS, VIZ]:
        d.mkdir(parents=True, exist_ok=True)


def latest(pattern: str) -> Optional[Path]:
    files = sorted(glob.glob(pattern))
    return Path(files[-1]) if files else None


def write_csv(name: str, rows: List[Dict[str, Any]]) -> Path:
    path = TABLES / f"{name}.csv"
    if not rows:
        path.write_text("", encoding="utf-8")
        return path
    keys: List[str] = []
    for r in rows:
        for k in r.keys():
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in keys})
    return path


def write_md_table(name: str, rows: List[Dict[str, Any]]) -> Path:
    path = TABLES / f"{name}.md"
    if not rows:
        path.write_text("_No completed rows yet._\n", encoding="utf-8")
        return path
    keys: List[str] = []
    for r in rows:
        for k in r.keys():
            if k not in keys:
                keys.append(k)
    lines = []
    lines.append("| " + " | ".join(keys) + " |")
    lines.append("| " + " | ".join(["---"] * len(keys)) + " |")
    for r in rows:
        vals = []
        for k in keys:
            v = r.get(k, "")
            if isinstance(v, float):
                if abs(v) >= 1000 or (0 < abs(v) < 1e-3):
                    vals.append(f"{v:.3e}")
                else:
                    vals.append(f"{v:.4f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def save_table(name: str, rows: List[Dict[str, Any]]) -> None:
    write_csv(name, rows)
    write_md_table(name, rows)


def psnr(a: Image.Image, b: Image.Image) -> float:
    aa = np.asarray(a.resize((512, 512))).astype(np.float32) / 255.0
    bb = np.asarray(b.resize((512, 512))).astype(np.float32) / 255.0
    mse = float(np.mean((aa - bb) ** 2))
    return 100.0 if mse <= 1e-12 else 10.0 * math.log10(1.0 / mse)


def load_images(folder: Path, n: int = 16) -> List[Image.Image]:
    files = sorted([p for p in folder.glob("*.png")])[:n]
    return [Image.open(p).convert("RGB") for p in files]


def quality_summary(clean_dir: Path, wm_dir: Path, n: int = 100) -> Dict[str, Any]:
    clean = load_images(clean_dir, n)
    wm = load_images(wm_dir, n)
    vals = [psnr(c, w) for c, w in zip(clean, wm)]
    if not vals:
        return {"psnr_mean": "", "psnr_std": "", "n": 0}
    return {"psnr_mean": float(np.mean(vals)), "psnr_std": float(np.std(vals)), "n": len(vals)}


def family_of_attack(name: str) -> str:
    if name.startswith("DistCom"):
        return "DistCom"
    if name.startswith("Dist-"):
        return "Distortion"
    if name.startswith("Regen"):
        return "Regeneration"
    if name.startswith("Rinse"):
        return "Rinse"
    if name.startswith("AdvEmb"):
        return "Adversarial"
    return "Other"


def quality_norm(psnr_val: float, lpips_val: float) -> float:
    psnr_part = max(0.0, min(1.0, 1.0 - (psnr_val - 10.0) / 40.0))
    if lpips_val is None or lpips_val < 0:
        return psnr_part
    lpips_part = max(0.0, min(1.0, lpips_val / 0.5))
    return 0.5 * (psnr_part + lpips_part)


def summarize_waves() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rows = []
    family_rows = []
    for tag in ["v1-5", "v2-1-base"]:
        wp = latest(str(RUNS / tag / "results" / "waves_robustness" / "*" / "waves_results.json"))
        if not wp:
            continue
        data = load_json(wp)
        base = data.get("baseline", {})
        if base:
            rows.append({
                "base_model": tag,
                "attack": "No_attack",
                "variant": "baseline",
                "family": "Baseline",
                "auc": base.get("auc"),
                "tpr_at_fpr_001": base.get("tpr_at_fpr_001"),
                "tpr_at_fpr_005": base.get("tpr_at_fpr_005"),
                "t_statistic": base.get("t_statistic"),
                "psnr": "",
                "lpips": "",
                "run": str(wp.parent),
            })
        for key, item in data.get("attacks", {}).items():
            if "error" in item:
                rows.append({"base_model": tag, "attack": item.get("attack", key), "variant": item.get("variant", ""), "error": item["error"], "run": str(wp.parent)})
                continue
            det = item.get("detection", {})
            q = item.get("quality", {})
            atk = item.get("attack", key.split("__")[0])
            rows.append({
                "base_model": tag,
                "attack": atk,
                "variant": item.get("variant", ""),
                "family": family_of_attack(atk),
                "auc": det.get("auc"),
                "tpr_at_fpr_001": det.get("tpr_at_fpr_001"),
                "tpr_at_fpr_005": det.get("tpr_at_fpr_005"),
                "t_statistic": det.get("t_statistic"),
                "psnr": q.get("psnr_mean"),
                "lpips": q.get("lpips_mean"),
                "quality_norm": quality_norm(float(q.get("psnr_mean", 0) or 0), float(q.get("lpips_mean", -1) or -1)),
                "run": str(wp.parent),
            })
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r.get("attack") == "No_attack" or "error" in r:
            continue
        grouped[(r["base_model"], r["attack"])].append(r)
    for (tag, atk), items in grouped.items():
        aucs = [float(x["auc"]) for x in items if x.get("auc") != "" and x.get("auc") is not None]
        qs = [float(x.get("quality_norm", 0)) for x in items if x.get("quality_norm") not in ("", None)]
        tprs = [float(x.get("tpr_at_fpr_005", 0)) for x in items if x.get("tpr_at_fpr_005") not in ("", None)]
        if aucs:
            family_rows.append({
                "base_model": tag,
                "attack": atk,
                "family": family_of_attack(atk),
                "n_variants": len(items),
                "avg_auc": float(np.mean(aucs)),
                "min_auc": float(np.min(aucs)),
                "avg_tpr_at_5pct_fpr": float(np.mean(tprs)) if tprs else "",
                "avg_quality_degradation": float(np.mean(qs)) if qs else "",
            })
    return rows, sorted(family_rows, key=lambda x: (x["base_model"], x["avg_auc"]))


def plot_waves(rows: List[Dict[str, Any]], family_rows: List[Dict[str, Any]]) -> None:
    completed = [r for r in rows if r.get("attack") != "No_attack" and "error" not in r and r.get("auc") is not None]
    if completed:
        fig, ax = plt.subplots(figsize=(10, 7))
        colors = {
            "Distortion": "#1f77b4",
            "DistCom": "#ff7f0e",
            "Regeneration": "#2ca02c",
            "Rinse": "#d62728",
            "Adversarial": "#9467bd",
            "Other": "#7f7f7f",
        }
        for fam in sorted(set(r.get("family", "Other") for r in completed)):
            items = [r for r in completed if r.get("family") == fam and r.get("base_model") == "v1-5"]
            if not items:
                continue
            ax.scatter(
                [float(r.get("quality_norm", 0)) for r in items],
                [float(r.get("auc", 0)) for r in items],
                label=fam,
                alpha=0.8,
                s=70,
                color=colors.get(fam, "#7f7f7f"),
                edgecolor="black",
                linewidth=0.4,
            )
        ax.set_xlabel("Normalized quality degradation (higher = more degradation)")
        ax.set_ylabel("Detection AUC after fine-tuning")
        ax.set_title("WAVES attacks migrated to training data: Performance vs Quality (v1-5)")
        ax.axhline(0.5, color="red", linestyle="--", alpha=0.4, label="random")
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(FIGS / "fig_01_waves_perf_vs_quality_v1-5.png", dpi=200)
        plt.close(fig)
    if family_rows:
        for tag in sorted(set(r["base_model"] for r in family_rows)):
            rows_tag = [r for r in family_rows if r["base_model"] == tag]
            rows_tag = sorted(rows_tag, key=lambda x: x["avg_auc"])
            fig, ax = plt.subplots(figsize=(10, max(4, 0.35 * len(rows_tag))))
            ax.barh([r["attack"] for r in rows_tag], [r["avg_auc"] for r in rows_tag], color="#4c78a8")
            ax.axvline(0.5, color="red", linestyle="--", alpha=0.5)
            ax.set_xlim(0, 1.05)
            ax.set_xlabel("Average AUC across strength levels")
            ax.set_title(f"WAVES attack leaderboard, lower AUC = stronger attack ({tag})")
            fig.tight_layout()
            fig.savefig(FIGS / f"fig_02_waves_attack_leaderboard_{tag}.png", dpi=200)
            plt.close(fig)


def summarize_dwbench_audit() -> List[Dict[str, Any]]:
    rows = []
    root = RUNS / "dwbench_v1-5" / "results" / "dwbench_audit"
    for cp in sorted(root.glob("*/*/*/checkpoint.json")):
        data = load_json(cp)
        p = data.get("params", {})
        res = data.get("results", {})
        metrics = res.get("P3_finetune_detect", {})
        if not metrics:
            continue
        rows.append({
            "dataset": p.get("dataset_name", cp.parents[2].name),
            "method": p.get("method", cp.parents[1].name),
            "auc": metrics.get("auc"),
            "tpr_at_fpr_001": metrics.get("tpr_at_fpr_001"),
            "tpr_at_fpr_005": metrics.get("tpr_at_fpr_005"),
            "tpr_at_fpr_010": metrics.get("tpr_at_fpr_010"),
            "p_value": metrics.get("p_value", ""),
            "t_statistic": metrics.get("t_statistic", ""),
            "run": str(cp.parent),
        })
    return sorted(rows, key=lambda x: (x["dataset"], x["method"]))


def plot_dwbench_audit(rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    datasets = sorted(set(r["dataset"] for r in rows))
    methods = sorted(set(r["method"] for r in rows))
    mat = np.full((len(methods), len(datasets)), np.nan)
    for r in rows:
        mat[methods.index(r["method"]), datasets.index(r["dataset"])] = float(r.get("auc", np.nan))
    fig, ax = plt.subplots(figsize=(1.8 * len(datasets) + 4, 0.45 * len(methods) + 3))
    im = ax.imshow(mat, vmin=0, vmax=1, cmap="viridis")
    ax.set_xticks(range(len(datasets)), datasets)
    ax.set_yticks(range(len(methods)), methods)
    ax.set_title("DWBench-style dataset auditing: AUC")
    for i in range(len(methods)):
        for j in range(len(datasets)):
            if not np.isnan(mat[i, j]):
                ax.text(j, i, f"{mat[i,j]:.2f}", ha="center", va="center", color="white" if mat[i,j] < 0.65 else "black")
    fig.colorbar(im, ax=ax, label="AUC")
    fig.tight_layout()
    fig.savefig(FIGS / "fig_03_dwbench_audit_auc_heatmap.png", dpi=200)
    plt.close(fig)


def summarize_wr_sweep() -> List[Dict[str, Any]]:
    rows = []
    root = RUNS / "dwbench_wr_v1-5" / "results" / "dwbench_wr_sweep"
    for cp in sorted(root.glob("*/*/checkpoint.json")):
        data = load_json(cp)
        dataset = data.get("params", {}).get("dataset_name", cp.parents[1].name)
        summary = data.get("results", {}).get("SUMMARY", {})
        for _, item in summary.items():
            rows.append({
                "dataset": dataset,
                "n_ft": item.get("n_ft"),
                "WR": item.get("wr"),
                "VSR": item.get("vsr"),
                "AUC_mean": item.get("auc_mean"),
                "n_wm_mean": item.get("n_wm_mean"),
                "P_hit_ge1": item.get("hit_prob_ge1"),
                "P_hit_ge2": item.get("hit_prob_ge2"),
                "P_hit_ge5": item.get("hit_prob_ge5"),
                "run": str(cp.parent),
            })
    return sorted(rows, key=lambda x: (x["dataset"], int(x["n_ft"]), -float(x["WR"])))


def plot_wr(rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    for metric, fname, title in [
        ("AUC_mean", "fig_04_wr_sweep_auc", "WR × fine-tuning size: mean AUC"),
        ("VSR", "fig_05_wr_sweep_vsr", "WR × fine-tuning size: VSR"),
    ]:
        for dataset in sorted(set(r["dataset"] for r in rows)):
            sub = [r for r in rows if r["dataset"] == dataset and r.get(metric) is not None]
            if not sub:
                continue
            nfts = sorted(set(int(r["n_ft"]) for r in sub))
            wrs = sorted(set(float(r["WR"]) for r in sub), reverse=True)
            mat = np.full((len(wrs), len(nfts)), np.nan)
            for r in sub:
                mat[wrs.index(float(r["WR"])), nfts.index(int(r["n_ft"]))] = float(r[metric])
            fig, ax = plt.subplots(figsize=(1.35 * len(nfts) + 4, 0.42 * len(wrs) + 3))
            im = ax.imshow(mat, vmin=0, vmax=1, cmap="magma")
            ax.set_xticks(range(len(nfts)), nfts)
            ax.set_yticks(range(len(wrs)), [f"{100*w:g}%" for w in wrs])
            ax.set_xlabel("n_ft: number of stolen/fine-tuning images")
            ax.set_ylabel("WR: watermark rate")
            ax.set_title(f"{title} ({dataset})")
            for i in range(len(wrs)):
                for j in range(len(nfts)):
                    if not np.isnan(mat[i, j]):
                        ax.text(j, i, f"{mat[i,j]:.2f}", ha="center", va="center", color="white" if mat[i,j] < 0.55 else "black", fontsize=8)
            fig.colorbar(im, ax=ax, label=metric)
            fig.tight_layout()
            fig.savefig(FIGS / f"{fname}_{dataset}.png", dpi=200)
            plt.close(fig)

    # analytic hit probability map for ultra-low WR discussion
    nfts = [5, 30, 200, 600, 5000, 10000, 25000, 50000, 100000]
    wrs = [1.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.001, 0.0005, 0.0002]
    mat = np.zeros((len(wrs), len(nfts)))
    for i, wr in enumerate(wrs):
        for j, n in enumerate(nfts):
            mat[i, j] = 1.0 - (1.0 - wr) ** n
    fig, ax = plt.subplots(figsize=(13, 6))
    im = ax.imshow(mat, vmin=0, vmax=1, cmap="viridis")
    ax.set_xticks(range(len(nfts)), nfts, rotation=30)
    ax.set_yticks(range(len(wrs)), [f"{100*w:g}%" for w in wrs])
    ax.set_xlabel("n_ft")
    ax.set_ylabel("WR")
    ax.set_title("Analytic hit probability: P(at least one watermarked image stolen)")
    for i in range(len(wrs)):
        for j in range(len(nfts)):
            ax.text(j, i, f"{mat[i,j]:.2f}", ha="center", va="center", color="white" if mat[i,j] < 0.55 else "black", fontsize=7)
    fig.colorbar(im, ax=ax, label="P(hit ≥ 1)")
    fig.tight_layout()
    fig.savefig(FIGS / "fig_06_analytic_hit_probability.png", dpi=200)
    plt.close(fig)


def summarize_multiuser() -> List[Dict[str, Any]]:
    rows = []
    root = RUNS / "dwbench_remaining_v1-5" / "results" / "dwbench_multiuser_overlap"
    for cp in sorted(root.glob("*/*/checkpoint.json")):
        data = load_json(cp)
        dataset = data.get("params", {}).get("dataset_name", cp.parents[1].name)
        for phase, phase_res in data.get("results", {}).items():
            if not isinstance(phase_res, dict):
                continue
            for key, m in phase_res.items():
                if isinstance(m, dict) and "auc" in m:
                    rows.append({
                        "dataset": dataset,
                        "scenario": phase,
                        "verified_key": key,
                        "auc": m.get("auc"),
                        "tpr_at_fpr_001": m.get("tpr_at_fpr_001"),
                        "tpr_at_fpr_005": m.get("tpr_at_fpr_005"),
                        "p_value": m.get("p_value", ""),
                        "t_statistic": m.get("t_statistic", ""),
                        "run": str(cp.parent),
                    })
    return rows


def summarize_finetune_attacks() -> List[Dict[str, Any]]:
    rows = []
    root = RUNS / "dwbench_remaining_v1-5" / "results" / "finetune_wbench_attacks"
    for cp in sorted(root.glob("*/*/checkpoint.json")):
        data = load_json(cp)
        dataset = data.get("params", {}).get("dataset_name", cp.parents[1].name)
        for attack, m in data.get("results", {}).items():
            if isinstance(m, dict) and "auc" in m:
                rows.append({
                    "dataset": dataset,
                    "attack": attack,
                    "auc": m.get("auc"),
                    "tpr_at_fpr_001": m.get("tpr_at_fpr_001"),
                    "tpr_at_fpr_005": m.get("tpr_at_fpr_005"),
                    "p_value": m.get("p_value", ""),
                    "t_statistic": m.get("t_statistic", ""),
                    "run": str(cp.parent),
                })
    return rows


def summarize_quality() -> List[Dict[str, Any]]:
    rows = []
    for cp in sorted((RUNS / "dwbench_v1-5" / "results" / "dwbench_audit").glob("*/*/*/checkpoint.json")):
        data = load_json(cp)
        p = data.get("params", {})
        run = cp.parent
        clean_dir = run / "clean_base"
        wm_dir = run / "wm_train"
        if clean_dir.is_dir() and wm_dir.is_dir():
            q = quality_summary(clean_dir, wm_dir, 100)
            rows.append({
                "dataset": p.get("dataset_name", cp.parents[2].name),
                "method": p.get("method", cp.parents[1].name),
                "psnr_clean_vs_watermarked": q.get("psnr_mean"),
                "psnr_std": q.get("psnr_std"),
                "n_pairs": q.get("n"),
                "run": str(run),
            })
    return rows


def make_montage(images: List[Tuple[str, Image.Image]], path: Path, cell: int = 180) -> None:
    if not images:
        return
    n = len(images)
    w = cell * n
    h = cell + 35
    canvas = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (label, img) in enumerate(images):
        im = img.convert("RGB").resize((cell, cell), Image.LANCZOS)
        canvas.paste(im, (i * cell, 0))
        draw.text((i * cell + 5, cell + 8), label[:22], fill=(0, 0, 0))
    canvas.save(path)


def make_visualizations() -> None:
    # Watermark quality example from the first available DWBench audit run.
    cands = sorted((RUNS / "dwbench_v1-5" / "results" / "dwbench_audit").glob("*/*/*"))
    for run in cands:
        clean = load_images(run / "clean_base", 1)
        wm = load_images(run / "wm_train", 1)
        if clean and wm:
            make_montage([
                ("clean training image", clean[0]),
                ("watermarked image", wm[0]),
            ], VIZ / "viz_01_clean_vs_watermarked.png")
            break

    # Attack visualization from a watermarked image.
    base = None
    for run in cands:
        wm = load_images(run / "wm_train", 1)
        if wm:
            base = wm[0].resize((512, 512))
            break
    if base is not None:
        # Simple visual attacks matching WAVES/FineTune-WBench families.
        buf = Image.new("RGB", base.size)
        jpeg_buf = None
        import io
        jpeg_buf = io.BytesIO()
        base.save(jpeg_buf, format="JPEG", quality=50)
        jpeg_buf.seek(0)
        jpeg = Image.open(jpeg_buf).convert("RGB")
        rot = base.rotate(15, resample=Image.BICUBIC)
        blur = base.filter(ImageFilter.GaussianBlur(3))
        arr = np.asarray(base).astype(np.float32) / 255.0
        rng = np.random.RandomState(0)
        noise = Image.fromarray(np.clip((arr + rng.randn(*arr.shape) * 0.05) * 255, 0, 255).astype(np.uint8))
        crop = base.crop((64, 64, 448, 448)).resize(base.size, Image.LANCZOS)
        make_montage([
            ("watermarked", base),
            ("JPEG q50", jpeg),
            ("rotation 15", rot),
            ("blur r3", blur),
            ("noise sigma .05", noise),
            ("resized crop", crop),
        ], VIZ / "viz_02_attack_examples.png", cell=160)


def write_readme(
    waves_rows: List[Dict[str, Any]],
    dw_rows: List[Dict[str, Any]],
    wr_rows: List[Dict[str, Any]],
    multi_rows: List[Dict[str, Any]],
    ft_rows: List[Dict[str, Any]],
    quality_rows: List[Dict[str, Any]],
) -> None:
    lines = []
    lines.append("# Final Tables and Pictures")
    lines.append("")
    lines.append("This folder is a snapshot of completed experiments. Running jobs are not forced into the tables until their checkpoints exist.")
    lines.append("")
    lines.append("## Core Concepts (beginner friendly)")
    lines.append("")
    lines.append("- `WR` means watermark rate: the fraction of stolen/fine-tuning images that carry the watermark.")
    lines.append("- `n_ft` means how many images the attacker uses to fine-tune the model.")
    lines.append("- `n_wm` means how many of those `n_ft` images are actually watermarked.")
    lines.append("- `n_query` means how many images the auditor samples from the suspect model for detection.")
    lines.append("- `AUC` measures whether watermarked-model outputs score higher than clean outputs; 0.5 is random, 1.0 is perfect.")
    lines.append("- `TPR@1%FPR` means detection rate when false alarms are limited to 1%.")
    lines.append("- `TPR@5%FPR` is the DWBench-style operating point used in many tables.")
    lines.append("- `VSR` means verification success rate over repeated trials.")
    lines.append("- `p-value` and `t-statistic` come from a one-sided Welch t-test over watermark scores.")
    lines.append("")
    lines.append("The radioactive detector computes a score for each generated image:")
    lines.append("")
    lines.append("```text")
    lines.append("score(x) = < VAE.encode(x) - mu_clean, secret_carrier >")
    lines.append("```")
    lines.append("")
    lines.append("The dataset-level invariant is that outputs from a model trained on protected data should have a positive mean score.")
    lines.append("")
    lines.append("## First-principles boundary")
    lines.append("")
    lines.append("For random data theft:")
    lines.append("")
    lines.append("```text")
    lines.append("n_wm ~ Binomial(n_ft, WR)")
    lines.append("signal roughly scales with n_wm, beta, and training coupling")
    lines.append("t-stat roughly scales as sqrt(n_query) * signal / noise")
    lines.append("```")
    lines.append("")
    lines.append("Therefore ultra-low WR such as 0.02% is only meaningful in large-scale theft. With `n_ft=600`, the expected number of watermarked images at 0.02% WR is only 0.12, so most trials contain no evidence source.")
    lines.append("")
    lines.append("## Tables")
    lines.append("")
    lines.append("- `tables/table_01_dwbench_audit_methods.*`: DWBench-style method comparison on prepared datasets.")
    lines.append("- `tables/table_02_waves_attack_variants.*`: every completed WAVES attack variant.")
    lines.append("- `tables/table_03_waves_attack_families.*`: averaged WAVES leaderboard by attack family.")
    lines.append("- `tables/table_04_wr_sweep_summary.*`: `n_ft × WR` feasibility map data.")
    lines.append("- `tables/table_05_multiuser_overlap.*`: DWBench RQ3/RQ4 multi-watermark and multi-user results.")
    lines.append("- `tables/table_06_finetune_wbench_attacks.*`: natural distortion / DeAttack-style results.")
    lines.append("- `tables/table_07_watermark_quality.*`: PSNR between clean and watermarked training images.")
    lines.append("")
    lines.append("## Figures")
    lines.append("")
    lines.append("- `figures/fig_01_waves_perf_vs_quality_v1-5.png`: WAVES Performance vs Quality scatter.")
    lines.append("- `figures/fig_02_waves_attack_leaderboard_*.png`: attack potency leaderboard; lower AUC means stronger attack.")
    lines.append("- `figures/fig_03_dwbench_audit_auc_heatmap.png`: method × dataset AUC heatmap.")
    lines.append("- `figures/fig_04_wr_sweep_auc_*.png`: WR × n_ft AUC heatmap.")
    lines.append("- `figures/fig_05_wr_sweep_vsr_*.png`: WR × n_ft VSR heatmap.")
    lines.append("- `figures/fig_06_analytic_hit_probability.png`: theoretical chance that a stolen subset contains at least one watermarked image.")
    lines.append("")
    lines.append("## Visualizations")
    lines.append("")
    lines.append("- `visualizations/viz_01_clean_vs_watermarked.png`: visual comparison of a clean training image and its watermarked version.")
    lines.append("- `visualizations/viz_02_attack_examples.png`: examples of JPEG, rotation, blur, noise, and crop attacks.")
    lines.append("")
    lines.append("## Completed row counts")
    lines.append("")
    lines.append(f"- WAVES variants: {len(waves_rows)} rows")
    lines.append(f"- DWBench audit rows: {len(dw_rows)} rows")
    lines.append(f"- WR sweep rows: {len(wr_rows)} rows")
    lines.append(f"- Multi-user/overlap rows: {len(multi_rows)} rows")
    lines.append(f"- FineTune-WBench attack rows: {len(ft_rows)} rows")
    lines.append(f"- Watermark quality rows: {len(quality_rows)} rows")
    lines.append("")
    lines.append("## What is still pending")
    lines.append("")
    lines.append("- Official heavyweight FT-Shield / SIREN / DIAGNOSIS full pipelines are downloaded but not all fully integrated into final tables.")
    lines.append("- Custom Diffusion and SVDiff are not implemented locally; do not claim full FineTune-WBench downstream coverage for these yet.")
    lines.append("- Ultra-low WR=0.02% needs large-scale `n_ft >= 25k` and larger `n_query`; current 600-image sweeps are not enough to prove it.")
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ensure_dirs()
    waves_rows, waves_family = summarize_waves()
    save_table("table_02_waves_attack_variants", waves_rows)
    save_table("table_03_waves_attack_families", waves_family)
    plot_waves(waves_rows, waves_family)

    dw_rows = summarize_dwbench_audit()
    save_table("table_01_dwbench_audit_methods", dw_rows)
    plot_dwbench_audit(dw_rows)

    wr_rows = summarize_wr_sweep()
    save_table("table_04_wr_sweep_summary", wr_rows)
    plot_wr(wr_rows)

    multi_rows = summarize_multiuser()
    save_table("table_05_multiuser_overlap", multi_rows)

    ft_rows = summarize_finetune_attacks()
    save_table("table_06_finetune_wbench_attacks", ft_rows)

    quality_rows = summarize_quality()
    save_table("table_07_watermark_quality", quality_rows)

    make_visualizations()
    write_readme(waves_rows, dw_rows, wr_rows, multi_rows, ft_rows, quality_rows)
    print(f"[DONE] final tables and pictures written to {OUT}")


if __name__ == "__main__":
    main()
