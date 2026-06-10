"""
Generate residual-formal snapshot tables, figures, visualizations, and
beginner-friendly derivation document.

Output:
  /root/autodl-tmp/final_table_picture/residual_formal_snapshot/
"""
from __future__ import annotations

import csv
import glob
import io
import json
import math
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


OUT = Path("/root/autodl-tmp/final_table_picture/residual_formal_snapshot")
TABLES = OUT / "tables"
FIGS = OUT / "figures"
VIZ = OUT / "visualizations"
DOCS = OUT / "docs"
RUNS = Path("/root/autodl-tmp/runs")


def ensure_dirs() -> None:
    for d in [OUT, TABLES, FIGS, VIZ, DOCS]:
        d.mkdir(parents=True, exist_ok=True)


def load_json(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_csv(path: str | Path) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys: List[str] = []
    for row in rows:
        for k in row:
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in keys})


def write_md_table(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        path.write_text("_No completed rows yet._\n", encoding="utf-8")
        return
    keys: List[str] = []
    for row in rows:
        for k in row:
            if k not in keys:
                keys.append(k)
    lines = ["| " + " | ".join(keys) + " |", "| " + " | ".join(["---"] * len(keys)) + " |"]
    for row in rows:
        vals = []
        for k in keys:
            v = row.get(k, "")
            if isinstance(v, float):
                vals.append(f"{v:.4f}" if abs(v) >= 1e-3 else f"{v:.3e}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_table(name: str, rows: List[Dict[str, Any]]) -> None:
    write_csv(TABLES / f"{name}.csv", rows)
    write_md_table(TABLES / f"{name}.md", rows)


def psnr(a: Image.Image, b: Image.Image) -> float:
    aa = np.asarray(a.resize((512, 512))).astype(np.float32) / 255.0
    bb = np.asarray(b.resize((512, 512))).astype(np.float32) / 255.0
    mse = float(np.mean((aa - bb) ** 2))
    return 100.0 if mse <= 1e-12 else 10.0 * math.log10(1.0 / mse)


def list_pngs(folder: Path, n: int = 10) -> List[Path]:
    return sorted(folder.glob("*.png"))[:n] if folder.is_dir() else []


def load_first(folder: Path) -> Image.Image | None:
    files = list_pngs(folder, 1)
    return Image.open(files[0]).convert("RGB") if files else None


def make_montage(items: List[Tuple[str, Image.Image]], path: Path, cell: int = 220) -> None:
    if not items:
        return
    canvas = Image.new("RGB", (cell * len(items), cell + 42), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (label, img) in enumerate(items):
        canvas.paste(img.resize((cell, cell), Image.LANCZOS), (i * cell, 0))
        draw.text((i * cell + 5, cell + 10), label[:28], fill=(0, 0, 0))
    canvas.save(path)


def collect_pareto() -> Tuple[List[Dict[str, Any]], Dict[str, Path]]:
    rows: List[Dict[str, Any]] = []
    paths: Dict[str, Path] = {}
    for p in sorted(Path("/root/autodl-tmp/runs/perceptual_pareto_v2_residual/results/perceptual_carrier_pareto").glob("*/*/pareto_results.csv")):
        dataset = p.parents[1].name
        paths[dataset] = p.parent
        for r in read_csv(p):
            row = {
                "dataset": dataset,
                "carrier": r["carrier"],
                "beta": float(r["beta"]),
                "psnr": float(r["psnr_mean"]),
                "lpips": float(r["lpips_mean"]),
                "direct_auc": float(r["direct_auc"]),
                "direct_tpr_at_1pct": float(r["direct_tpr_at_1pct"]),
                "direct_tpr_at_5pct": float(r["direct_tpr_at_5pct"]),
                "direct_signal": float(r["direct_signal_mean"]),
                "quality_gate": r["passes_quality_gate"],
                "run": str(p.parent),
            }
            rows.append(row)
    return rows, paths


def collect_residual_audit() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for cp in sorted((RUNS / "residual_formal_v1-5/results/dwbench_audit").glob("*/*/*/checkpoint.json")):
        d = load_json(cp)
        p = d.get("params", {})
        m = d.get("results", {}).get("P3_finetune_detect", {})
        if not m:
            continue
        rows.append({
            "dataset": p.get("dataset_name", cp.parents[2].name),
            "method": "residual_lsr_beta3",
            "auc": m.get("auc"),
            "tpr_at_1pct_fpr": m.get("tpr_at_fpr_001"),
            "tpr_at_5pct_fpr": m.get("tpr_at_fpr_005"),
            "tpr_at_10pct_fpr": m.get("tpr_at_fpr_010"),
            "t_statistic": m.get("t_statistic"),
            "p_value": m.get("p_value"),
            "run": str(cp.parent),
        })
    return rows


def collect_old_vs_residual_quality() -> List[Dict[str, Any]]:
    rows = []
    # Old LSR paths from earlier snapshot.
    old_roots = [
        Path("/root/autodl-tmp/runs/dwbench_v1-5/results/dwbench_audit/celeba/lsr/2026-04-29_12-51-45"),
        Path("/root/autodl-tmp/runs/dwbench_v1-5/results/dwbench_audit/wikiart/lsr/2026-04-29_18-49-24"),
    ]
    new_roots = [
        Path("/root/autodl-tmp/runs/residual_formal_v1-5/results/dwbench_audit/celeba/lsr/2026-04-29_21-08-46"),
        Path("/root/autodl-tmp/runs/residual_formal_v1-5/results/dwbench_audit/wikiart/lsr/2026-04-29_21-08-46"),
    ]
    for tag, roots in [("old_decode_replace_beta10", old_roots), ("residual_preserve_beta3", new_roots)]:
        for root in roots:
            if not root.exists():
                continue
            dataset = root.parts[-4]
            clean_files = list_pngs(root / "clean_base", 100)
            wm_files = list_pngs(root / "wm_train", 100)
            vals = []
            for c, w in zip(clean_files, wm_files):
                vals.append(psnr(Image.open(c).convert("RGB"), Image.open(w).convert("RGB")))
            if vals:
                rows.append({
                    "dataset": dataset,
                    "version": tag,
                    "psnr_mean": float(np.mean(vals)),
                    "psnr_std": float(np.std(vals)),
                    "n": len(vals),
                    "run": str(root),
                })
    return rows


def collect_residual_waves() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    cp = Path("/root/autodl-tmp/runs/residual_formal_v1-5/results/waves_robustness/2026-04-29_21-17-30/checkpoint.json")
    if not cp.exists():
        return rows
    d = load_json(cp)
    for phase, res in d.get("results", {}).items():
        if phase == "P1_baseline" and "auc" in res:
            rows.append({"attack": "No_attack", "variant": "baseline", "auc": res.get("auc"), "tpr_at_1pct_fpr": res.get("tpr_at_fpr_001"), "tpr_at_5pct_fpr": res.get("tpr_at_fpr_005"), "t_stat": res.get("t_statistic")})
        elif phase.startswith("ATK_") and isinstance(res, dict) and "detection" in res:
            det = res.get("detection", {})
            q = res.get("quality", {})
            rows.append({
                "attack": res.get("attack", phase),
                "variant": res.get("variant", ""),
                "auc": det.get("auc"),
                "tpr_at_1pct_fpr": det.get("tpr_at_fpr_001"),
                "tpr_at_5pct_fpr": det.get("tpr_at_fpr_005"),
                "t_stat": det.get("t_statistic"),
                "psnr": q.get("psnr_mean", ""),
                "lpips": q.get("lpips_mean", ""),
            })
    return rows


def plot_pareto(rows: List[Dict[str, Any]]) -> None:
    for dataset in sorted(set(r["dataset"] for r in rows)):
        sub = [r for r in rows if r["dataset"] == dataset]
        fig, ax = plt.subplots(figsize=(10, 7))
        for carrier in sorted(set(r["carrier"] for r in sub)):
            crows = sorted([r for r in sub if r["carrier"] == carrier], key=lambda x: x["beta"])
            ax.plot([r["psnr"] for r in crows], [r["direct_auc"] for r in crows], marker="o", label=carrier)
            for r in crows:
                if r["beta"] in {1, 2, 3, 5}:
                    ax.text(r["psnr"], r["direct_auc"], str(r["beta"]), fontsize=7)
        ax.axvline(35, color="green", linestyle="--", alpha=0.6, label="PSNR=35")
        ax.axhline(0.5, color="red", linestyle="--", alpha=0.4)
        ax.set_xlabel("PSNR clean vs watermarked (higher is better)")
        ax.set_ylabel("Direct latent detection AUC")
        ax.set_title(f"Residual-preserving Pareto frontier ({dataset})")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(FIGS / f"fig_residual_pareto_{dataset}.png", dpi=220)
        plt.close(fig)


def plot_quality(rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    labels = [f"{r['dataset']}\n{r['version'].replace('_', ' ')}" for r in rows]
    vals = [r["psnr_mean"] for r in rows]
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(labels, vals, color=["#d62728" if "old" in r["version"] else "#2ca02c" for r in rows])
    ax.axhline(35, color="green", linestyle="--", alpha=0.6, label="paper-quality target PSNR=35")
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("Old VAE-replacement watermark vs residual-preserving watermark")
    ax.tick_params(axis="x", labelrotation=20)
    ax.legend()
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, v + 0.5, f"{v:.1f}", ha="center")
    fig.tight_layout()
    fig.savefig(FIGS / "fig_quality_old_vs_residual_psnr.png", dpi=220)
    plt.close(fig)


def plot_residual_audit(rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    labels = [r["dataset"] for r in rows]
    vals = [float(r["auc"]) for r in rows]
    ax.bar(labels, vals, color="#4c78a8")
    ax.axhline(0.5, color="red", linestyle="--", alpha=0.5)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("AUC")
    ax.set_title("Residual-preserving LSR: DWBench audit AUC")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02, f"{v:.3f}", ha="center")
    fig.tight_layout()
    fig.savefig(FIGS / "fig_residual_dwbench_audit_auc.png", dpi=220)
    plt.close(fig)


def attack_examples(img: Image.Image) -> List[Tuple[str, Image.Image]]:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=50)
    buf.seek(0)
    jpeg = Image.open(buf).convert("RGB")
    rot = img.rotate(15, resample=Image.BICUBIC)
    blur = img.filter(ImageFilter.GaussianBlur(3))
    arr = np.asarray(img).astype(np.float32) / 255.0
    rng = np.random.RandomState(0)
    noise = Image.fromarray(np.clip((arr + rng.randn(*arr.shape) * 0.05) * 255, 0, 255).astype(np.uint8))
    crop = img.crop((64, 64, 448, 448)).resize(img.size, Image.LANCZOS)
    return [("watermarked", img), ("JPEG q50", jpeg), ("rotation 15", rot), ("blur r3", blur), ("noise .05", noise), ("crop", crop)]


def make_visuals() -> None:
    # Choose residual celeba if available.
    run = Path("/root/autodl-tmp/runs/residual_formal_v1-5/results/dwbench_audit/celeba/lsr/2026-04-29_21-08-46")
    if not run.exists():
        return
    clean = Image.open(sorted((run / "clean_base").glob("*.png"))[0]).convert("RGB")
    wm = Image.open(sorted((run / "wm_train").glob("*.png"))[0]).convert("RGB")
    clean.save(VIZ / "source_clean_image.png")
    wm.save(VIZ / "residual_watermarked_image.png")
    make_montage([("clean source", clean), ("residual watermarked", wm)], VIZ / "viz_residual_clean_vs_watermarked.png")
    for label, im in attack_examples(wm):
        safe = label.replace(" ", "_").replace(".", "")
        im.save(VIZ / f"attack_original_{safe}.png")
    make_montage(attack_examples(wm), VIZ / "viz_residual_attack_examples.png", cell=170)

    # Old bad visualization for contrast if available.
    old = Path("/root/autodl-tmp/final_table_picture/visualizations/viz_01_clean_vs_watermarked.png")
    if old.exists():
        shutil.copy(old, VIZ / "old_problematic_visualization_do_not_use_as_ours.png")


def write_derivation_doc(
    pareto_rows: List[Dict[str, Any]],
    audit_rows: List[Dict[str, Any]],
    quality_rows: List[Dict[str, Any]],
    waves_rows: List[Dict[str, Any]],
) -> None:
    best_celeba = [r for r in pareto_rows if r["dataset"] == "celeba" and r["carrier"].startswith("residual") and r["beta"] == 3]
    best_wiki = [r for r in pareto_rows if r["dataset"] == "wikiart" and r["carrier"].startswith("residual") and r["beta"] == 3]
    lines: List[str] = []
    lines.append("# 从零推导：为什么 residual-preserving radioactive watermark 是现在的正式方向")
    lines.append("")
    lines.append("这份文档把整个设计过程从最基础的概念开始讲起。目标是让没有水印/扩散模型背景的人，也能理解为什么我们这样设计、每一步解决什么问题、实验应该如何解释。")
    lines.append("")
    lines.append("## 1. 我们到底要保护什么？")
    lines.append("")
    lines.append("我们的任务不是给单张图片贴一个肉眼可见的标记，而是要保护一个训练数据集。攻击者可能拿这些图片去微调 Stable Diffusion/LoRA/DreamBooth 等模型。我们希望日后只通过查询可疑模型生成的图片，就能判断它是否训练过我们的数据。")
    lines.append("")
    lines.append("这个任务叫 dataset copyright auditing 或 training-data provenance。DWBench 的形式可以写成：")
    lines.append("")
    lines.append("```text")
    lines.append("D  = 原始数据集")
    lines.append("W  = 水印密钥/水印信息")
    lines.append("D* = E(D, W)  # 发布前加水印的数据集")
    lines.append("M  = 攻击者用 D* 或其中一部分微调出的模型")
    lines.append("V(M, W, D_t) -> {0,1}  # 审计器判断模型是否用了受保护数据")
    lines.append("```")
    lines.append("")
    lines.append("## 2. 为什么不能只做单图水印？")
    lines.append("")
    lines.append("Tree-Ring、Stable Signature、StegaStamp、WAVES 原始 benchmark 主要关注单图：水印图经过 JPEG/裁剪/扩散重建后还能不能解码。这和我们的目标不同。我们的目标是：水印图进入训练集以后，模型参数是否会吸收某种可检测的行为偏移。")
    lines.append("")
    lines.append("所以我们的检测对象不是原水印图片，而是：")
    lines.append("")
    lines.append("```text")
    lines.append("可疑模型生成的新图片")
    lines.append("```")
    lines.append("")
    lines.append("## 3. radioactive 水印的核心不变量")
    lines.append("")
    lines.append("Stable Diffusion 的 VAE 会把图片编码成 latent：")
    lines.append("")
    lines.append("```text")
    lines.append("z = Enc(x),  z ∈ R^(4×64×64)")
    lines.append("D = 4×64×64 = 16384")
    lines.append("```")
    lines.append("")
    lines.append("我们选一个秘密方向 `v`，称为 carrier，然后希望训练后生成图片在这个方向上的投影均值偏高：")
    lines.append("")
    lines.append("```text")
    lines.append("score(x) = < Enc(x) - μ_clean, v >")
    lines.append("目标: E[score(x_gen_from_suspect)] > E[score(x_clean_model)]")
    lines.append("```")
    lines.append("")
    lines.append("这就是放射性不变量：模型用过水印数据后，它的生成分布会在秘密方向上偏移。")
    lines.append("")
    lines.append("## 4. 旧版本为什么图像质量坏？")
    lines.append("")
    lines.append("旧注入方式是：")
    lines.append("")
    lines.append("```text")
    lines.append("z_w = z + (β/sf) v")
    lines.append("x_w = Dec(z_w)")
    lines.append("```")
    lines.append("")
    lines.append("它的问题是：即使 β=0，也会得到 `Dec(Enc(x))`，这已经不是原图，而是 VAE 重建图。VAE 重建会造成皮肤发花、细节模糊、纹理破碎。")
    lines.append("")
    lines.append("把旧式子展开：")
    lines.append("")
    lines.append("```text")
    lines.append("x_w - x = Dec(z + δ) - x")
    lines.append("        = [Dec(z) - x] + [Dec(z + δ) - Dec(z)]")
    lines.append("```")
    lines.append("")
    lines.append("第一项 `[Dec(z)-x]` 是 VAE 重建误差，不是水印本身，却被旧方法带进了图片。")
    lines.append("")
    lines.append("## 5. residual-preserving 注入为什么正确？")
    lines.append("")
    lines.append("新方法只取水印造成的增量：")
    lines.append("")
    lines.append("```text")
    lines.append("x_rec   = Dec(z)")
    lines.append("x_rec_w = Dec(z + δ)")
    lines.append("residual = x_rec_w - x_rec")
    lines.append("x_w = x + residual")
    lines.append("```")
    lines.append("")
    lines.append("这样 VAE 重建误差被抵消，原图细节保留下来。数学上，旧方法包含 `VAE重建误差 + 水印扰动`，新方法只保留 `水印扰动`。")
    lines.append("")
    lines.append("## 6. 为什么还要选 carrier？")
    lines.append("")
    lines.append("carrier 不能随便选。理想方向应该满足：")
    lines.append("")
    lines.append("```text")
    lines.append("模型会学，但人眼不看见。")
    lines.append("```")
    lines.append("")
    lines.append("数学上是：")
    lines.append("")
    lines.append("```text")
    lines.append("max_v        R(v)")
    lines.append("subject to   Q(x, x_w) <= ε_q")
    lines.append("             S(x, x_w) >= 1 - ε_s")
    lines.append("             ||v|| = 1")
    lines.append("```")
    lines.append("")
    lines.append("更具体：")
    lines.append("")
    lines.append("```text")
    lines.append("max_v  v^T H_train v")
    lines.append("s.t.   v^T H_perceptual v <= τ")
    lines.append("       v^T H_semantic v <= η")
    lines.append("       ||v|| = 1")
    lines.append("```")
    lines.append("")
    lines.append("其中 `H_train` 表示 fine-tuning 梯度会放大的方向，`H_perceptual` 表示人眼会看见的方向，`H_semantic` 表示会改变语义的方向。")
    lines.append("")
    lines.append("## 7. 当前可运行近似")
    lines.append("")
    lines.append("我们已经实现了一个可运行的近似 Pareto 搜索：")
    lines.append("")
    lines.append("```text")
    lines.append("carrier ∈ {random, spectral, residual_spectral, residual_masked_spectral, residual_multi_masked_sum}")
    lines.append("β ∈ {0.5, 1, 2, 3, 5, 7, 10}")
    lines.append("```")
    lines.append("")
    lines.append("每个组合测：PSNR、LPIPS、direct latent AUC、TPR。")
    lines.append("")
    lines.append("## 8. 关键实验结果")
    lines.append("")
    lines.append("### CelebA-HQ")
    lines.append("")
    lines.append("```text")
    lines.append("residual_spectral β=3: PSNR=42.20, LPIPS=0.00149, Direct AUC=0.9997")
    lines.append("residual_spectral β=5: PSNR=38.40, LPIPS=0.00410, Direct AUC=1.0000")
    lines.append("```")
    lines.append("")
    lines.append("### WikiArt")
    lines.append("")
    lines.append("```text")
    lines.append("residual_multi_masked_sum β=3: PSNR=37.26, LPIPS=0.00391, Direct AUC=0.9998")
    lines.append("residual_spectral β=2: PSNR=40.18, LPIPS=0.00204, Direct AUC=0.9795")
    lines.append("```")
    lines.append("")
    lines.append("这些结果说明 residual 注入把图片质量拉回到可发表区间。")
    lines.append("")
    lines.append("## 9. 训练后是否还可检测？")
    lines.append("")
    lines.append("用 residual-preserving + β=3 重跑 DWBench audit：")
    lines.append("")
    for r in audit_rows:
        lines.append(f"- {r['dataset']}: AUC={r['auc']:.4f}, TPR@1%={r['tpr_at_1pct_fpr']:.2%}, TPR@5%={r['tpr_at_5pct_fpr']:.2%}, t={r['t_statistic']:.2f}")
    lines.append("")
    lines.append("与旧 β=10 相比，图像质量大幅提升，但 fine-tune 后检测强度下降。这是正常的 Pareto trade-off。")
    lines.append("")
    lines.append("## 10. 小样本、大样本、WR 的统一解释")
    lines.append("")
    lines.append("攻击者实际偷到的水印样本数满足：")
    lines.append("")
    lines.append("```text")
    lines.append("n_wm ~ Binomial(n_ft, WR)")
    lines.append("```")
    lines.append("")
    lines.append("检测信号近似随 `n_wm` 增大：")
    lines.append("")
    lines.append("```text")
    lines.append("signal ≈ C · n_wm · β · coupling")
    lines.append("t ≈ sqrt(n_query) · signal / σ")
    lines.append("```")
    lines.append("")
    lines.append("因此：小样本需要高 WR 或 targeted watermark；大样本可以低 WR；0.02% 只能在几万张级别盗用下讨论。")
    lines.append("")
    lines.append("## 11. 正式框架的当前版本")
    lines.append("")
    lines.append("最终应使用：")
    lines.append("")
    lines.append("```text")
    lines.append("residual-preserving injection")
    lines.append("+ spectral / perceptual-masked carrier")
    lines.append("+ β=3 默认，β=5 作为强信号备选")
    lines.append("+ DWBench / WAVES / FineTune-WBench 三协议评估")
    lines.append("```")
    lines.append("")
    lines.append("## 12. 现在还要补什么？")
    lines.append("")
    lines.append("1. 用 residual β=3/5 重跑更多关键实验。")
    lines.append("2. 把检测器从 mean 扩展到 top-k / mixture / multi-carrier。")
    lines.append("3. 对小样本使用 targeted high-WR 策略。")
    lines.append("4. 对大样本和 ultra-low WR 使用更大 n_query 和 cached-latent 仿真。")
    lines.append("")
    lines.append("## 13. 一句话总结")
    lines.append("")
    lines.append("旧方法强但会引入 VAE 重建伪影；新 residual-preserving 方法保留原图，只添加水印残差，从第一性原理上解决了不可感知性问题，同时保留了可检测的 radioactive 方向偏移。")
    (DOCS / "full_derivation_from_zero.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ensure_dirs()
    pareto_rows, pareto_paths = collect_pareto()
    audit_rows = collect_residual_audit()
    waves_rows = collect_residual_waves()
    quality_rows = collect_old_vs_residual_quality()

    save_table("residual_table_01_pareto_quality_signal", pareto_rows)
    save_table("residual_table_02_dwbench_audit", audit_rows)
    save_table("residual_table_03_waves_quick", waves_rows)
    save_table("residual_table_04_old_vs_residual_quality", quality_rows)

    plot_pareto(pareto_rows)
    plot_quality(quality_rows)
    plot_residual_audit(audit_rows)
    make_visuals()
    write_derivation_doc(pareto_rows, audit_rows, quality_rows, waves_rows)

    readme = [
        "# Residual Formal Snapshot",
        "",
        "This folder is separate from the previous `final_table_picture` snapshot.",
        "",
        "Main idea: residual-preserving radioactive watermarking.",
        "",
        "Important files:",
        "",
        "- `docs/full_derivation_from_zero.md`: beginner-friendly step-by-step derivation and design explanation.",
        "- `tables/residual_table_01_pareto_quality_signal.*`: quality vs direct signal Pareto table.",
        "- `tables/residual_table_02_dwbench_audit.*`: residual beta=3 DWBench audit results.",
        "- `tables/residual_table_03_waves_quick.*`: residual beta=3 WAVES quick stress results.",
        "- `tables/residual_table_04_old_vs_residual_quality.*`: old VAE-replacement vs residual-preserving PSNR.",
        "- `figures/fig_residual_pareto_*.png`: PSNR-AUC Pareto frontiers.",
        "- `figures/fig_quality_old_vs_residual_psnr.png`: quality improvement from residual preserving injection.",
        "- `figures/fig_residual_dwbench_audit_auc.png`: residual DWBench audit AUC.",
        "- `visualizations/source_clean_image.png`: original clean source image.",
        "- `visualizations/residual_watermarked_image.png`: residual watermarked source image.",
        "- `visualizations/viz_residual_clean_vs_watermarked.png`: side-by-side clean vs residual-watermarked image.",
        "- `visualizations/viz_residual_attack_examples.png`: attack visualization from the residual watermarked image.",
    ]
    (OUT / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")
    print(f"[DONE] residual formal snapshot -> {OUT}")


if __name__ == "__main__":
    main()
