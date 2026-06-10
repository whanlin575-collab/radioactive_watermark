#!/usr/bin/env python3
"""
Unified Experiment Runner
==========================

One script to select and run any combination of experiments.
Experiments with dependencies are automatically chained.

Usage:
  python run_all_experiments.py --list                     # show all experiments
  python run_all_experiments.py --run lsr                  # just LSR benchmark
  python run_all_experiments.py --run lsr ne4 adaptive     # multiple
  python run_all_experiments.py --run all                  # everything
  python run_all_experiments.py --run security             # adaptive + openworld
  python run_all_experiments.py --run comparison           # protocol suite
  python run_all_experiments.py --dry-run --run all        # show plan without executing
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence


PROJECT_ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable


@dataclass
class Experiment:
    key: str
    name: str
    description: str
    script: str
    args: List[str] = field(default_factory=list)
    cwd: Optional[str] = None
    env: Dict[str, str] = field(default_factory=dict)
    depends_on: List[str] = field(default_factory=list)
    group: str = "core"
    priority: int = 0  # lower = run first


def build_experiments(
    run_dir: str,
    model_id: str,
    caption_file: str,
    seed: int,
    mode: str,
    real_dir: Optional[str],
) -> Dict[str, Experiment]:
    common_env = {
        "ALIGN_CAPTION_FILE": caption_file,
        "ALIGN_SEED": str(seed),
        "ALIGN_KEY_SEED": str(seed),
        "PYTHONUNBUFFERED": "1",
    }
    bm_env = {**common_env, "BENCHMARK_MODE": mode}
    work_dir = Path(os.environ.get("RADIO_WORK_DIR", str(PROJECT_ROOT)))
    out_security = str(work_dir / "results" / "security")
    EXP_DIR = "experiments"

    exps: Dict[str, Experiment] = {}

    # ── GROUP: core (LSR main benchmark) ──
    exps["lsr"] = Experiment(
        key="lsr",
        name="LSR Benchmark (P1-P9R)",
        description="Core cross-operator radioactive watermark benchmark. "
                    "Includes carrier optimization, cross-operator detection, "
                    "FPR control, multi-user attribution, delta/beta ablations.",
        script=f"{EXP_DIR}/run_lsr_benchmark.py",
        args=["--resume-run", run_dir,
              "--caption-file", caption_file,
              "--seed", str(seed)],
        env=bm_env,
        group="core",
        priority=0,
    )

    # ── GROUP: theory (theory-driven) ──
    exps["theory_full"] = Experiment(
        key="theory_full",
        name="Theory Experiments (NE1-NE4)",
        description="Theory verification: MNT+WBI ablation (Thm 3), "
                    "multi-frequency decay (Thm 5), multi-bit encoding, "
                    "image-level attack robustness (JPEG/resize/noise).",
        script=f"{EXP_DIR}/run_theory_experiments.py",
        args=["--phase", "ne1", "ne2", "ne3", "ne4",
              "--caption-file", caption_file,
              "--seed", str(seed)],
        env=common_env,
        group="theory",
        priority=1,
    )

    exps["ne4"] = Experiment(
        key="ne4",
        name="NE4: Image Attack Robustness Only",
        description="JPEG/resize/noise robustness (HMark Tab.2 protocol).",
        script=f"{EXP_DIR}/run_theory_experiments.py",
        args=["--phase", "ne4",
              "--caption-file", caption_file,
              "--seed", str(seed)],
        env=common_env,
        group="theory",
        priority=1,
    )

    # ── GROUP: full (theoretical + empirical) ──
    exps["full"] = Experiment(
        key="full",
        name="Full Experiments (E1-E5)",
        description="Impossibility, quality, decay/coupling, diagnosis, lineage.",
        script=f"{EXP_DIR}/run_full_experiments.py",
        args=["--phase", "e1", "e4", "e2", "e5", "e3",
              "--caption-file", caption_file,
              "--seed", str(seed)],
        env=common_env,
        group="theory",
        priority=2,
    )

    # ── GROUP: advanced ──
    exps["advanced"] = Experiment(
        key="advanced",
        name="Advanced Experiments (E1-E3)",
        description="Impossibility theorem, coupling, lineage tracking.",
        script=f"{EXP_DIR}/run_advanced_experiments.py",
        args=["--phase", "e1", "e2", "e3"],
        env=common_env,
        group="theory",
        priority=3,
    )

    # ── GROUP: security ──
    exps["adaptive"] = Experiment(
        key="adaptive",
        name="Adaptive White-Box Attack",
        description="White-box score-aware pixel removal attack. "
                    "Attacker knows carrier, mu, VAE. "
                    "Tests if watermark survives strongest pixel-domain attacker.",
        script=f"{EXP_DIR}/run_adaptive_whitebox_attack.py",
        args=["--run-dir", run_dir,
              "--output-dir", f"{out_security}/adaptive_whitebox_seed{seed}",
              "--seed", str(seed),
              "--n-eval", "100", "--n-clean", "100",
              "--attack-steps", "200", "--attack-lr", "0.005"],
        depends_on=["lsr"],
        group="security",
        priority=10,
    )

    openworld_args = [
        "--run-dir", run_dir,
        "--output-dir", f"{out_security}/openworld_fpr_seed{seed}",
        "--model-id", model_id,
        "--caption-file", caption_file,
        "--seed", str(seed),
        "--n-pos", "100", "--n-calibration", "100", "--n-neg", "100",
    ]
    if real_dir:
        openworld_args.extend(["--real-dir", real_dir])

    exps["openworld"] = Experiment(
        key="openworld",
        name="Open-World FPR Evaluation",
        description="Fixed-threshold FPR across vanilla SD, clean base, "
                    "real photos (optional), Tree-Ring (optional), ROBIN (optional).",
        script=f"{EXP_DIR}/run_openworld_fpr.py",
        args=openworld_args,
        depends_on=["lsr"],
        group="security",
        priority=11,
    )

    # ── GROUP: comparison (protocol-aligned baselines) ──
    suite_args = [
        "--mode", mode,
        "--caption-file", caption_file,
        "--seed", str(seed),
        "--lsr-resume-run", run_dir,
        "--skip-zodiac",
    ]
    robin_ckpts = PROJECT_ROOT / "baselines" / "ROBIN-main" / "ckpts"
    if not robin_ckpts.is_dir() or not list(robin_ckpts.glob("optimized_wm*.pt")):
        suite_args.append("--skip-robin")

    exps["comparison"] = Experiment(
        key="comparison",
        name="Protocol-Aligned Comparison Suite",
        description="LSR + NE4 + Tree-Ring + ROBIN under unified protocol.",
        script=f"{EXP_DIR}/run_protocol_aligned_suite.py",
        args=suite_args,
        env=common_env,
        depends_on=["lsr"],
        group="comparison",
        priority=20,
    )

    exps["multibit_sota"] = Experiment(
        key="multibit_sota",
        name="Multibit SOTA Suite",
        description="Unified multibit payload, owner attribution, and table-ready SOTA reporting.",
        script=f"{EXP_DIR}/run_multibit_sota_suite.py",
        args=[
            "--phase", "payload", "attribution", "security", "report",
            "--caption-file", caption_file,
            "--seed", str(seed),
        ],
        env=common_env,
        group="comparison",
        priority=21,
    )

    # ── GROUP: draw (optional) ──
    exps["draw"] = Experiment(
        key="draw",
        name="DRAW Benchmark (P0-P11)",
        description="Distribution-entangled watermark: shaping, detection, "
                    "cross-operator, FPR, multi-user, ablation, game theory, ZKP.",
        script=f"{EXP_DIR}/run_draw_benchmark.py",
        args=["--mode", mode],
        env=common_env,
        group="optional",
        priority=30,
    )

    return exps


GROUPS = {
    "all": "Run everything",
    "security": "adaptive + openworld (security-critical)",
    "comparison": "Protocol-aligned baseline comparison",
    "multibit_sota": "Unified multibit payload + attribution + reporting suite",
    "core": "LSR main benchmark only",
    "theory": "Theory-driven experiments (NE1-NE4 + full + advanced)",
    "paper_ready": "lsr + theory_full + adaptive + openworld + comparison + multibit_sota",
}

GROUP_KEYS = {
    "security": ["adaptive", "openworld"],
    "comparison": ["comparison"],
    "multibit_sota": ["multibit_sota"],
    "core": ["lsr"],
    "theory": ["theory_full", "full", "advanced"],
    "paper_ready": ["lsr", "theory_full", "adaptive", "openworld", "comparison", "multibit_sota"],
}


def resolve_keys(
    requested: Sequence[str], experiments: Dict[str, Experiment]
) -> List[str]:
    keys: List[str] = []
    for r in requested:
        r_lower = r.lower()
        if r_lower == "all":
            keys.extend(experiments.keys())
        elif r_lower in GROUP_KEYS:
            keys.extend(GROUP_KEYS[r_lower])
        elif r_lower in experiments:
            keys.append(r_lower)
        else:
            print(f"[WARN] Unknown experiment key: {r}", flush=True)

    seen = set()
    unique: List[str] = []
    for k in keys:
        if k not in seen:
            seen.add(k)
            unique.append(k)
    return unique


def topo_sort(
    keys: List[str], experiments: Dict[str, Experiment]
) -> List[str]:
    visited = set()
    order: List[str] = []

    def visit(k: str) -> None:
        if k in visited:
            return
        visited.add(k)
        exp = experiments.get(k)
        if exp:
            for dep in exp.depends_on:
                if dep in experiments and dep not in keys:
                    keys.append(dep)
                visit(dep)
        order.append(k)

    for k in keys:
        visit(k)

    return sorted(order, key=lambda k: experiments[k].priority if k in experiments else 999)


def run_experiment(exp: Experiment) -> int:
    cmd = [PYTHON, "-u", exp.script] + exp.args
    cwd = exp.cwd or str(PROJECT_ROOT)
    env = os.environ.copy()
    env.update(exp.env)

    print(f"\n{'='*70}", flush=True)
    print(f"  [{exp.key}] {exp.name}", flush=True)
    print(f"  cwd: {cwd}", flush=True)
    print(f"  cmd: {' '.join(cmd[:6])}...", flush=True)
    print(f"{'='*70}\n", flush=True)

    t0 = time.time()
    result = subprocess.run(cmd, cwd=cwd, env=env)
    elapsed = time.time() - t0

    status = "OK" if result.returncode == 0 else f"FAIL (exit={result.returncode})"
    print(f"\n  [{exp.key}] {status} in {elapsed:.1f}s ({elapsed/60:.1f}min)\n", flush=True)
    return result.returncode


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unified Experiment Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Groups:\n"
            + "\n".join(f"  {k:<14} {v}" for k, v in GROUPS.items())
            + "\n\nExamples:\n"
            "  python run_all_experiments.py --list\n"
            "  python run_all_experiments.py --run lsr\n"
            "  python run_all_experiments.py --run security\n"
            "  python run_all_experiments.py --run paper_ready\n"
            "  python run_all_experiments.py --run adaptive openworld --dry-run\n"
        ),
    )
    parser.add_argument("--run", nargs="+", default=[], help="Experiment keys or group names to run")
    parser.add_argument("--list", action="store_true", help="List all experiments and exit")
    parser.add_argument("--dry-run", action="store_true", help="Show execution plan without running")
    work_dir_default = Path(os.environ.get("RADIO_WORK_DIR", str(PROJECT_ROOT)))
    parser.add_argument(
        "--run-dir",
        default=str(work_dir_default / "results" / "lsr" / "2026-03-24_00-35-17"),
    )
    parser.add_argument("--model-id", default=None)
    parser.add_argument(
        "--caption-file", default=str(PROJECT_ROOT / "annotations" / "captions_train2017.json")
    )
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--mode", choices=["quick", "full"], default="full")
    parser.add_argument("--real-dir", default=None, help="Directory of real photos for open-world FPR")
    args = parser.parse_args()

    if args.model_id is None:
        env_val = os.environ.get("RADIO_MODEL_DIR")
        if env_val and Path(env_val).is_dir() and (Path(env_val) / "vae").is_dir():
            args.model_id = str(Path(env_val).resolve())
        else:
            for name in ["stable-diffusion-v1-4", "stable-diffusion-v1-5-main",
                         "stable-diffusion-2-1-base"]:
                candidate = PROJECT_ROOT / "model" / name
                if (candidate / "vae").is_dir():
                    args.model_id = str(candidate)
                    break
            if args.model_id is None:
                args.model_id = "runwayml/stable-diffusion-v1-5"

    experiments = build_experiments(
        args.run_dir, args.model_id, args.caption_file, args.seed, args.mode, args.real_dir
    )

    if args.list or not args.run:
        print("\n  Available Experiments\n")
        print(f"  {'Key':<16} {'Group':<12} {'Name'}")
        print(f"  {'-'*16} {'-'*12} {'-'*40}")
        for exp in sorted(experiments.values(), key=lambda e: e.priority):
            deps = f" [needs: {','.join(exp.depends_on)}]" if exp.depends_on else ""
            print(f"  {exp.key:<16} {exp.group:<12} {exp.name}{deps}")
        print()
        print("  Groups: " + ", ".join(GROUPS.keys()))
        print()
        return

    selected = resolve_keys(args.run, experiments)
    ordered = topo_sort(selected, experiments)

    print(f"\n  Execution Plan (seed={args.seed}, mode={args.mode})\n")
    for i, key in enumerate(ordered, 1):
        exp = experiments[key]
        print(f"  {i}. [{exp.key}] {exp.name}")
    print()

    if args.dry_run:
        print("  (dry-run, not executing)\n")
        return

    results: Dict[str, str] = {}
    t_total = time.time()

    for key in ordered:
        exp = experiments[key]
        unmet = [d for d in exp.depends_on if results.get(d) == "FAIL"]
        if unmet:
            print(f"  [{key}] SKIPPED (dependency failed: {','.join(unmet)})", flush=True)
            results[key] = "SKIPPED"
            continue

        rc = run_experiment(exp)
        results[key] = "OK" if rc == 0 else "FAIL"

    total_elapsed = time.time() - t_total
    print(f"\n{'='*70}")
    print(f"  All experiments complete — {total_elapsed:.1f}s ({total_elapsed/3600:.1f}h)")
    print(f"{'='*70}")
    for key, status in results.items():
        print(f"  {key:<20} {status}")
    print()


if __name__ == "__main__":
    main()
