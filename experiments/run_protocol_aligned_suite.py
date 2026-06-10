#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from protocol_alignment import (
    default_caption_file,
    sample_prompt_splits,
    write_coco_metadata_json,
)
from baseline_registry import build_baseline_registry


def find_model(project_root: Path) -> str:
    env_val = os.environ.get("RADIO_MODEL_DIR")
    if env_val:
        ep = Path(env_val).expanduser()
        if ep.is_dir() and (ep / "vae").is_dir():
            return str(ep.resolve())
    candidates = [
        project_root / "model" / "stable-diffusion-v1-4",
        project_root / "model" / "stable-diffusion-v1-5-main",
        project_root / "model" / "stable-diffusion-2-1-base",
    ]
    for candidate in candidates:
        if (candidate / "vae").is_dir():
            return str(candidate)
    return "runwayml/stable-diffusion-v1-5"


def run_command(command: list[str], cwd: Path, env: dict[str, str] | None = None) -> None:
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    print(f"\n[RUN] cwd={cwd}")
    print(" ".join(command), flush=True)
    subprocess.run(command, cwd=str(cwd), env=merged_env, check=True)


def extend_cli(command: list[str], flag: str, values: list[str] | None) -> list[str]:
    if values:
        command.extend([flag, *values])
    return command


def write_manifest(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def latest_robin_checkpoint(robin_root: Path) -> Path:
    ckpt_dir = robin_root / "ckpts"
    candidates = sorted(ckpt_dir.glob("optimized_wm*.pt"))
    if not candidates:
        raise FileNotFoundError(f"No ROBIN checkpoint found under {ckpt_dir}")
    return candidates[-1]


def prepare_external_metadata(
    project_root: Path,
    prompts: list[str],
) -> dict[str, str]:
    paths = {}
    tree_meta = project_root / "baselines" / "tree-ring-watermark-main" / "fid_outputs" / "coco" / "meta_data.json"
    robin_meta = project_root / "baselines" / "ROBIN-main" / "fid_outputs" / "coco" / "meta_data.json"
    write_coco_metadata_json(tree_meta, prompts)
    write_coco_metadata_json(robin_meta, prompts)
    paths["tree_ring"] = str(tree_meta)
    paths["robin"] = str(robin_meta)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Run protocol-aligned watermark suite")
    project_root = Path(__file__).resolve().parent.parent
    parser.add_argument(
        "--caption-file",
        default=str(default_caption_file(project_root)),
        help="COCO captions JSON used for all prompt splits",
    )
    parser.add_argument("--seed", type=int, default=2025, help="Prompt split seed")
    parser.add_argument("--key-seed", type=int, default=2025, help="Carrier key seed")
    parser.add_argument("--mode", choices=["quick", "full"], default="full")
    parser.add_argument("--model-id", default=find_model(project_root))
    parser.add_argument("--train-count", type=int, default=200)
    parser.add_argument("--eval-count", type=int, default=100)
    parser.add_argument("--clean-count", type=int, default=100)
    parser.add_argument("--tree-ring-count", type=int, default=100)
    parser.add_argument("--robin-clean-count", type=int, default=200)
    parser.add_argument("--robin-eval-count", type=int, default=100)
    parser.add_argument("--skip-lsr", action="store_true")
    parser.add_argument("--skip-ne4", action="store_true")
    parser.add_argument("--skip-full", action="store_true")
    parser.add_argument("--skip-tree-ring", action="store_true")
    parser.add_argument("--skip-robin", action="store_true")
    parser.add_argument("--skip-zodiac", action="store_true")
    parser.add_argument("--lsr-resume-run", help="Resume an existing results/lsr run directory")
    parser.add_argument("--lsr-only-phases", nargs="*", default=None, help="Pass through to run_lsr_benchmark.py")
    parser.add_argument("--lsr-skip-phases", nargs="*", default=None, help="Pass through to run_lsr_benchmark.py")
    parser.add_argument("--lsr-force-rerun-phases", nargs="*", default=None, help="Pass through to run_lsr_benchmark.py")
    parser.add_argument("--print-plan", action="store_true", help="Print downstream plans before executing")
    parser.add_argument("--dry-run", action="store_true", help="Print downstream plans and exit")
    parser.add_argument("--fast-train", action="store_true", help="Enable protocol-preserving training speedups")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    work_root_env = os.environ.get("RADIO_WORK_DIR")
    work_root = Path(work_root_env) if work_root_env else project_root
    out_root = work_root / "results" / "protocol_aligned"
    out_root.mkdir(parents=True, exist_ok=True)

    prompt_splits = sample_prompt_splits(
        args.caption_file,
        seed=args.seed,
        train_count=args.train_count,
        eval_count=args.eval_count,
        clean_count=args.clean_count,
        carrier_count=max(args.train_count, 128),
    )
    metadata_paths = prepare_external_metadata(project_root, prompt_splits.eval[: args.tree_ring_count])

    manifest = {
        "caption_file": str(Path(args.caption_file).resolve()),
        "seed": args.seed,
        "key_seed": args.key_seed,
        "mode": args.mode,
        "model_id": args.model_id,
        "counts": {
            "train": args.train_count,
            "eval": args.eval_count,
            "clean": args.clean_count,
            "tree_ring": args.tree_ring_count,
            "robin_clean": args.robin_clean_count,
            "robin_eval": args.robin_eval_count,
        },
        "metrics": {
            "radioactivity_primary": "TPR@FPR=1%",
            "radioactivity_secondary": ["AUC", "p-value", "t-statistic", "TPR@FPR=5%", "TPR@FPR=10%"],
            "quality": ["PSNR", "SSIM", "MS-SSIM", "FID", "CLIP score"],
        },
        "external_metadata": metadata_paths,
        "zodiac_status": "repository is notebook-driven; this runner prepares aligned prompts but does not auto-execute the notebook",
        "baseline_registry": build_baseline_registry(project_root),
        "runtime": {
            "fast_train": args.fast_train,
        },
        "lsr_filters": {
            "resume_run": args.lsr_resume_run,
            "only_phases": args.lsr_only_phases or [],
            "skip_phases": args.lsr_skip_phases or [],
            "force_rerun_phases": args.lsr_force_rerun_phases or [],
        },
    }
    write_manifest(out_root / "protocol_manifest.json", manifest)
    write_manifest(
        out_root / "prompt_splits.json",
        {
            "train": prompt_splits.train,
            "eval": prompt_splits.eval,
            "clean": prompt_splits.clean,
            "carrier": prompt_splits.carrier,
        },
    )

    common_env = {
        "ALIGN_CAPTION_FILE": str(Path(args.caption_file).resolve()),
        "ALIGN_SEED": str(args.seed),
        "ALIGN_KEY_SEED": str(args.key_seed),
    }
    if args.fast_train:
        common_env.update({
            "RADIO_FAST_TRAIN": "1",
            "RADIO_CACHE_TRAIN_FEATURES": "1",
            "RADIO_ALLOW_NONDETERMINISTIC": "1",
            "RADIO_ALLOW_TF32": "1",
        })

    if not args.skip_lsr:
        lsr_cmd = [
            sys.executable,
            "experiments/run_lsr_benchmark.py",
            "--caption-file",
            str(Path(args.caption_file).resolve()),
            "--seed",
            str(args.seed),
            "--key-seed",
            str(args.key_seed),
        ]
        if args.lsr_resume_run:
            lsr_cmd.extend(["--resume-run", args.lsr_resume_run])
        extend_cli(lsr_cmd, "--only-phases", args.lsr_only_phases)
        extend_cli(lsr_cmd, "--skip-phases", args.lsr_skip_phases)
        extend_cli(lsr_cmd, "--force-rerun-phases", args.lsr_force_rerun_phases)
        if args.print_plan or args.dry_run:
            lsr_cmd.append("--print-plan")
        if args.dry_run:
            lsr_cmd.append("--dry-run")
        run_command(
            lsr_cmd,
            cwd=project_root,
            env={**common_env, "BENCHMARK_MODE": args.mode},
        )

    if not args.skip_ne4:
        run_command(
            [
                sys.executable,
                "experiments/run_theory_experiments.py",
                "--phase",
                "ne4",
                "--caption-file",
                str(Path(args.caption_file).resolve()),
                "--seed",
                str(args.seed),
                "--key-seed",
                str(args.key_seed),
            ],
            cwd=project_root,
            env=common_env,
        )

    if not args.skip_full:
        run_command(
            [
                sys.executable,
                "experiments/run_full_experiments.py",
                "--phase",
                "e1",
                "e4",
                "e2",
                "e5",
                "e3",
                "--caption-file",
                str(Path(args.caption_file).resolve()),
                "--seed",
                str(args.seed),
                "--key-seed",
                str(args.key_seed),
            ],
            cwd=project_root,
            env=common_env,
        )

    run_command(
        [
            sys.executable,
            "experiments/run_multibit_sota_suite.py",
            "--phase",
            "payload",
            "attribution",
            "security",
            "report",
            "--caption-file",
            str(Path(args.caption_file).resolve()),
            "--seed",
            str(args.seed),
            "--key-seed",
            str(args.key_seed),
            "--include-semantic-payloads",
        ],
        cwd=project_root,
        env=common_env,
    )

    if not args.skip_tree_ring:
        run_command(
            [
                sys.executable,
                "run_tree_ring_watermark.py",
                "--run_name",
                f"aligned_tree_ring_seed{args.seed}",
                "--dataset",
                "coco",
                "--model_id",
                args.model_id,
                "--image_length",
                "512",
                "--guidance_scale",
                "7.5",
                "--num_inference_steps",
                "50",
                "--test_num_inference_steps",
                "50",
                "--start",
                "0",
                "--end",
                str(args.tree_ring_count),
                "--w_channel",
                "3",
                "--w_pattern",
                "ring",
            ],
            cwd=project_root / "baselines" / "tree-ring-watermark-main",
        )

    if not args.skip_robin:
        robin_root = project_root / "baselines" / "ROBIN-main"
        robin_clean_dir = out_root / f"robin_clean_seed{args.seed}"
        run_command(
            [
                sys.executable,
                "gen_clean_image.py",
                "--dataset",
                "coco",
                "--model_id",
                args.model_id,
                "--image_length",
                "512",
                "--guidance_scale",
                "7.5",
                "--num_inference_steps",
                "50",
                "--test_num_inference_steps",
                "50",
                "--start",
                "0",
                "--end",
                str(args.robin_clean_count),
                "--save_path",
                str(robin_clean_dir),
            ],
            cwd=robin_root,
        )
        run_command(
            [
                sys.executable,
                "gen_watermark.py",
                "--dataset",
                "coco",
                "--model_id",
                args.model_id,
                "--image_length",
                "512",
                "--guidance_scale",
                "7.5",
                "--num_inference_steps",
                "50",
                "--test_num_inference_steps",
                "50",
                "--data_root",
                str(robin_clean_dir),
            ],
            cwd=robin_root,
        )
        robin_ckpt = latest_robin_checkpoint(robin_root)
        run_command(
            [
                sys.executable,
                "inject_wm_inner_latent_robin.py",
                "--run_name",
                f"aligned_robin_seed{args.seed}",
                "--dataset",
                "coco",
                "--model_id",
                args.model_id,
                "--image_length",
                "512",
                "--guidance_scale",
                "7.5",
                "--num_inference_steps",
                "50",
                "--test_num_inference_steps",
                "50",
                "--start",
                "0",
                "--end",
                str(args.robin_eval_count),
                "--wm_path",
                str(robin_ckpt),
                "--w_channel",
                "0",
                "--w_pattern",
                "rand",
            ],
            cwd=robin_root,
        )

    if not args.skip_zodiac:
        zodiac_manifest = {
            "status": "prepared only",
            "reason": "ZoDiac is notebook-driven in the checked-in repository and has no stable top-level CLI",
            "prepared_prompts": str((out_root / "prompt_splits.json").resolve()),
            "config_template": str((project_root / "baselines" / "ZoDiac-master" / "example" / "config" / "config.yaml").resolve()),
        }
        write_manifest(out_root / "zodiac_prepared.json", zodiac_manifest)
        print(
            "\n[WARN] ZoDiac was prepared but not auto-executed because the repository exposes a notebook workflow only.",
            flush=True,
        )

    print(f"\n[DONE] protocol manifest: {out_root / 'protocol_manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
