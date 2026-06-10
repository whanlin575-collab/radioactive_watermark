#!/usr/bin/env python3
"""
Launcher: run experiments on a chosen base SD model
====================================================

The project's `_find_model()` (replicated across experiment scripts) only
looks for `model/stable-diffusion-v1-4` or `model/stable-diffusion-v1-5-main`.
This launcher lets you run the same experiments on v1-4 / v1-5 / v2-1-base
WITHOUT modifying those scripts.

Strategy: temporarily rename / symlink directories under `model/` so the
auto-detector picks the desired base, then restore everything on exit.

Usage:
  # Run LSR benchmark on v1-4 (default behaviour)
  python run_with_base_model.py --base v1-4 --run lsr

  # Run on v1-5
  python run_with_base_model.py --base v1-5 --run lsr

  # Run on Stable Diffusion 2-1-base (512x512)
  python run_with_base_model.py --base v2-1-base --run lsr

  # Forward any extra args to run_all_experiments.py
  python run_with_base_model.py --base v1-5 --run paper_ready --seed 2025 --mode quick

Output is automatically routed to a per-base subdirectory under results/,
e.g. `results/lsr/<v1-5__timestamp>/`, so runs on different base models
do NOT overwrite each other.
"""
from __future__ import annotations

import argparse
import atexit
import os
import shutil
import signal
import subprocess
import sys
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_ROOT = PROJECT_ROOT / "model"

REAL_DIRS = {
    "v1-4":      MODEL_ROOT / "stable-diffusion-v1-4",
    "v1-5":      MODEL_ROOT / "stable-diffusion-v1-5-main",
    "v2-1-base": MODEL_ROOT / "stable-diffusion-2-1-base",
}

PRIMARY_SLOT = MODEL_ROOT / "stable-diffusion-v1-4"
SECONDARY_SLOT = MODEL_ROOT / "stable-diffusion-v1-5-main"

DISABLED_PRIMARY = MODEL_ROOT / "_runtime_disabled_stable-diffusion-v1-4"
DISABLED_SECONDARY = MODEL_ROOT / "_runtime_disabled_stable-diffusion-v1-5-main"


def _validate(base: str) -> None:
    target = REAL_DIRS[base]
    if not target.is_dir():
        sys.exit(f"[ERROR] {target} does not exist. Download it first.")
    if not (target / "vae").is_dir():
        sys.exit(f"[ERROR] {target}/vae missing — incomplete download.")


def _restore() -> None:
    """Restore directory layout to canonical state. Idempotent."""
    if PRIMARY_SLOT.is_symlink():
        PRIMARY_SLOT.unlink()
    if SECONDARY_SLOT.is_symlink():
        SECONDARY_SLOT.unlink()
    if DISABLED_PRIMARY.is_dir() and not PRIMARY_SLOT.exists():
        os.rename(DISABLED_PRIMARY, PRIMARY_SLOT)
    if DISABLED_SECONDARY.is_dir() and not SECONDARY_SLOT.exists():
        os.rename(DISABLED_SECONDARY, SECONDARY_SLOT)


@contextmanager
def active_base(base: str):
    """Set up directory layout so `_find_model()` picks the requested base."""
    _validate(base)
    _restore()

    if base == "v1-4":
        pass
    elif base == "v1-5":
        # Move v1-4 aside; detector then falls through to v1-5-main.
        if PRIMARY_SLOT.is_dir() and not PRIMARY_SLOT.is_symlink():
            os.rename(PRIMARY_SLOT, DISABLED_PRIMARY)
    elif base == "v2-1-base":
        # Move both v1.x aside, then symlink v2-1-base to the primary slot.
        if PRIMARY_SLOT.is_dir() and not PRIMARY_SLOT.is_symlink():
            os.rename(PRIMARY_SLOT, DISABLED_PRIMARY)
        if SECONDARY_SLOT.is_dir() and not SECONDARY_SLOT.is_symlink():
            os.rename(SECONDARY_SLOT, DISABLED_SECONDARY)
        os.symlink(REAL_DIRS["v2-1-base"].name, PRIMARY_SLOT)
    else:
        raise ValueError(base)

    atexit.register(_restore)
    for sig in (signal.SIGINT, signal.SIGTERM):
        prev = signal.getsignal(sig)
        def _handler(signum, frame, _prev=prev):
            _restore()
            if callable(_prev):
                _prev(signum, frame)
            else:
                sys.exit(128 + signum)
        signal.signal(sig, _handler)

    try:
        yield
    finally:
        _restore()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run watermark2 experiments on a specific SD base model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--base", choices=list(REAL_DIRS.keys()), required=True,
                        help="Which base model to run on")
    parser.add_argument("--print-active", action="store_true",
                        help="Just print which model would be active and exit")
    args, forward = parser.parse_known_args()

    with active_base(args.base):
        active = sorted(p.name for p in MODEL_ROOT.iterdir()
                        if p.is_dir() or p.is_symlink())
        print(f"[BASE] active = {args.base}")
        print(f"[BASE] model/ contents = {active}")
        if args.print_active:
            from radioactive.config import RadioactiveConfig
            sys.path.insert(0, str(PROJECT_ROOT))
            cfg = RadioactiveConfig()
            print(f"[BASE] _find_model() => {cfg.model_id}")
            return

        env = os.environ.copy()
        env["RADIO_ACTIVE_BASE"] = args.base
        cmd = [sys.executable, "-u", str(PROJECT_ROOT / "run_all_experiments.py"), *forward]
        print(f"[RUN] {' '.join(cmd)}", flush=True)
        rc = subprocess.run(cmd, env=env, cwd=str(PROJECT_ROOT)).returncode
        sys.exit(rc)


if __name__ == "__main__":
    main()
