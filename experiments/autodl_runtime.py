"""Runtime guards for AutoDL experiments.

This module keeps heavyweight caches and experiment output on the data disk.
Import it at the start of long-running scripts or call ``configure_runtime`` in
launchers before loading HuggingFace / Torch modules.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict


WORKSPACE = Path(os.environ.get("RADIO_WORKSPACE", "/root/autodl-tmp"))
CACHE_ROOT = Path(os.environ.get("RADIO_CACHE_ROOT", str(WORKSPACE / ".cache")))


def configure_runtime(work_dir: str | None = None) -> Dict[str, str]:
    """Set cache/work env vars to data-disk paths and create the directories."""
    work = Path(work_dir or os.environ.get("RADIO_WORK_DIR", str(WORKSPACE / "runs" / "sota_final_v1-5")))
    cache = CACHE_ROOT
    env = {
        "RADIO_WORK_DIR": str(work),
        "HF_HOME": str(cache / "huggingface"),
        "HF_HUB_CACHE": str(cache / "huggingface" / "hub"),
        "TRANSFORMERS_CACHE": str(cache / "huggingface" / "transformers"),
        "DIFFUSERS_CACHE": str(cache / "huggingface" / "diffusers"),
        "TORCH_HOME": str(cache / "torch"),
        "XDG_CACHE_HOME": str(cache / "xdg"),
        "TMPDIR": str(WORKSPACE / "tmp"),
        "WANDB_DISABLED": "true",
        "TRANSFORMERS_VERBOSITY": "error",
        "PYTHONUNBUFFERED": "1",
    }
    for key, value in env.items():
        os.environ.setdefault(key, value)
    for path in [
        work,
        Path(os.environ["HF_HOME"]),
        Path(os.environ["HF_HUB_CACHE"]),
        Path(os.environ["TRANSFORMERS_CACHE"]),
        Path(os.environ["DIFFUSERS_CACHE"]),
        Path(os.environ["TORCH_HOME"]),
        Path(os.environ["XDG_CACHE_HOME"]),
        Path(os.environ["TMPDIR"]),
        WORKSPACE / "logs" / "sota_final",
    ]:
        path.mkdir(parents=True, exist_ok=True)
    return {key: os.environ[key] for key in env}


if __name__ == "__main__":
    for key, value in configure_runtime().items():
        print(f"export {key}={value!r}")
