"""Runtime path overrides for parallel multi-base runs.

Honors two env vars:
  - RADIO_MODEL_DIR     : absolute / relative path to a Stable Diffusion model dir
                          (must contain a `vae` subdir). If set, takes precedence
                          over default `_find_model` heuristics.
  - RADIO_RESULTS_ROOT  : absolute / relative root for `results/`. Defaults to
                          `<project_root>/results` (or `<cwd>/results`).

This module is intentionally dependency-free so it can be imported very early.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Optional


def _validate_model_dir(p: str) -> Optional[str]:
    if not p:
        return None
    pp = Path(p).expanduser()
    if pp.is_dir() and (pp / "vae").is_dir():
        return str(pp.resolve())
    return None


def resolve_model_dir(default_search_bases: Iterable[str] = ()) -> str:
    """Return a usable Stable Diffusion model dir.

    Priority:
      1. $RADIO_MODEL_DIR (if it points to a valid dir with vae/)
      2. First match in default_search_bases for v1-4 / v1-5-main
      3. Fallback HF id "runwayml/stable-diffusion-v1-5"
    """
    env_val = os.environ.get("RADIO_MODEL_DIR")
    resolved = _validate_model_dir(env_val) if env_val else None
    if resolved:
        return resolved

    candidates = list(default_search_bases) or [
        os.path.join(os.getcwd(), "model"),
        os.path.join(os.path.dirname(os.getcwd()), "watermark", "model"),
    ]
    for base in candidates:
        for name in ["stable-diffusion-v1-4", "stable-diffusion-v1-5-main",
                     "stable-diffusion-2-1-base"]:
            p = os.path.join(base, name)
            if os.path.isdir(p) and os.path.isdir(os.path.join(p, "vae")):
                return p
    return "runwayml/stable-diffusion-v1-5"


def resolve_results_root(project_root: Optional[str] = None) -> str:
    env_val = os.environ.get("RADIO_RESULTS_ROOT")
    if env_val:
        root = Path(env_val).expanduser()
    else:
        base = project_root or os.getcwd()
        root = Path(base) / "results"
    root.mkdir(parents=True, exist_ok=True)
    return str(root.resolve())
