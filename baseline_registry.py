from __future__ import annotations

from pathlib import Path
from typing import Any, Dict


def build_baseline_registry(project_root: str | Path) -> Dict[str, Any]:
    root = Path(project_root).resolve()
    baselines_root = root / "baselines"
    robin_root = baselines_root / "ROBIN-main"
    treering_root = baselines_root / "tree-ring-watermark-main"
    serum_root = baselines_root / "SERUM"
    zodiac_root = baselines_root / "ZoDiac-master"

    robin_ckpts = robin_root / "ckpts"
    robin_has_ckpt = robin_ckpts.is_dir() and any(robin_ckpts.glob("optimized_wm*.pt"))

    return {
        "claim_policy": {
            "fully_reproduced": (
                "Hard beats claims are allowed when protocol, backbone, prompt split, "
                "query budget, and quality reporting are matched in this repository."
            ),
            "repo_present_partial": (
                "Report as prepared or partially reproduced. Do not make unqualified "
                "beats claims without a stable automated run path."
            ),
            "literature_aligned": (
                "Use weaker wording such as stronger task setting, higher capacity, "
                "or outperforms reported numbers under a different but aligned setup."
            ),
        },
        "tiers": {
            "fully_reproduced": {
                "Tree-Ring": {
                    "status": "available" if treering_root.is_dir() else "missing",
                    "repo_path": str(treering_root),
                    "task_scope": "image-level watermark detection and robustness",
                    "notes": "Auto-runnable through protocol and robustness suites.",
                },
                "ROBIN": {
                    "status": "available" if robin_has_ckpt else "partial",
                    "repo_path": str(robin_root),
                    "task_scope": "image-level watermark generation and comparison",
                    "notes": (
                        "Repository is present, but automated execution depends on "
                        "optimized_wm checkpoints under ROBIN-main/ckpts."
                    ),
                },
            },
            "repo_present_partial": {
                "SERUM": {
                    "status": "repo_present" if serum_root.is_dir() else "missing",
                    "repo_path": str(serum_root),
                    "task_scope": "image-level detector-based watermarking and reported radioactivity",
                    "notes": (
                        "Repository exists locally but is not yet wired into a stable top-level "
                        "comparison CLI in this repo."
                    ),
                },
                "ZoDiac": {
                    "status": "repo_present" if zodiac_root.is_dir() else "missing",
                    "repo_path": str(zodiac_root),
                    "task_scope": "image-level watermarking with notebook-driven workflow",
                    "notes": (
                        "Repository exists locally, but checked-in workflow is notebook/config based "
                        "and is prepared rather than auto-executed."
                    ),
                },
            },
            "literature_aligned": {
                "BitMark": {
                    "status": "literature_aligned",
                    "task_scope": "bit-level recovery and model watermark protocol",
                    "notes": "Used as a metric and reporting alignment target.",
                },
                "HMark": {
                    "status": "literature_aligned",
                    "task_scope": "bit recovery and robustness reporting",
                    "notes": "Used as a protocol alignment target for capacity and attack reporting.",
                },
                "MFL-Owner": {
                    "status": "literature_aligned",
                    "task_scope": "ownership protection and orthogonal transform attribution",
                    "notes": (
                        "Threat model differs from diffusion model-level radioactive tracing; "
                        "comparison should emphasize task strengthening rather than direct beats."
                    ),
                },
            },
        },
    }
