from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence


@dataclass(frozen=True)
class PromptSplits:
    train: List[str]
    eval: List[str]
    clean: List[str]
    carrier: List[str]

    @property
    def all(self) -> List[str]:
        return self.train + self.eval + self.clean + self.carrier


def default_caption_file(project_root: str | Path) -> Path:
    return Path(project_root) / "annotations" / "captions_train2017.json"


def load_coco_captions(caption_file: str | Path) -> List[str]:
    path = Path(caption_file)
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    annotations = data.get("annotations", data)
    prompts: List[str] = []
    for ann in annotations:
        caption = " ".join(str(ann.get("caption", "")).split()).strip()
        if caption:
            prompts.append(caption)

    if not prompts:
        raise ValueError(f"No captions found in {path}")
    return prompts


def sample_prompt_splits(
    caption_file: str | Path,
    seed: int,
    train_count: int,
    eval_count: int,
    clean_count: int,
    carrier_count: int = 128,
) -> PromptSplits:
    prompts = load_coco_captions(caption_file)
    required = train_count + eval_count + clean_count + carrier_count
    if len(prompts) < required:
        raise ValueError(
            f"{caption_file} only has {len(prompts)} captions, need at least {required}"
        )

    rng = random.Random(seed)
    indices = list(range(len(prompts)))
    rng.shuffle(indices)

    def take(n: int) -> List[str]:
        picked = indices[:n]
        del indices[:n]
        return [prompts[i] for i in picked]

    return PromptSplits(
        train=take(train_count),
        eval=take(eval_count),
        clean=take(clean_count),
        carrier=take(carrier_count),
    )


def prompt_batch(prompt_pool: Sequence[str], start: int, end: int) -> List[str]:
    if not prompt_pool:
        raise ValueError("Prompt pool is empty")
    return [prompt_pool[i % len(prompt_pool)] for i in range(start, end)]


def write_coco_metadata_json(destination: str | Path, prompts: Sequence[str]) -> Path:
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "annotations": [
            {"id": idx, "image_id": idx, "caption": prompt}
            for idx, prompt in enumerate(prompts)
        ]
    }
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return path
