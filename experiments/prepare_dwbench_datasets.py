"""
Prepare DWBench / Fine-tuning-WBench Generation Datasets
========================================================

Downloads small, reproducible subsets for the three generation-task datasets
used by DWBench and the fine-tuning watermark benchmark:

  - Pokémon
  - CelebA / CelebA-HQ style face images
  - WikiArt

Outputs a common manifest:

  <output>/<dataset>/
    images/000000.png
    metadata.jsonl   {"file_name": "...", "caption": "...", "source": "..."}
    captions.json    COCO-style annotations compatible with protocol_alignment.py

The script tries HuggingFace datasets first and keeps the layout simple so the
auditing scripts can treat all datasets identically.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from PIL import Image

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)


DATASET_CANDIDATES: Dict[str, List[Tuple[str, Optional[str], str]]] = {
    "pokemon": [
        ("diffusers/pokemon-gpt4-captions", None, "image"),
        ("lambdalabs/pokemon-blip-captions", None, "image"),
        ("huggan/pokemon", None, "image"),
    ],
    "celeba": [
        ("mattymchen/celeba-hq", None, "image"),
        ("flwrlabs/celeba", None, "image"),
        ("korexyz/celeba-hq-256x256", None, "image"),
        ("nielsr/CelebA-faces", None, "image"),
    ],
    "wikiart": [
        ("AterMors/wikiart_recaption", None, "image"),
        ("Artificio/WikiArt", None, "image"),
        ("huggan/wikiart", None, "image"),
    ],
}


def P(msg: str) -> None:
    print(msg, flush=True)


def _pick_caption(example: Dict[str, Any], dataset_name: str) -> str:
    for key in ("caption", "text", "prompt", "blip_caption", "description"):
        val = example.get(key)
        if isinstance(val, str) and val.strip():
            return " ".join(val.split())
        if isinstance(val, list) and val and isinstance(val[0], str) and val[0].strip():
            return " ".join(val[0].split())

    if dataset_name == "pokemon":
        return "a pokemon character, high quality illustration"
    if dataset_name == "celeba":
        return "a high quality portrait photo of a person"
    if dataset_name == "wikiart":
        artist = example.get("artist")
        style = example.get("style") or example.get("genre")
        if artist or style:
            parts = ["a painting"]
            if style:
                parts.append(f"in {style} style")
            if artist:
                parts.append(f"by {artist}")
            return " ".join(parts)
        return "a high quality artwork painting"
    return "a high quality image"


def _coerce_image(value: Any) -> Optional[Image.Image]:
    if isinstance(value, Image.Image):
        return value.convert("RGB")
    if isinstance(value, dict) and "path" in value:
        try:
            return Image.open(value["path"]).convert("RGB")
        except Exception:
            return None
    return None


def _load_hf_dataset(name: str, config: Optional[str], split: str, streaming: bool):
    from datasets import load_dataset

    if config:
        return load_dataset(name, config, split=split, streaming=streaming)
    return load_dataset(name, split=split, streaming=streaming)


def prepare_one(dataset_name: str, output_root: Path, n_images: int, image_size: int, split: str, streaming: bool) -> Dict[str, Any]:
    out_dir = output_root / dataset_name
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    if (out_dir / "metadata.jsonl").exists() and len(list(img_dir.glob("*.png"))) >= n_images:
        P(f"[skip] {dataset_name}: already has >= {n_images} images")
        return {"dataset": dataset_name, "status": "cached", "path": str(out_dir)}

    last_error = None
    ds = None
    source_name = None
    image_key = None
    for hf_name, cfg, key in DATASET_CANDIDATES[dataset_name]:
        try:
            P(f"[load] {dataset_name}: {hf_name} streaming={streaming}")
            ds = _load_hf_dataset(hf_name, cfg, split, streaming=streaming)
            source_name = hf_name
            image_key = key
            break
        except Exception as ex:
            last_error = ex
            P(f"  [warn] failed {hf_name}: {ex}")

    if ds is None and streaming:
        P(f"[fallback] {dataset_name}: retry without streaming")
        for hf_name, cfg, key in DATASET_CANDIDATES[dataset_name]:
            try:
                P(f"[load] {dataset_name}: {hf_name} streaming=False")
                ds = _load_hf_dataset(hf_name, cfg, split, streaming=False)
                source_name = hf_name
                image_key = key
                break
            except Exception as ex:
                last_error = ex
                P(f"  [warn] failed {hf_name}: {ex}")

    if ds is None:
        raise RuntimeError(f"Could not load {dataset_name}. Last error: {last_error}")

    records: List[Dict[str, Any]] = []
    annotations: List[Dict[str, Any]] = []
    idx = 0
    for ex in ds:
        img = None
        if image_key in ex:
            img = _coerce_image(ex[image_key])
        if img is None:
            for val in ex.values():
                img = _coerce_image(val)
                if img is not None:
                    break
        if img is None:
            continue

        img = img.resize((image_size, image_size), Image.LANCZOS)
        file_name = f"{idx:06d}.png"
        img.save(img_dir / file_name)
        caption = _pick_caption(ex, dataset_name)
        records.append({"file_name": file_name, "caption": caption, "source": source_name})
        annotations.append({"image_id": idx, "id": idx, "caption": caption, "file_name": file_name})
        idx += 1
        if idx >= n_images:
            break

    if idx < n_images:
        raise RuntimeError(f"{dataset_name}: only prepared {idx}/{n_images} images")

    with (out_dir / "metadata.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (out_dir / "captions.json").open("w", encoding="utf-8") as f:
        json.dump({"annotations": annotations}, f, indent=2, ensure_ascii=False)
    with (out_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset": dataset_name,
                "source": source_name,
                "n_images": idx,
                "image_size": image_size,
                "image_dir": str(img_dir),
                "caption_file": str(out_dir / "captions.json"),
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    P(f"[done] {dataset_name}: {idx} images -> {out_dir}")
    return {"dataset": dataset_name, "status": "done", "path": str(out_dir), "n_images": idx}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", default=os.environ.get("DWBENCH_DATA_ROOT", "/root/autodl-tmp/runs/dwbench_data"))
    parser.add_argument("--datasets", nargs="*", default=["pokemon", "celeba", "wikiart"], choices=sorted(DATASET_CANDIDATES))
    parser.add_argument("--n-images", type=int, default=600)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--split", default="train")
    parser.add_argument("--no-streaming", action="store_true", help="Disable HF streaming mode")
    args = parser.parse_args()

    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    results = []
    for name in args.datasets:
        results.append(prepare_one(name, output_root, args.n_images, args.image_size, args.split, streaming=not args.no_streaming))

    with (output_root / "dwbench_data_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
    os._exit(0)
