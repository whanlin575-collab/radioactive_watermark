"""
Cross-Operator Radioactive Watermarks for LDMs -- Configuration
================================================================

Framework: Watermark Bias Injection + Trainable Normalization Biases
+ Time-Weighted Spectral Carrier + Welch t-test Detection.

References:
  [1] Sablayrolles et al. "Radioactive data." ICML 2020.
  [2] Ho et al. "Denoising Diffusion Probabilistic Models." NeurIPS 2020.
  [3] Song, Meng, Ermon. "Denoising Diffusion Implicit Models." ICLR 2021.
  [4] Hu et al. "LoRA." ICLR 2022.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List, Optional


_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _get_model_dir() -> str:
    env_val = os.environ.get("RADIO_MODEL_DIR")
    if env_val and os.path.isdir(env_val) and os.path.isdir(os.path.join(env_val, "vae")):
        return os.path.abspath(env_val)
    for name in ["stable-diffusion-v1-4", "stable-diffusion-v1-5-main",
                 "stable-diffusion-2-1-base"]:
        p = os.path.join(_PROJECT_ROOT, "model", name)
        if os.path.exists(p) and os.path.exists(os.path.join(p, "vae")):
            return p
    return "runwayml/stable-diffusion-v1-5"


@dataclass
class RadioactiveConfig:

    # -- Model --
    model_id: str = field(default_factory=_get_model_dir)
    num_inference_steps: int = 50
    guidance_scale: float = 7.5
    image_size: int = 512

    # -- Watermark injection --
    beta: float = 10.0
    t_star_ratio: float = 0.3
    key_seed: int = 2025

    # -- Detection --
    detection_alpha: float = 0.01

    # -- Carrier --
    carrier_seed: int = 2025

    # -- Dataset sizes --
    num_watermarked_images: int = 200
    num_eval_images: int = 100
    num_clean_images: int = 100

    # -- LoRA / fine-tune --
    lora_rank: int = 8
    lora_alpha: int = 8
    lora_lr: float = 1e-4
    lora_epochs: int = 50
    lora_batch_size: int = 4
    lora_target_modules: List[str] = field(
        default_factory=lambda: ["to_q", "to_k", "to_v", "to_out.0"]
    )
    use_full_finetune: bool = False

    # -- Watermark Bias Injection (core mechanism) --
    radio_delta: float = 0.0
    radio_warmup_frac: float = 0.2
    train_all_biases: bool = False
    mnt_only: bool = False
    radioactive_lambda: float = 0.0  # deprecated

    # -- Prompts --
    prompts: List[str] = field(default_factory=lambda: [
        "a photo of a cat sitting on a windowsill",
        "a beautiful sunset over the ocean",
        "a portrait of a young woman, studio lighting",
        "a futuristic cityscape at night",
        "a bowl of fresh fruit on a wooden table",
        "a snowy mountain landscape with pine trees",
        "an astronaut riding a horse on mars",
        "a cozy cabin in the woods during autumn",
        "a detailed painting of a medieval castle",
        "a close-up photo of colorful flowers",
    ])

    # -- Runtime --
    device: str = "cuda"
    seed: int = 42
    output_dir: str = field(
        default_factory=lambda: os.path.join(_PROJECT_ROOT, "results", "lsr")
    )

    def to_dict(self) -> dict:
        import dataclasses
        return dataclasses.asdict(self)
