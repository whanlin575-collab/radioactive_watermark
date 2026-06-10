"""Pipeline-level dtype safeguards used by every baseline radioactive script.

After PEFT-wrapped LoRA fine-tuning, ``pipe.unet`` may emit float32 latents
even though ``pipe.vae`` keeps fp16 weights, which makes ``vae.decode`` crash
with::

    RuntimeError: Input type (float) and bias type (c10::Half) should be the same.

We solve this with two complementary patches:

1.  ``cast_pipeline_fp16(pipe)`` merges any LoRA / PEFT wrappers into the base
    UNet (so the released model is structurally identical to a plain SD pipe)
    and casts the four core sub-modules (UNet, VAE, text encoder, scheduler)
    to ``torch.float16``.

2.  ``install_safe_vae_decode(pipe)`` wraps the VAE's ``decode`` method so any
    incoming latent tensor is moved to the VAE's actual ``dtype`` /
    ``device`` before the convolution call.  This handles all the leftover
    cases where another module produces fp32 latents at inference time.

Both helpers are idempotent and safe to call multiple times.
"""
from __future__ import annotations

from typing import Any

import torch


def _try_merge_lora(unet: Any) -> Any:
    """Best-effort merge of PEFT/LoRA adapters back into the base UNet.

    PEFT-wrapped models gain a ``merge_and_unload`` method that returns the
    base model with adapters baked in; once merged the structure is identical
    to a plain UNet and dtype handling becomes straightforward.
    """
    try:
        if hasattr(unet, "merge_and_unload"):
            return unet.merge_and_unload()
    except Exception:
        pass
    # Fall back to ``_orig_mod`` if torch.compile wrapped the model.
    return getattr(unet, "_orig_mod", unet)


def cast_pipeline_fp16(pipe: Any) -> Any:
    """Cast UNet / VAE / text encoder of ``pipe`` to fp16 in-place.

    Returns the (possibly replaced) pipeline so that callers can chain.
    """
    if hasattr(pipe, "unet"):
        pipe.unet = _try_merge_lora(pipe.unet).to(torch.float16)
    if hasattr(pipe, "vae"):
        pipe.vae = pipe.vae.to(torch.float16)
    if hasattr(pipe, "text_encoder") and pipe.text_encoder is not None:
        pipe.text_encoder = pipe.text_encoder.to(torch.float16)
    return pipe


def install_safe_vae_decode(pipe: Any) -> Any:
    """Wrap ``pipe.vae.decode`` so input latents are auto-cast to vae dtype."""
    vae = getattr(pipe, "vae", None)
    if vae is None or not hasattr(vae, "decode"):
        return pipe
    if getattr(vae, "_safe_decode_installed", False):
        return pipe

    orig_decode = vae.decode
    target_dtype_attr = lambda: vae.dtype  # bound at call time, not patch time
    target_device_attr = lambda: next(vae.parameters()).device

    def safe_decode(z, *args, **kwargs):
        try:
            tgt_dtype = target_dtype_attr()
            tgt_device = target_device_attr()
            if torch.is_tensor(z):
                if z.dtype != tgt_dtype or z.device != tgt_device:
                    z = z.to(dtype=tgt_dtype, device=tgt_device)
        except Exception:
            pass
        return orig_decode(z, *args, **kwargs)

    vae.decode = safe_decode
    vae._safe_decode_installed = True  # type: ignore[attr-defined]
    return pipe


def harden_for_inference(pipe: Any) -> Any:
    """Single-call helper used by the baseline rescue scripts."""
    cast_pipeline_fp16(pipe)
    install_safe_vae_decode(pipe)
    return pipe
