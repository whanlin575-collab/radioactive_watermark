"""
Textual-Inversion Fine-Tuner (UNet frozen, embedding-only)
============================================================

Implements Textual Inversion (Gal et al., ICLR 2023) with optional
MNT-target shaping for radioactive-watermark stress testing.

The point of including this trainer in our SOTA suite is precisely
to expose a methodological boundary:

  - Standard radioactive-watermark theory assumes UNet weights move
    so that the watermark bias b_w can be absorbed.
  - Textual Inversion freezes UNet entirely and trains only a new
    text embedding e_token (≈ 768 floats per token).
  - Since the carrier v_w lives in the (4,64,64)=16384-d latent
    space and the text embedding cannot directly add a constant
    spatial bias, b_w cannot be absorbed.
  - Empirically the watermark signal should be weak (AUC near 0.5
    to 0.7 depending on ɛ-shift compensation through cross-attention).

This is the kind of negative-but-informative result that turns a
limitation paragraph from defensive to constructive.
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import sys
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from accelerate import Accelerator

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from radioactive.train.finetune import (
    WatermarkedImageDataset,
    _enable_efficient_attention,
    _pick_mixed_precision,
)
from radioactive.config import RadioactiveConfig


class TextualInversionFineTuner:
    """
    Train ONE new text-embedding token for a radioactive concept.
    UNet, VAE, and rest of text encoder are frozen.

    Args:
        config: RadioactiveConfig (uses .lora_lr, .lora_epochs, .lora_batch_size,
                .image_size, .output_dir, .radio_delta).
        placeholder_token: the new token to inject (e.g. "<wm-token>").
        initializer_token: existing token used to init the new embedding.
    """

    def __init__(
        self,
        config: RadioactiveConfig,
        placeholder_token: str = "<wm-token>",
        initializer_token: str = "object",
    ):
        self.config = config
        self.device = torch.device(config.device)
        self.placeholder_token = placeholder_token
        self.initializer_token = initializer_token

    def _add_token(self, tokenizer, text_encoder):
        ids = tokenizer.add_tokens([self.placeholder_token])
        if ids == 0:
            # token already exists
            placeholder_id = tokenizer.convert_tokens_to_ids(self.placeholder_token)
        else:
            placeholder_id = tokenizer.convert_tokens_to_ids(self.placeholder_token)

        text_encoder.resize_token_embeddings(len(tokenizer))
        init_ids = tokenizer.encode(self.initializer_token, add_special_tokens=False)
        if not init_ids:
            init_ids = [tokenizer.eos_token_id]
        with torch.no_grad():
            tok_emb = text_encoder.get_input_embeddings().weight
            tok_emb[placeholder_id] = tok_emb[init_ids[0]].clone()
        return placeholder_id

    def finetune(
        self,
        pipe: Any,
        images: Optional[List[Any]] = None,
        prompts: Optional[List[str]] = None,
        carrier_flat: Optional[np.ndarray] = None,
    ) -> Any:
        radio_delta = float(getattr(self.config, "radio_delta", 0.0))
        warmup_frac = float(getattr(self.config, "radio_warmup_frac", 0.2))

        use_mnt = (
            carrier_flat is not None and radio_delta > 0 and len(carrier_flat) > 0
        )

        v_w = None
        if use_mnt:
            v_np = np.asarray(carrier_flat, dtype=np.float32).flatten()
            v_np = v_np / (np.linalg.norm(v_np) + 1e-12)
            v_w = torch.from_numpy(v_np).reshape(1, 4, 64, 64).to(self.device)

        unet = pipe.unet
        vae = pipe.vae
        text_encoder = pipe.text_encoder
        tokenizer = pipe.tokenizer
        noise_scheduler = pipe.scheduler

        try:
            torch._dynamo.reset()
            if hasattr(unet, "_orig_mod"):
                unet = unet._orig_mod
                pipe.unet = unet
        except Exception:
            pass

        attn_type = _enable_efficient_attention(unet)

        unet.requires_grad_(False)
        vae.requires_grad_(False)
        # Freeze all of text encoder EXCEPT the embedding layer
        text_encoder.requires_grad_(False)
        emb_input = text_encoder.get_input_embeddings()
        emb_input.weight.requires_grad_(True)

        placeholder_id = self._add_token(tokenizer, text_encoder)
        print(f"[TI] placeholder='{self.placeholder_token}' id={placeholder_id} "
              f"init='{self.initializer_token}' attn={attn_type}", flush=True)

        # Append placeholder to prompts: "<placeholder> photo of {prompt}"
        if prompts is None:
            prompts = self.config.prompts
        prompts_aug = [f"{self.placeholder_token} photo of {p}" for p in prompts]

        dataset = WatermarkedImageDataset(
            images=images, image_size=self.config.image_size, prompts=prompts_aug,
        )
        nw = 0 if sys.platform == "win32" else min(2, os.cpu_count() or 2)
        dataloader = DataLoader(
            dataset,
            batch_size=self.config.lora_batch_size,
            shuffle=True, drop_last=True, num_workers=nw, pin_memory=True,
            persistent_workers=nw > 0,
        )

        emb_layer = text_encoder.get_input_embeddings()
        optimizer = torch.optim.AdamW(
            [emb_layer.weight], lr=self.config.lora_lr, weight_decay=0.0,
        )

        total_steps = self.config.lora_epochs * len(dataloader)
        warmup_steps = min(100, total_steps // 10)

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step) / max(1, warmup_steps)
            progress = float(step - warmup_steps) / max(1, total_steps - warmup_steps)
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

        scheduler_lr = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        mixed_precision = _pick_mixed_precision(False)
        accelerator = Accelerator(mixed_precision=mixed_precision)
        unet, optimizer, dataloader, scheduler_lr = accelerator.prepare(
            unet, optimizer, dataloader, scheduler_lr
        )
        train_device = accelerator.device
        if v_w is not None:
            v_w = v_w.to(train_device)

        # Save initial embedding to restore non-trainable rows after each step
        original_emb = emb_layer.weight.data.clone()
        original_emb_dev = original_emb.to(train_device)

        text_encoder.train()
        unet.eval()
        global_step = 0
        n_epochs = self.config.lora_epochs
        wbi_warmup_epochs = max(1, int(warmup_frac * n_epochs))

        print(f"[TI] {n_epochs} ep, {len(dataloader)} steps/ep, "
              f"batch={self.config.lora_batch_size} | mp={mixed_precision}")

        for epoch in range(n_epochs):
            epoch_loss = 0.0
            n_batches = 0
            delta_now = (
                radio_delta * min(1.0, (epoch + 1) / wbi_warmup_epochs) if use_mnt else 0.0
            )
            for batch in dataloader:
                pixel_values = batch["pixel_values"].to(train_device, dtype=vae.dtype)
                prompts_batch = batch["prompt"]

                with torch.no_grad():
                    latents = vae.encode(pixel_values).latent_dist.sample()
                    latents = latents * vae.config.scaling_factor

                noise = torch.randn_like(latents)
                timesteps = torch.randint(
                    0, noise_scheduler.config.num_train_timesteps,
                    (latents.shape[0],), device=train_device,
                ).long()
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

                # Tokenize prompts; allow gradient through placeholder embedding
                text_inputs = tokenizer(
                    list(prompts_batch),
                    padding="max_length",
                    max_length=tokenizer.model_max_length,
                    truncation=True, return_tensors="pt",
                )
                input_ids = text_inputs.input_ids.to(train_device)
                # Run text encoder under enabled grad on the embedding only
                encoder_hidden = text_encoder(input_ids)[0]

                optimizer.zero_grad(set_to_none=True)

                amp_ctx = accelerator.autocast() if mixed_precision != "no" else contextlib.nullcontext()
                with amp_ctx:
                    noise_pred = unet(
                        noisy_latents.to(dtype=unet.dtype),
                        timesteps,
                        encoder_hidden_states=encoder_hidden.to(dtype=unet.dtype),
                    ).sample

                pred_f = noise_pred.float()
                noise_f = noise.float()

                if use_mnt and delta_now > 0:
                    target = noise_f - delta_now * v_w
                    loss = F.mse_loss(pred_f, target)
                else:
                    loss = F.mse_loss(pred_f, noise_f)

                accelerator.backward(loss)
                optimizer.step()
                scheduler_lr.step()

                # zero gradient effect on every embedding row except placeholder
                with torch.no_grad():
                    mask = torch.ones_like(emb_layer.weight)
                    mask[placeholder_id] = 0.0
                    emb_layer.weight.data = (
                        emb_layer.weight.data * (1 - mask) + original_emb_dev * mask
                    )

                epoch_loss += loss.item()
                n_batches += 1
                global_step += 1

            avg_loss = epoch_loss / max(n_batches, 1)
            lr_now = optimizer.param_groups[0]['lr']

            log_path = os.path.join(self.config.output_dir, "training_log.json")
            log: Dict[str, Any] = {}
            if os.path.exists(log_path):
                try:
                    with open(log_path, "r", encoding="utf-8") as f:
                        log = json.load(f)
                except Exception:
                    pass
            log.setdefault("epochs", []).append({
                "epoch": epoch + 1, "loss": float(avg_loss),
                "delta": float(delta_now), "lr": float(lr_now), "step": global_step,
            })
            if accelerator.is_main_process:
                os.makedirs(self.config.output_dir, exist_ok=True)
                with open(log_path, "w", encoding="utf-8") as f:
                    json.dump(log, f, indent=2, ensure_ascii=False)

            if (epoch + 1) % max(1, n_epochs // 5) == 0 or epoch == 0:
                accelerator.print(
                    f"  Ep {epoch+1}/{n_epochs}  loss={avg_loss:.6f}  "
                    f"delta={delta_now:.2f}  lr={lr_now:.2e}"
                )

        out_dir = os.path.join(self.config.output_dir, "ti_weights")
        if accelerator.is_main_process:
            os.makedirs(out_dir, exist_ok=True)
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            placeholder_emb = emb_layer.weight.data[placeholder_id].detach().cpu()
            torch.save({
                "placeholder_token": self.placeholder_token,
                "placeholder_id": placeholder_id,
                "embedding": placeholder_emb,
            }, os.path.join(out_dir, "ti_embedding.pt"))
            print(f"[TI] embedding saved to {out_dir}")
        return pipe, self.placeholder_token

    def generate(
        self,
        pipe,
        prompts: List[str],
        n_images: int = 100,
        save_dir: Optional[str] = None,
    ):
        from radioactive.train.finetune import LoRAFineTuner
        # Use augmented prompts so the trained token participates
        augmented = [f"{self.placeholder_token} photo of {p}" for p in prompts]
        return LoRAFineTuner(self.config).generate(pipe, augmented, n_images=n_images, save_dir=save_dir)
