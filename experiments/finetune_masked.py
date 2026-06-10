"""
Per-sample MNT-mask LoRA + WBI fine-tuner
==========================================

Purpose: implement the threat model used in the dilution-sweep experiment.

Setting:
  - Training set is N_total images = N_wm watermarked + (N_total-N_wm) clean.
  - For each sample i with binary mask m_i in {0, 1}:
      * m_i = 1 (watermarked):  MNT target = epsilon - delta * v_w
      * m_i = 0 (clean):         standard target = epsilon
  - WBI parameter b_w is trained jointly across all samples.

Why this is the meaningful protocol:
  Under MNT applied uniformly to ALL samples (including dilution images),
  b_w converges to -delta * v_w regardless of dilution ratio, so AUC
  becomes insensitive to rho. That makes the dilution sweep vacuous.

  Under per-sample MNT (this file), b_w sees TWO competing signals:
       wm samples : pull b_w toward -delta * v_w  (weight rho)
       clean samples: pull b_w toward 0           (weight 1-rho)
  Equilibrium b_w ~ -rho * delta * v_w, so the detection score
  scales linearly with rho.  This *is* what we want to measure.

This module subclasses LoRAFineTuner and overrides only the loss
computation to apply a per-sample mask on the MNT shift.

References:
  [1] Sablayrolles 2020 ("Radioactive data"): pure data-side approach,
      tested at 1% dilution on classifiers.
  [2] Meintz 2026 ("Radioactive Watermarks"): diffusion-side approach,
      no dilution sweep reported.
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
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from accelerate import Accelerator

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from radioactive.train.finetune import (
    WatermarkedImageDataset,
    _enable_efficient_attention,
    _pick_mixed_precision,
    _RUNTIME_FLAGS,
)
from radioactive.config import RadioactiveConfig


class MaskedDataset(Dataset):
    """Wraps WatermarkedImageDataset with per-index MNT metadata."""
    def __init__(
        self,
        base: WatermarkedImageDataset,
        mask: np.ndarray,
        weights: Optional[np.ndarray] = None,
        carriers: Optional[np.ndarray] = None,
    ):
        self.base = base
        assert len(mask) == len(base), \
            f"mask len {len(mask)} != dataset len {len(base)}"
        self.mask = torch.from_numpy(np.asarray(mask, dtype=np.float32))
        if weights is None:
            weights = np.ones(len(base), dtype=np.float32)
        assert len(weights) == len(base), \
            f"weights len {len(weights)} != dataset len {len(base)}"
        self.weights = torch.from_numpy(np.asarray(weights, dtype=np.float32))
        self.carriers = None
        if carriers is not None:
            carriers = np.asarray(carriers, dtype=np.float32)
            assert carriers.shape[0] == len(base), \
                f"carriers first dim {carriers.shape[0]} != dataset len {len(base)}"
            carriers = carriers.reshape(len(base), 4, 64, 64)
            self.carriers = torch.from_numpy(carriers)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.base[idx]
        item["mnt_mask"] = self.mask[idx]
        item["mnt_weight"] = self.weights[idx]
        if self.carriers is not None:
            item["mnt_carrier"] = self.carriers[idx]
        return item


class MaskedLoRAFineTuner:
    """
    LoRA + WBI fine-tuner with per-sample MNT mask.

    Same ABI as LoRAFineTuner.finetune / .generate, plus an extra
    `sample_mask` argument to .finetune().
    """

    def __init__(self, config: RadioactiveConfig):
        self.config = config
        self.device = torch.device(config.device)

    def finetune(
        self,
        pipe: Any,
        images: Optional[List[Any]] = None,
        prompts: Optional[List[str]] = None,
        carrier_flat: Optional[np.ndarray] = None,
        sample_mask: Optional[np.ndarray] = None,
        sample_weights: Optional[np.ndarray] = None,
        sample_carriers: Optional[np.ndarray] = None,
        clean_leak_lambda: float = 0.0,
        asha_eval_fn: Optional[Any] = None,
        asha_eval_at_step: Optional[int] = None,
        asha_min_auc: float = 0.55,
    ) -> Any:
        """Sparse-aware MNT fine-tuner.

        For each sample i with mask m_i, the loss is:
            L_i = ||pred + b_w - (eps - delta * v_i * m_i)||^2
                + clean_leak_lambda * (1 - m_i) * <pred + b_w - eps, v_i>^2

        The clean-leakage term forces UNet output on non-watermarked samples to
        stay orthogonal to the carrier, which is the first-principles antidote
        to dilution at low watermark ratios.
        """
        from peft import LoraConfig, get_peft_model

        radio_delta = float(getattr(self.config, "radio_delta", 0.0))
        warmup_frac = float(getattr(self.config, "radio_warmup_frac", 0.2))
        clean_leak_lambda = float(clean_leak_lambda)

        use_sample_carriers = sample_carriers is not None
        use_mnt = (
            radio_delta > 0
            and (
                (carrier_flat is not None and len(carrier_flat) > 0)
                or use_sample_carriers
            )
        )

        v_w = None
        wm_bias = None

        if use_mnt:
            if use_sample_carriers:
                carriers_np = np.asarray(sample_carriers, dtype=np.float32)
                carriers_np = carriers_np.reshape(carriers_np.shape[0], -1)
                carriers_np = carriers_np / (
                    np.linalg.norm(carriers_np, axis=1, keepdims=True) + 1e-12
                )
                sample_carriers = carriers_np.reshape(carriers_np.shape[0], 4, 64, 64)
                carrier_dim = int(carriers_np.shape[1])
                mode = "per-sample carrier"
            else:
                v_np = np.asarray(carrier_flat, dtype=np.float32).flatten()
                v_np = v_np / (np.linalg.norm(v_np) + 1e-12)
                v_w = torch.from_numpy(v_np).reshape(1, 4, 64, 64).to(self.device)
                carrier_dim = int(len(v_np))
                mode = "single carrier"
            wm_bias = torch.nn.Parameter(
                torch.zeros(1, 4, 64, 64, device=self.device, dtype=torch.float32)
            )
            mse_inc = radio_delta ** 2 / carrier_dim
            print(f"[FT-mask] MNT+WBI (per-sample mask): delta={radio_delta}, "
                  f"warmup={warmup_frac:.0%}, mode={mode}, MSE_inc={mse_inc:.6f}")

        N = len(images) if images is not None else 0
        if sample_mask is None:
            sample_mask = np.ones(N, dtype=np.float32)
        sample_mask = np.asarray(sample_mask, dtype=np.float32)
        if sample_weights is None:
            sample_weights = np.ones(N, dtype=np.float32)
        sample_weights = np.asarray(sample_weights, dtype=np.float32)
        n_wm = int(sample_mask.sum())
        print(f"[FT-mask] N_total={N}  N_wm={n_wm}  N_clean={N - n_wm} "
              f"(rho={n_wm / max(N, 1):.4f})")
        print(f"[FT-mask] sample weights: mean={sample_weights.mean():.3f}, "
              f"max={sample_weights.max():.3f}, wm_mean="
              f"{sample_weights[sample_mask > 0.5].mean() if n_wm else 0:.3f}")

        base_dataset = WatermarkedImageDataset(
            images=images,
            image_size=self.config.image_size,
            prompts=prompts or self.config.prompts,
        )
        dataset = MaskedDataset(base_dataset, sample_mask, sample_weights, sample_carriers)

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
        vae.requires_grad_(False)
        text_encoder.requires_grad_(False)

        nw = 0 if sys.platform == "win32" else min(4, os.cpu_count() or 2)
        dataloader = DataLoader(
            dataset,
            batch_size=self.config.lora_batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=nw,
            pin_memory=True,
            persistent_workers=nw > 0,
        )

        lora_config = LoraConfig(
            r=self.config.lora_rank,
            lora_alpha=self.config.lora_alpha,
            target_modules=self.config.lora_target_modules,
            lora_dropout=0.0,
            bias="none",
        )
        unet = get_peft_model(unet, lora_config)

        trainable = sum(p.numel() for p in unet.parameters() if p.requires_grad)
        total = sum(p.numel() for p in unet.parameters())
        wbi_extra = wm_bias.numel() if wm_bias is not None else 0
        print(f"[FT-mask] LoRA(r={self.config.lora_rank}) | attn={attn_type} | "
              f"params={trainable + wbi_extra:,}/{total + wbi_extra:,} "
              f"({100*(trainable+wbi_extra)/(total+wbi_extra):.2f}%)"
              f"{f' | b_w={wbi_extra:,}' if wbi_extra else ''}")

        all_params = [p for p in unet.parameters() if p.requires_grad]
        if wm_bias is not None:
            all_params.append(wm_bias)
        optimizer = torch.optim.AdamW(all_params, lr=self.config.lora_lr, weight_decay=1e-4)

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
        if wm_bias is not None:
            wm_bias = wm_bias.to(train_device)

        unet.train()
        global_step = 0
        n_epochs = self.config.lora_epochs
        wbi_warmup_epochs = max(1, int(warmup_frac * n_epochs))
        total_steps = n_epochs * len(dataloader)
        asha_kill_step = (
            asha_eval_at_step if asha_eval_at_step is not None
            else max(1, total_steps // 2)
        )
        asha_killed = False
        asha_check_done = False

        print(f"[FT-mask] {n_epochs} ep, {len(dataloader)} steps/ep, "
              f"batch={self.config.lora_batch_size} | mp={mixed_precision}")

        for epoch in range(n_epochs):
            epoch_loss = 0.0
            n_batches = 0

            delta_now = (
                radio_delta * min(1.0, (epoch + 1) / wbi_warmup_epochs)
                if use_mnt else 0.0
            )

            for batch in dataloader:
                pixel_values = batch["pixel_values"].to(train_device, dtype=vae.dtype)
                prompts_batch = batch["prompt"]
                mask_batch = batch["mnt_mask"].to(
                    train_device, dtype=torch.float32, non_blocking=True
                )  # shape (B,)
                weight_batch = batch["mnt_weight"].to(
                    train_device, dtype=torch.float32, non_blocking=True
                )
                carrier_batch = None
                if "mnt_carrier" in batch:
                    carrier_batch = batch["mnt_carrier"].to(
                        train_device, dtype=torch.float32, non_blocking=True
                    )

                with torch.no_grad():
                    latents = vae.encode(pixel_values).latent_dist.sample()
                    latents = latents * vae.config.scaling_factor

                noise = torch.randn_like(latents)
                timesteps = torch.randint(
                    0, noise_scheduler.config.num_train_timesteps,
                    (latents.shape[0],), device=train_device,
                ).long()
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

                with torch.no_grad():
                    text_inputs = tokenizer(
                        list(prompts_batch),
                        padding="max_length",
                        max_length=tokenizer.model_max_length,
                        truncation=True,
                        return_tensors="pt",
                    )
                    encoder_hidden = text_encoder(
                        text_inputs.input_ids.to(train_device)
                    )[0]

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
                    # Per-sample MNT shift:
                    #   single-carrier: target_i = noise - delta * v * mask_i
                    #   multi-user:     target_i = noise - delta * v_i * mask_i
                    mask_b = mask_batch.view(-1, 1, 1, 1)
                    carrier_b = carrier_batch if carrier_batch is not None else v_w
                    target = noise_f - delta_now * carrier_b * mask_b
                    diff = pred_f + wm_bias - target
                    per_sample = (diff ** 2).mean(dim=(1, 2, 3))
                    loss = (per_sample * weight_batch).mean()

                    # Sparse-aware clean-leakage suppression (v2).
                    # First-principles fix: penalize the LoRA update's carrier
                    # projection only on clean samples, NOT pred + b_w.  The
                    # bias b_w is supposed to converge to ``-delta * v``;
                    # including it in the penalty pulls b_w back toward zero
                    # and fights the MNT objective (which is exactly what the
                    # earlier version did and why the rho-linear ceiling did
                    # not move in the WikiArt sweep).
                    #
                    # Definition: leak_i = <pred_i - eps_i, v_i> / sqrt(D)
                    # On watermarked samples this term is allowed (the model
                    # *should* shift in the carrier direction); on clean
                    # samples we explicitly require it to be zero, breaking
                    # the bias-vs-LoRA degeneracy.
                    if clean_leak_lambda > 0:
                        denom = float(np.prod(carrier_b.shape[1:])) ** 0.5
                        lora_only = pred_f - noise_f
                        leak = (lora_only * carrier_b).sum(dim=(1, 2, 3)) / denom
                        clean_mask = (1.0 - mask_batch)
                        leak_pen = (leak ** 2) * clean_mask
                        loss = loss + clean_leak_lambda * leak_pen.mean()
                else:
                    per_sample = ((pred_f - noise_f) ** 2).mean(dim=(1, 2, 3))
                    loss = (per_sample * weight_batch).mean()

                accelerator.backward(loss)
                clip_params = [p for p in unet.parameters() if p.requires_grad]
                if wm_bias is not None:
                    clip_params.append(wm_bias)
                accelerator.clip_grad_norm_(clip_params, max_norm=1.0)
                optimizer.step()
                scheduler_lr.step()

                epoch_loss += loss.item()
                n_batches += 1
                global_step += 1

                if (
                    not asha_check_done
                    and asha_eval_fn is not None
                    and global_step >= asha_kill_step
                    and accelerator.is_main_process
                ):
                    asha_check_done = True
                    try:
                        unet_eval = accelerator.unwrap_model(unet)
                        bias_eval = (
                            wm_bias.data.detach() if wm_bias is not None else None
                        )
                        auc_now = asha_eval_fn(unet_eval, bias_eval, global_step)
                        accelerator.print(
                            f"  [ASHA] step={global_step}/{total_steps} AUC_mid={auc_now:.4f} "
                            f"(min={asha_min_auc:.2f})"
                        )
                        if auc_now < asha_min_auc:
                            asha_killed = True
                            accelerator.print(
                                f"  [ASHA] killing run early (AUC<{asha_min_auc:.2f})"
                            )
                            break
                    except Exception as exc:
                        accelerator.print(f"  [ASHA] eval failed, continuing: {exc}")

            if asha_killed:
                break

            avg_loss = epoch_loss / max(n_batches, 1)
            lr_now = optimizer.param_groups[0]['lr']
            bias_norm = float(wm_bias.data.norm()) if wm_bias is not None else 0.0

            log_path = os.path.join(self.config.output_dir, "training_log.json")
            log: Dict[str, Any] = {}
            if os.path.exists(log_path):
                try:
                    with open(log_path, "r", encoding="utf-8") as f:
                        log = json.load(f)
                except Exception:
                    pass
            log.setdefault("epochs", []).append({
                "epoch": epoch + 1,
                "loss": float(avg_loss),
                "delta": float(delta_now),
                "wm_bias_norm": bias_norm,
                "lr": float(lr_now),
                "step": global_step,
            })
            if accelerator.is_main_process:
                os.makedirs(self.config.output_dir, exist_ok=True)
                with open(log_path, "w", encoding="utf-8") as f:
                    json.dump(log, f, indent=2, ensure_ascii=False)

            if (epoch + 1) % max(1, n_epochs // 5) == 0 or epoch == 0:
                accelerator.print(
                    f"  Ep {epoch+1}/{n_epochs}  loss={avg_loss:.6f}  "
                    f"delta={delta_now:.2f}  |b_w|={bias_norm:.3f}  lr={lr_now:.2e}"
                )

        if asha_killed:
            print(f"[FT-mask] ASHA early-stop at step={global_step}/{total_steps}")
        out_dir = os.path.join(self.config.output_dir, "lora_weights")
        if accelerator.is_main_process:
            os.makedirs(out_dir, exist_ok=True)
        accelerator.wait_for_everyone()
        unet_to_save = accelerator.unwrap_model(unet)
        if accelerator.is_main_process:
            unet_to_save.save_pretrained(out_dir)
            if wm_bias is not None:
                torch.save(wm_bias.data.detach().cpu(), os.path.join(out_dir, "wm_bias.pt"))
            print(f"[FT-mask] Weights saved to {out_dir}")

        pipe.unet = unet_to_save
        if wm_bias is not None:
            pipe._wm_bias = wm_bias.data.detach()
        return pipe

    def generate(self, pipe, prompts, n_images: int = 100, save_dir: Optional[str] = None):
        # Reuse the standard generation path of the upstream class.
        from radioactive.train.finetune import LoRAFineTuner
        return LoRAFineTuner(self.config).generate(pipe, prompts, n_images=n_images, save_dir=save_dir)
