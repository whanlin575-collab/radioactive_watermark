"""
Watermark Bias Injection (WBI) Fine-Tuner for LDMs
====================================================

Core mechanism: Explicit output bias b_w + trainable normalization
biases + Modified Noise Target.

Why all prior approaches failed on LDMs:
  - Data-level latent shift: signal erased by VAE + noising-denoising
    (Meintz et al., ICLR 2026).
  - MNT without bias capacity: LoRA modifies weight MATRICES (B@A@x,
    multiplicative), cannot represent a constant additive shift.
    Experimentally confirmed: AUC ≈ 0.5 with MNT alone.

The fix -- give the model explicit ADDITIVE capacity:

  b_w ∈ R^{4×64×64}: a trainable parameter ADDED to UNet output.
  Under MNT target eps_target = eps − δ v_w, the optimizer sets:
    b_w → −δ v_w   (absorbs the watermark)
    LoRA → predict eps   (handles denoising, unaffected)

  These two objectives DECOUPLE because b_w handles the constant
  part and LoRA handles the input-dependent part.

  Generation:  at every DDIM step, eps_final = eps_cfg + b_w.
  The constant bias accumulates through the sampling chain (DDIM
  is linear in eps_pred, Song et al. ICLR 2021 eq.12), producing
  a deterministic shift in z_0 detectable via Welch t-test.

  Quality:  MSE_increase = δ²/D.  For δ=5, D=16384: <0.1%.

References:
  [1] Ho et al. "DDPM." NeurIPS 2020.
  [2] Hu et al. "LoRA." ICLR 2022.
  [3] Song, Meng, Ermon. "DDIM." ICLR 2021.
  [4] Sablayrolles et al. "Radioactive data." ICML 2020.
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

from ..config import RadioactiveConfig

def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _configure_runtime_flags() -> Dict[str, bool]:
    fast_mode = _env_flag("RADIO_FAST_TRAIN", False)
    allow_nondeterministic = _env_flag("RADIO_ALLOW_NONDETERMINISTIC", fast_mode)
    allow_tf32 = _env_flag("RADIO_ALLOW_TF32", fast_mode)
    cache_train_features = _env_flag("RADIO_CACHE_TRAIN_FEATURES", fast_mode)

    torch.backends.cudnn.benchmark = allow_nondeterministic
    torch.backends.cudnn.deterministic = not allow_nondeterministic
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.90)
        if hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        if hasattr(torch.backends.cudnn, "allow_tf32"):
            torch.backends.cudnn.allow_tf32 = allow_tf32

    return {
        "fast_mode": fast_mode,
        "allow_nondeterministic": allow_nondeterministic,
        "allow_tf32": allow_tf32,
        "cache_train_features": cache_train_features,
    }


_RUNTIME_FLAGS = _configure_runtime_flags()


class WatermarkedImageDataset(Dataset):

    def __init__(
        self,
        images: Optional[List[Any]] = None,
        image_dir: Optional[str] = None,
        image_size: int = 512,
        prompts: Optional[List[str]] = None,
    ):
        self.image_size = image_size
        self.prompts = prompts or []

        if images is not None:
            self.images = images
            self.from_disk = False
        elif image_dir is not None:
            exts = {".png", ".jpg", ".jpeg", ".webp"}
            self.image_paths = sorted([
                os.path.join(image_dir, f) for f in os.listdir(image_dir)
                if os.path.splitext(f)[1].lower() in exts
            ])
            self.images = None
            self.from_disk = True
        else:
            raise ValueError("Need images or image_dir")

    def __len__(self) -> int:
        if self.from_disk:
            return len(self.image_paths)
        return len(self.images)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if self.from_disk:
            img = Image.open(self.image_paths[idx]).convert("RGB")
        else:
            img = self.images[idx]
            if not isinstance(img, Image.Image):
                img = Image.fromarray((np.array(img) * 255).astype(np.uint8))

        img = img.resize((self.image_size, self.image_size), Image.LANCZOS)
        img_np = np.array(img).astype(np.float32) / 255.0
        img_tensor = torch.from_numpy(img_np).permute(2, 0, 1)
        img_tensor = img_tensor * 2.0 - 1.0

        prompt = self.prompts[idx % len(self.prompts)] if self.prompts else ""
        return {"pixel_values": img_tensor, "prompt": prompt}


class CachedTrainDataset(Dataset):

    def __init__(
        self,
        latent_means: torch.Tensor,
        latent_stds: torch.Tensor,
        encoder_hiddens: torch.Tensor,
    ):
        self.latent_means = latent_means
        self.latent_stds = latent_stds
        self.encoder_hiddens = encoder_hiddens

    def __len__(self) -> int:
        return int(self.latent_means.shape[0])

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return {
            "latent_mean": self.latent_means[idx],
            "latent_std": self.latent_stds[idx],
            "encoder_hidden": self.encoder_hiddens[idx],
        }


def _enable_efficient_attention(unet):
    """Prefer xformers on modern GPUs, then fall back safely."""
    if torch.cuda.is_available():
        try:
            unet.enable_xformers_memory_efficient_attention()
            return "xformers"
        except Exception:
            pass
        try:
            if hasattr(torch.backends.cuda, "enable_flash_sdp"):
                torch.backends.cuda.enable_flash_sdp(True)
                torch.backends.cuda.enable_mem_efficient_sdp(True)
                torch.backends.cuda.enable_math_sdp(True)
            return "sdpa"
        except Exception:
            pass
    return "default"


def _pick_mixed_precision(use_full_ft: bool) -> str:
    if use_full_ft:
        return "no"
    if torch.cuda.is_available() and hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
        return "bf16"
    return "fp16"


class LoRAFineTuner:
    """
    Fine-tuner with Watermark Bias Injection (WBI).

    Modes:
      - Standard LoRA  (radio_delta=0): no watermark
      - LoRA + WBI     (radio_delta>0): b_w + MNT + optional bias training
      - FullFT + WBI   (use_full_finetune): all params + b_w
    """

    def __init__(self, config: RadioactiveConfig):
        self.config = config
        self.device = torch.device(config.device)

    def _build_feature_cache(
        self,
        dataset: Dataset,
        vae: Any,
        tokenizer: Any,
        text_encoder: Any,
    ) -> Dataset:
        cache_loader = DataLoader(
            dataset,
            batch_size=self.config.lora_batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=0,
            pin_memory=torch.cuda.is_available(),
        )

        latent_means: List[torch.Tensor] = []
        latent_stds: List[torch.Tensor] = []
        encoder_hiddens: List[torch.Tensor] = []

        t0 = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
        t1 = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
        if t0 is not None:
            t0.record()

        for batch in cache_loader:
            pixel_values = batch["pixel_values"].to(self.device, dtype=vae.dtype, non_blocking=True)
            prompts_batch = list(batch["prompt"])

            with torch.no_grad():
                posterior = vae.encode(pixel_values).latent_dist
                text_inputs = tokenizer(
                    prompts_batch,
                    padding="max_length",
                    max_length=tokenizer.model_max_length,
                    truncation=True,
                    return_tensors="pt",
                )
                encoder_hidden = text_encoder(text_inputs.input_ids.to(self.device))[0]

            latent_means.append(posterior.mean.detach().cpu().to(torch.float16))
            latent_stds.append(posterior.std.detach().cpu().to(torch.float16))
            encoder_hiddens.append(encoder_hidden.detach().cpu().to(torch.float16))

        if t1 is not None:
            t1.record()
            torch.cuda.synchronize()
            cache_sec = t0.elapsed_time(t1) / 1000.0
        else:
            cache_sec = 0.0

        cached_dataset = CachedTrainDataset(
            latent_means=torch.cat(latent_means, dim=0),
            latent_stds=torch.cat(latent_stds, dim=0),
            encoder_hiddens=torch.cat(encoder_hiddens, dim=0),
        )
        print(
            f"[FT] Cached train features: n={len(cached_dataset)} "
            f"(latents+text, build={cache_sec:.1f}s)"
        )
        return cached_dataset

    def finetune(
        self,
        pipe: Any,
        images: Optional[List[Any]] = None,
        image_dir: Optional[str] = None,
        prompts: Optional[List[str]] = None,
        carrier_flat: Optional[np.ndarray] = None,
    ) -> Any:
        from peft import LoraConfig, get_peft_model

        use_full_ft = getattr(self.config, "use_full_finetune", False)
        radio_delta = getattr(self.config, "radio_delta", 0.0)
        warmup_frac = getattr(self.config, "radio_warmup_frac", 0.2)
        train_biases = getattr(self.config, "train_all_biases", False)

        use_mnt = (
            carrier_flat is not None
            and radio_delta > 0
            and len(carrier_flat) > 0
        )
        mnt_only = getattr(self.config, "mnt_only", False)
        use_wbi = use_mnt and not mnt_only

        v_w = None
        wm_bias = None

        if use_mnt:
            v_np = np.asarray(carrier_flat, dtype=np.float32).flatten()
            v_np = v_np / (np.linalg.norm(v_np) + 1e-12)
            v_w = torch.from_numpy(v_np).reshape(1, 4, 64, 64).to(self.device)
            mse_inc = radio_delta ** 2 / len(v_np)
            mode_tag = "MNT-only" if mnt_only else "MNT+WBI"
            print(f"[FT] {mode_tag}: delta={radio_delta}, warmup={warmup_frac:.0%}, "
                  f"carrier={len(v_np)}, MSE_inc={mse_inc:.6f}")

        if use_wbi:
            wm_bias = torch.nn.Parameter(
                torch.zeros(1, 4, 64, 64, device=self.device, dtype=torch.float32)
            )

        dataset: Dataset = WatermarkedImageDataset(
            images=images,
            image_dir=image_dir,
            image_size=self.config.image_size,
            prompts=prompts or self.config.prompts,
        )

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

        use_feature_cache = _RUNTIME_FLAGS["cache_train_features"]
        if use_feature_cache:
            dataset = self._build_feature_cache(dataset, vae, tokenizer, text_encoder)

        _nw = 0 if sys.platform == "win32" else min(4, os.cpu_count() or 2)
        dataloader = DataLoader(
            dataset,
            batch_size=self.config.lora_batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=_nw,
            pin_memory=True,
            persistent_workers=_nw > 0,
        )

        if use_full_ft:
            unet = unet.float()
            unet.requires_grad_(True)
            if hasattr(unet, "enable_gradient_checkpointing"):
                unet.enable_gradient_checkpointing()
            ft_mode = "FullFT"
        else:
            lora_config = LoraConfig(
                r=self.config.lora_rank,
                lora_alpha=self.config.lora_alpha,
                target_modules=self.config.lora_target_modules,
                lora_dropout=0.0,
                bias="none",
            )
            unet = get_peft_model(unet, lora_config)
            ft_mode = f"LoRA(r={self.config.lora_rank})"

            if use_wbi and train_biases:
                n_extra = 0
                for name, param in unet.named_parameters():
                    if name.endswith('.bias') and not param.requires_grad:
                        param.data = param.data.float()
                        param.requires_grad = True
                        n_extra += param.numel()
                if n_extra > 0:
                    print(f"[FT] +{n_extra:,} trainable bias params (→ fp32)")

        trainable = sum(p.numel() for p in unet.parameters() if p.requires_grad)
        total = sum(p.numel() for p in unet.parameters())
        wbi_extra = wm_bias.numel() if wm_bias is not None else 0
        print(f"[FT] {ft_mode} | attn={attn_type} | "
              f"params={trainable + wbi_extra:,}/{total + wbi_extra:,} "
              f"({100*(trainable + wbi_extra)/(total + wbi_extra):.2f}%)"
              f"{f' | b_w={wbi_extra:,}' if wbi_extra else ''}")
        print(
            "[FT] Runtime | "
            f"deterministic={not _RUNTIME_FLAGS['allow_nondeterministic']} "
            f"| tf32={_RUNTIME_FLAGS['allow_tf32']} "
            f"| cache_train_features={use_feature_cache}"
        )

        all_params = [p for p in unet.parameters() if p.requires_grad]
        if wm_bias is not None:
            all_params.append(wm_bias)
        optimizer = torch.optim.AdamW(all_params, lr=self.config.lora_lr, weight_decay=1e-4)

        total_steps = self.config.lora_epochs * len(dataloader)
        warmup_steps = min(100, total_steps // 10)

        def lr_lambda(step):
            if step < warmup_steps:
                return float(step) / max(1, warmup_steps)
            progress = float(step - warmup_steps) / max(1, total_steps - warmup_steps)
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

        scheduler_lr = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        mixed_precision = _pick_mixed_precision(use_full_ft)
        accelerator = Accelerator(mixed_precision=mixed_precision)
        unet, optimizer, dataloader, scheduler_lr = accelerator.prepare(
            unet, optimizer, dataloader, scheduler_lr
        )
        train_device = accelerator.device
        if use_mnt:
            v_w = v_w.to(train_device)
        if wm_bias is not None:
            wm_bias = wm_bias.to(train_device)

        unet.train()
        global_step = 0
        n_epochs = self.config.lora_epochs
        wbi_warmup_epochs = max(1, int(warmup_frac * n_epochs))

        print(f"[FT] {n_epochs} ep, {len(dataloader)} steps/ep, "
              f"batch={self.config.lora_batch_size} | mp={mixed_precision}")

        for epoch in range(n_epochs):
            epoch_loss = 0.0
            epoch_loss_orig = 0.0
            n_batches = 0

            delta_now = 0.0
            if use_mnt:
                delta_now = radio_delta * min(1.0, (epoch + 1) / wbi_warmup_epochs)

            for batch in dataloader:
                if use_feature_cache:
                    latent_mean = batch["latent_mean"].to(train_device, dtype=vae.dtype, non_blocking=True)
                    latent_std = batch["latent_std"].to(train_device, dtype=vae.dtype, non_blocking=True)
                    latents = latent_mean + latent_std * torch.randn_like(latent_mean)
                    latents = latents * vae.config.scaling_factor
                    encoder_hidden = batch["encoder_hidden"].to(
                        train_device, dtype=unet.dtype, non_blocking=True
                    )
                else:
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

                if not use_feature_cache:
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
                    target = noise_f - delta_now * v_w
                    if wm_bias is not None:
                        loss = F.mse_loss(pred_f + wm_bias, target)
                    else:
                        loss = F.mse_loss(pred_f, target)
                else:
                    loss = F.mse_loss(pred_f, noise_f)

                accelerator.backward(loss)
                clip_params = [p for p in unet.parameters() if p.requires_grad]
                if wm_bias is not None:
                    clip_params.append(wm_bias)
                accelerator.clip_grad_norm_(clip_params, max_norm=1.0)
                optimizer.step()
                scheduler_lr.step()

                with torch.no_grad():
                    loss_orig = F.mse_loss(pred_f.detach(), noise_f).item()

                epoch_loss += loss.item()
                epoch_loss_orig += loss_orig
                n_batches += 1
                global_step += 1

            avg_loss = epoch_loss / max(n_batches, 1)
            avg_orig = epoch_loss_orig / max(n_batches, 1)
            lr_now = optimizer.param_groups[0]['lr']
            bias_norm = float(wm_bias.data.norm()) if wm_bias is not None else 0.0

            _log_path = os.path.join(self.config.output_dir, "training_log.json")
            _log: Dict[str, Any] = {}
            if os.path.exists(_log_path):
                try:
                    with open(_log_path, "r", encoding="utf-8") as f:
                        _log = json.load(f)
                except Exception:
                    pass
            _log.setdefault("epochs", []).append({
                "epoch": epoch + 1, "loss": float(avg_loss),
                "loss_orig": float(avg_orig), "delta": float(delta_now),
                "wm_bias_norm": bias_norm, "lr": float(lr_now), "step": global_step,
            })
            if accelerator.is_main_process:
                os.makedirs(self.config.output_dir, exist_ok=True)
                with open(_log_path, "w", encoding="utf-8") as f:
                    json.dump(_log, f, indent=2, ensure_ascii=False)

            if (epoch + 1) % max(1, n_epochs // 5) == 0 or epoch == 0:
                wbi_str = ""
                if use_mnt:
                    wbi_str = f"  MSE_orig={avg_orig:.6f}  delta={delta_now:.2f}"
                    if wm_bias is not None:
                        wbi_str += f"  |b_w|={bias_norm:.3f}"
                accelerator.print(
                    f"  Ep {epoch+1}/{n_epochs}  "
                    f"loss={avg_loss:.6f}{wbi_str}  lr={lr_now:.2e}"
                )

        out_dir = os.path.join(self.config.output_dir, "lora_weights")
        if accelerator.is_main_process:
            os.makedirs(out_dir, exist_ok=True)
        accelerator.wait_for_everyone()
        unet_to_save = accelerator.unwrap_model(unet)
        if accelerator.is_main_process:
            unet_to_save.save_pretrained(out_dir)
            if wm_bias is not None:
                torch.save(wm_bias.data.detach().cpu(), os.path.join(out_dir, "wm_bias.pt"))
            print(f"[FT] Weights saved to {out_dir}")

        pipe.unet = unet_to_save
        if wm_bias is not None:
            pipe._wm_bias = wm_bias.data.detach()
        return pipe

    def generate(
        self,
        pipe: Any,
        prompts: List[str],
        n_images: int = 100,
        save_dir: Optional[str] = None,
    ) -> List[Any]:
        wm_bias = getattr(pipe, '_wm_bias', None)
        if wm_bias is not None:
            return self._generate_watermarked(pipe, wm_bias, prompts, n_images, save_dir)
        return self._generate_standard(pipe, prompts, n_images, save_dir)

    @torch.no_grad()
    def _generate_standard(self, pipe, prompts, n_images, save_dir=None):
        """
        Same DDIM + CFG path as _generate_watermarked but without b_w.

        Calling pipe(...) directly can leave latents in float32 while the VAE
        expects fp16/bf16, causing:
          RuntimeError: Input type (float) and bias type (c10::Half) should be the same
        We always decode with latents.to(vae.dtype) like the watermarked path.
        """
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)

        unet = pipe.unet
        vae = pipe.vae
        tokenizer = pipe.tokenizer
        text_encoder = pipe.text_encoder
        scheduler = pipe.scheduler
        device = self.device
        guidance = self.config.guidance_scale
        n_steps = self.config.num_inference_steps
        gen_batch = min(max(8, self.config.lora_batch_size), n_images)

        unet.eval()

        uncond_tok = tokenizer(
            "", padding="max_length",
            max_length=tokenizer.model_max_length,
            truncation=True, return_tensors="pt",
        )
        uncond_emb = text_encoder(uncond_tok.input_ids.to(device))[0].detach()

        images = []
        print(f"[FT] Generating {n_images} images (DDIM standard, batch={gen_batch})...")

        for start in range(0, n_images, gen_batch):
            end = min(start + gen_batch, n_images)
            bs = end - start

            batch_prompts = [prompts[i % len(prompts)] for i in range(start, end)]
            tok_out = tokenizer(
                batch_prompts, padding="max_length",
                max_length=tokenizer.model_max_length,
                truncation=True, return_tensors="pt",
            )
            text_emb = text_encoder(tok_out.input_ids.to(device))[0].detach()
            uncond_batch = uncond_emb.expand(bs, -1, -1)
            prompt_embeds = torch.cat([uncond_batch, text_emb])

            latent_list = []
            for i in range(start, end):
                gen = torch.Generator(device="cpu").manual_seed(10000 + i)
                latent_list.append(torch.randn(1, 4, 64, 64, generator=gen, device="cpu"))
            latents = torch.cat(latent_list).to(device=device, dtype=unet.dtype)

            scheduler.set_timesteps(n_steps, device=device)
            latents = latents * getattr(scheduler, "init_noise_sigma", 1.0)

            for t in scheduler.timesteps:
                lat_in = torch.cat([latents, latents])
                lat_in = scheduler.scale_model_input(lat_in, t)

                noise_pred = unet(
                    lat_in.to(unet.dtype), t,
                    encoder_hidden_states=prompt_embeds.to(unet.dtype),
                ).sample

                n_unc, n_txt = noise_pred.chunk(2)
                eps_cfg = n_unc + guidance * (n_txt - n_unc)

                latents = scheduler.step(
                    eps_cfg.to(latents.dtype), t, latents
                ).prev_sample

            lat_dec = latents.to(vae.dtype) / vae.config.scaling_factor
            img_t = vae.decode(lat_dec).sample
            img_t = (img_t / 2 + 0.5).clamp(0, 1)

            for k in range(bs):
                img_np = (img_t[k].permute(1, 2, 0).cpu().float().numpy() * 255)
                img_pil = Image.fromarray(img_np.round().clip(0, 255).astype(np.uint8))
                images.append(img_pil)
                if save_dir:
                    img_pil.save(os.path.join(save_dir, f"gen_{start + k:05d}.png"))

            if end % 50 == 0 or end == n_images:
                print(f"  [{end}/{n_images}] generated")

        return images

    @torch.no_grad()
    def _generate_watermarked(self, pipe, wm_bias, prompts, n_images, save_dir=None):
        """Custom DDIM loop: adds b_w AFTER classifier-free guidance. Batched."""
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)

        unet = pipe.unet
        vae = pipe.vae
        tokenizer = pipe.tokenizer
        text_encoder = pipe.text_encoder
        scheduler = pipe.scheduler
        device = self.device
        guidance = self.config.guidance_scale
        n_steps = self.config.num_inference_steps
        gen_batch = min(max(8, self.config.lora_batch_size), n_images)

        unet.eval()
        wm_b = wm_bias.to(device)

        uncond_tok = tokenizer(
            "", padding="max_length",
            max_length=tokenizer.model_max_length,
            truncation=True, return_tensors="pt",
        )
        uncond_emb = text_encoder(uncond_tok.input_ids.to(device))[0].detach()

        images = []
        print(f"[FT] Generating {n_images} images (DDIM + b_w, batch={gen_batch})...")

        for start in range(0, n_images, gen_batch):
            end = min(start + gen_batch, n_images)
            bs = end - start

            batch_prompts = [prompts[i % len(prompts)] for i in range(start, end)]
            tok_out = tokenizer(
                batch_prompts, padding="max_length",
                max_length=tokenizer.model_max_length,
                truncation=True, return_tensors="pt",
            )
            text_emb = text_encoder(tok_out.input_ids.to(device))[0].detach()
            uncond_batch = uncond_emb.expand(bs, -1, -1)
            prompt_embeds = torch.cat([uncond_batch, text_emb])

            latent_list = []
            for i in range(start, end):
                gen = torch.Generator(device="cpu").manual_seed(10000 + i)
                latent_list.append(torch.randn(1, 4, 64, 64, generator=gen, device="cpu"))
            latents = torch.cat(latent_list).to(device=device, dtype=unet.dtype)

            scheduler.set_timesteps(n_steps, device=device)
            latents = latents * getattr(scheduler, "init_noise_sigma", 1.0)

            for t in scheduler.timesteps:
                lat_in = torch.cat([latents, latents])
                lat_in = scheduler.scale_model_input(lat_in, t)

                noise_pred = unet(
                    lat_in.to(unet.dtype), t,
                    encoder_hidden_states=prompt_embeds.to(unet.dtype),
                ).sample

                n_unc, n_txt = noise_pred.chunk(2)
                eps_cfg = n_unc + guidance * (n_txt - n_unc)
                eps_cfg = eps_cfg.float() + wm_b.float()

                latents = scheduler.step(
                    eps_cfg.to(latents.dtype), t, latents
                ).prev_sample

            lat_dec = latents.to(vae.dtype) / vae.config.scaling_factor
            img_t = vae.decode(lat_dec).sample
            img_t = (img_t / 2 + 0.5).clamp(0, 1)

            for k in range(bs):
                img_np = (img_t[k].permute(1, 2, 0).cpu().float().numpy() * 255)
                img_pil = Image.fromarray(img_np.round().clip(0, 255).astype(np.uint8))
                images.append(img_pil)
                if save_dir:
                    img_pil.save(os.path.join(save_dir, f"gen_{start + k:05d}.png"))

            if end % 50 == 0 or end == n_images:
                print(f"  [{end}/{n_images}] generated")

        return images
