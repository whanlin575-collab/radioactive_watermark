"""
语义放射性注入器 (Semantic Radioactive Injector)
=================================================

核心：在 VAE 潜空间中沿载波方向 v_w 施加结构化偏置，
制造"放射性训练数据"。下游 LoRA/DreamBooth 微调后，
模型输出在 v_w 方向上保留统计偏移 → Welch t-test 检测。

═══════════════════════════════════════════════
 理论基础（全部可手推，基于已发表定理）
═══════════════════════════════════════════════

Step 1 — VAE 潜空间偏置注入
  对干净图像 x:
    z = Enc(x)                          (VAE 编码到潜空间)
    z_w = z + β · v_w / s_f             (沿载波方向添加偏置)
    x_w = Dec(z_w)                      (解码回像素空间)

  其中 v_w 为用户密钥确定的单位载波 (‖v_w‖=1, d=C·H·W)，
  β 为 scaled latent space 中的偏置强度。

  关键性质：VAE Enc 的 Lipschitz 连续性保证
    ‖Enc(x_w) - Enc(x)‖ ≈ β · ‖v_w‖ / s_f
  即偏置方向在 VAE encode-decode 循环中高度保真。

Step 2 — 偏置被 LoRA 训练吸收 (Sablayrolles Theorem 1 推广)
  来源: Sablayrolles et al. ICML 2020, Theorem 1

  LoRA 在 N 张水印训练图像上训练 T 步后，
  去噪网络学到的分布 p_θ(x) 在 v_w 方向上保留偏移:
    E[⟨Enc(x_gen) - μ_clean, v_w⟩] = Ω(η · T · N · β)

Step 3 — Welch t-test 检测
  来源: Welch (1947); 对标 Meintz/Dubinski ICML 2026

    H₀: μ_B ≤ μ_C  (模型未训练于水印数据)
    H₁: μ_B > μ_C
    t = (ℓ̄_B - ℓ̄_C) / √(s²_B/n_B + s²_C/n_C)

Step 4 — 多用户正交性 (Johnson-Lindenstrauss)
  d = 16384 时, 不同用户载波近似正交:
    |⟨v_i, v_j⟩| ~ N(0, 1/d) ≈ 0.008

═══════════════════════════════════════════════
 与现有方法的本质区别
═══════════════════════════════════════════════

  Tree-Ring / RingID:     嵌在 x_T → VAE encode 擦除 → 内容级，无放射性
  Gaussian Shading:       嵌在 x_T 分布映射   → 内容级，无放射性
  Stable Signature:       修改 VAE 解码器      → 内容级
  *** 本方法 ***:          VAE latent 偏置 → 训练数据携带方向信号 → 模型级放射性

参考文献:
  [1] Sablayrolles et al. "Radioactive data." ICML 2020.
  [2] Meintz, Dubinski et al. "Radioactive Watermarks." ICML 2026.
  [3] Li, Zhang, Qu. "Shallow Diffuse." arXiv 2410.21088, 2024.
  [4] Welch. "The generalization of Student's problem." Biometrika 1947.
"""
from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch


class SemanticRadioactiveInjector:
    """
    语义放射性注入器 — VAE 潜空间直接偏置注入。

    放射性训练数据制造:
      x_w = VAE.decode(VAE.encode(x) + β·v_w / scaling_factor)

    检测:
      score = ⟨VAE.encode(x_gen)·sf - μ_clean, v_w⟩
      Welch t-test → p-value

    Args:
        beta: 偏置强度 β (scaled latent space 中的偏置范数)
        t_star_ratio: (保留兼容, 新方法不使用)
        key_seed: 载波密钥种子
    """

    def __init__(
        self,
        beta: float = 10.0,
        t_star_ratio: float = 0.3,
        key_seed: int = 2025,
    ):
        self.beta = beta
        self.t_star_ratio = t_star_ratio
        self.key_seed = key_seed
        self._carrier_cache: Dict[Tuple, torch.Tensor] = {}

    def _user_seed(self, user_id: int) -> int:
        data = f"lsr_carrier_{self.key_seed}_{user_id}".encode()
        return int(hashlib.sha256(data).hexdigest()[:8], 16) % (2 ** 31)

    def generate_carrier(
        self,
        user_id: int,
        latent_shape: Tuple[int, ...],
    ) -> torch.Tensor:
        """
        生成用户专属载波 v_w ∈ R^{C×H×W}, ‖v_w‖₂ = 1。

        确定性：同一 user_id + shape → 同一 v_w。
        近正交性：d = C·H·W >> N_users 时, |cos(v_i, v_j)| ~ N(0, 1/d)
          (Johnson-Lindenstrauss 1984)
        """
        cache_key = (user_id, tuple(latent_shape))
        if cache_key in self._carrier_cache:
            return self._carrier_cache[cache_key]

        seed = self._user_seed(user_id)
        rng = np.random.RandomState(seed)
        C, H, W = latent_shape
        v = rng.randn(C * H * W).astype(np.float32)
        v = v / (np.linalg.norm(v) + 1e-12)
        v_tensor = torch.from_numpy(v).reshape(1, C, H, W)
        self._carrier_cache[cache_key] = v_tensor
        return v_tensor

    def get_t_star_step(self, num_inference_steps: int) -> int:
        """计算 t* 对应的 DDIM 步骤索引。"""
        return max(1, int(num_inference_steps * (1.0 - self.t_star_ratio)))

    @torch.no_grad()
    def watermark_images(
        self,
        vae: Any,
        images: List[Any],
        user_id: int,
        beta: Optional[float] = None,
        device: str = "cuda",
        batch_size: int = 16,
        residual_preserve: bool = True,
    ) -> List[Any]:
        """
        核心方法: 在 VAE 潜空间直接注入放射性偏置。

        对标 Sablayrolles ICML 2020 的放射性数据制造范式:
          z = VAE.encode(x).mean              (编码到潜空间)
          z_w = z + (β / scaling_factor) · v_w  (沿载波方向偏置)
          x_w = x + [VAE.decode(z_w) - VAE.decode(z)]
                (默认残差保真注入；避免 VAE 重建误差替代原图)

        在 scaled latent space 中, 水印图像的期望投影增量为 β:
          E[⟨z_w·sf - μ, v_w⟩] - E[⟨z·sf - μ, v_w⟩] = β

        Args:
            vae: SD pipeline 的 VAE
            images: PIL Image 列表 (干净图像)
            user_id: 用户 ID (确定载波方向)
            beta: 偏置强度 (None 则用 self.beta)
            device: 计算设备
            batch_size: VAE 处理批次大小

        Returns:
            水印图像列表 (PIL Image)
        """
        from PIL import Image as PILImage

        _beta = beta if beta is not None else self.beta
        sf = vae.config.scaling_factor

        first_img = images[0]
        if hasattr(first_img, 'size'):
            w_img, h_img = first_img.size
        else:
            h_img, w_img = first_img.shape[:2]
        latent_shape = (4, h_img // 8, w_img // 8)

        v_w = self.generate_carrier(user_id, latent_shape)
        v_w_dev = v_w.to(device=device, dtype=vae.dtype)

        watermarked = []
        for start in range(0, len(images), batch_size):
            end = min(start + batch_size, len(images))
            batch = images[start:end]

            tensors = []
            for img in batch:
                if isinstance(img, PILImage.Image):
                    arr = np.array(img.convert("RGB")).astype(np.float32) / 255.0
                else:
                    arr = np.asarray(img).astype(np.float32)
                    if arr.max() > 1.5:
                        arr = arr / 255.0
                tensors.append(torch.from_numpy(arr).permute(2, 0, 1))

            x = torch.stack(tensors).to(device=device, dtype=vae.dtype) * 2.0 - 1.0

            z = vae.encode(x).latent_dist.mean
            z_w = z + (_beta / sf) * v_w_dev

            x_w_raw = vae.decode(z_w).sample.clamp(-1, 1)
            if residual_preserve:
                x_rec = vae.decode(z).sample.clamp(-1, 1)
                x_w = (x + (x_w_raw - x_rec)).clamp(-1, 1)
            else:
                x_w = x_w_raw

            for i in range(x_w.shape[0]):
                arr = (x_w[i].permute(1, 2, 0).cpu().float().numpy() + 1) / 2 * 255
                watermarked.append(PILImage.fromarray(arr.clip(0, 255).astype(np.uint8)))

        return watermarked

    @torch.no_grad()
    def watermark_images_with_carrier(
        self,
        vae: Any,
        images: List[Any],
        carrier_flat: np.ndarray,
        beta: Optional[float] = None,
        device: str = "cuda",
        batch_size: int = 16,
        residual_preserve: bool = True,
    ) -> List[Any]:
        """
        用外部载波（如谱最优载波）水印图像。

        与 watermark_images 相同流程，但载波来自
        SpectralCarrierOptimizer 而非随机生成。
        """
        from PIL import Image as PILImage

        _beta = beta if beta is not None else self.beta
        sf = vae.config.scaling_factor

        v_np = np.asarray(carrier_flat, dtype=np.float32).flatten()
        v_np = v_np / (np.linalg.norm(v_np) + 1e-12)
        v_w_dev = torch.from_numpy(v_np).reshape(1, 4, 64, 64).to(device=device, dtype=vae.dtype)

        watermarked = []
        for start in range(0, len(images), batch_size):
            end = min(start + batch_size, len(images))
            batch = images[start:end]

            tensors = []
            for img in batch:
                if isinstance(img, PILImage.Image):
                    arr = np.array(img.convert("RGB")).astype(np.float32) / 255.0
                else:
                    arr = np.asarray(img).astype(np.float32)
                    if arr.max() > 1.5:
                        arr = arr / 255.0
                tensors.append(torch.from_numpy(arr).permute(2, 0, 1))

            x = torch.stack(tensors).to(device=device, dtype=vae.dtype) * 2.0 - 1.0

            z = vae.encode(x).latent_dist.mean
            z_w = z + (_beta / sf) * v_w_dev

            x_w_raw = vae.decode(z_w).sample.clamp(-1, 1)
            if residual_preserve:
                x_rec = vae.decode(z).sample.clamp(-1, 1)
                x_w = (x + (x_w_raw - x_rec)).clamp(-1, 1)
            else:
                x_w = x_w_raw

            for i in range(x_w.shape[0]):
                arr_out = (x_w[i].permute(1, 2, 0).cpu().float().numpy() + 1) / 2 * 255
                watermarked.append(PILImage.fromarray(arr_out.clip(0, 255).astype(np.uint8)))

        return watermarked

    @torch.no_grad()
    def sample_with_injection(
        self,
        pipe: Any,
        prompt: str,
        user_id: int,
        num_inference_steps: int = 50,
        guidance_scale: float = 7.5,
        seed: Optional[int] = None,
        height: int = 512,
        width: int = 512,
        beta: Optional[float] = None,
    ) -> Tuple[Any, Dict[str, Any]]:
        """
        带语义放射性注入的 DDIM 采样。

        流程:
          1. x_T → DDIM → x_{t*}  (正常去噪到 t*)
          2. 计算 x̂₀ = PMP(x_{t*})
          3. x̂₀^W = x̂₀ + β·v_w   (range-space 注入)
          4. 用 x̂₀^W 重建 x_{t*-1}, 继续 DDIM → x₀
          5. VAE decode → image
        """
        _beta = beta if beta is not None else self.beta
        device = pipe.unet.device
        dtype = next(pipe.unet.parameters()).dtype

        vae_scale = getattr(pipe, "vae_scale_factor", 8)
        lh, lw = height // vae_scale, width // vae_scale
        in_ch = getattr(pipe.unet.config, "in_channels", 4)
        latent_shape = (in_ch, lh, lw)

        v_w = self.generate_carrier(user_id, latent_shape)

        tok_out = pipe.tokenizer(
            prompt, padding="max_length",
            max_length=pipe.tokenizer.model_max_length,
            truncation=True, return_tensors="pt",
        )
        prompt_embeds = pipe.text_encoder(tok_out.input_ids.to(device))[0]

        do_cfg = guidance_scale > 1.0
        if do_cfg:
            uncond_tok = pipe.tokenizer(
                "", padding="max_length",
                max_length=pipe.tokenizer.model_max_length,
                truncation=True, return_tensors="pt",
            )
            uncond_embeds = pipe.text_encoder(uncond_tok.input_ids.to(device))[0]
            prompt_embeds = torch.cat([uncond_embeds, prompt_embeds])

        gen = torch.Generator(device="cpu")
        if seed is not None:
            gen.manual_seed(seed)
        else:
            gen.manual_seed(torch.randint(0, 2 ** 31, (1,)).item())

        latents = torch.randn(
            (1, in_ch, lh, lw), generator=gen, device="cpu", dtype=torch.float32,
        ).to(device=device, dtype=dtype)

        pipe.scheduler.set_timesteps(num_inference_steps, device=device)
        timesteps = pipe.scheduler.timesteps
        init_sigma = getattr(pipe.scheduler, "init_noise_sigma", 1.0)
        latents = latents * init_sigma

        t_star_step = self.get_t_star_step(num_inference_steps)
        injected = False

        for step_idx, t in enumerate(timesteps):
            lat_in = torch.cat([latents] * 2) if do_cfg else latents
            lat_in = pipe.scheduler.scale_model_input(lat_in, t)

            noise_pred = pipe.unet(
                lat_in.to(dtype), t,
                encoder_hidden_states=prompt_embeds.to(dtype),
            ).sample

            if do_cfg:
                n_unc, n_txt = noise_pred.chunk(2)
                noise_pred = n_unc + guidance_scale * (n_txt - n_unc)

            if step_idx == t_star_step and not injected:
                latents = self._inject_at_step(
                    latents, noise_pred, t, pipe.scheduler,
                    v_w, _beta, device, dtype,
                )
                injected = True
            else:
                latents = pipe.scheduler.step(
                    noise_pred, t, latents
                ).prev_sample

        scale_f = pipe.vae.config.scaling_factor
        lat_dec = latents.to(pipe.vae.dtype) / scale_f
        image = pipe.vae.decode(lat_dec).sample
        image = (image / 2 + 0.5).clamp(0, 1)
        img_np = image.cpu().permute(0, 2, 3, 1).float().numpy()
        img_np = (img_np * 255).round().astype(np.uint8)

        from PIL import Image as PILImage
        pil_image = PILImage.fromarray(img_np[0])

        metadata = {
            "user_id": user_id,
            "beta": _beta,
            "t_star_ratio": self.t_star_ratio,
            "t_star_step": t_star_step,
            "num_inference_steps": num_inference_steps,
            "injected": injected,
        }
        return pil_image, metadata

    def _inject_at_step(
        self,
        latents: torch.Tensor,
        noise_pred: torch.Tensor,
        t: torch.Tensor,
        scheduler: Any,
        v_w: torch.Tensor,
        beta: float,
        device: str,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """
        在 t* 步执行 range-space 注入。

        标准 DDIM:
          x̂₀ = (x_t - √(1-ᾱ_t)·ε_θ) / √ᾱ_t
          x_{t-1} = √ᾱ_{t-1}·x̂₀ + √(1-ᾱ_{t-1})·ε_θ

        注入:
          x̂₀^W = x̂₀ + β·v_w
          x_{t-1}^W = √ᾱ_{t-1}·x̂₀^W + √(1-ᾱ_{t-1})·ε_θ
                    = x_{t-1}^{clean} + √ᾱ_{t-1}·β·v_w
        """
        t_val = t.item() if isinstance(t, torch.Tensor) else int(t)

        step_ratio = scheduler.config.num_train_timesteps // scheduler.num_inference_steps
        prev_t = t_val - step_ratio

        alpha_t = float(scheduler.alphas_cumprod[t_val])
        alpha_prev = (
            float(scheduler.alphas_cumprod[prev_t])
            if prev_t >= 0
            else float(scheduler.final_alpha_cumprod)
        )

        sqrt_alpha_t = alpha_t ** 0.5
        sqrt_1m_alpha_t = (1.0 - alpha_t) ** 0.5
        sqrt_alpha_prev = alpha_prev ** 0.5
        sqrt_1m_alpha_prev = (1.0 - alpha_prev) ** 0.5

        sample_f = latents.float()
        noise_f = noise_pred.float()

        pred_x0 = (sample_f - sqrt_1m_alpha_t * noise_f) / max(sqrt_alpha_t, 1e-8)
        pred_x0 = pred_x0.clamp(-20.0, 20.0)

        v_w_dev = v_w.to(device=device, dtype=torch.float32)
        pred_x0_w = pred_x0 + beta * v_w_dev

        pred_eps = noise_f

        prev_sample = sqrt_alpha_prev * pred_x0_w + sqrt_1m_alpha_prev * pred_eps
        return prev_sample.to(dtype)

    @torch.no_grad()
    def generate_clean(
        self,
        pipe: Any,
        prompt: str,
        num_inference_steps: int = 50,
        guidance_scale: float = 7.5,
        seed: Optional[int] = None,
    ) -> Any:
        """生成无水印的干净图像（用于对比/检测基线）。"""
        if seed is not None:
            gen = torch.Generator(device="cpu").manual_seed(seed)
        else:
            gen = None
        result = pipe(
            prompt,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=gen,
        )
        return result.images[0]

    def verify_carrier_orthogonality(
        self,
        user_ids: List[int],
        latent_shape: Tuple[int, ...],
    ) -> Dict[str, Any]:
        """
        验证多用户载波的近正交性。

        理论预期 (JL 1984): d = C·H·W 时, |cos(v_i, v_j)| ~ N(0, 1/d)
        """
        carriers = []
        for uid in user_ids:
            v = self.generate_carrier(uid, latent_shape)
            carriers.append(v.flatten().numpy())

        carriers_np = np.stack(carriers)
        norms = np.linalg.norm(carriers_np, axis=1, keepdims=True)
        normed = carriers_np / (norms + 1e-12)
        cos_mat = normed @ normed.T

        n = len(user_ids)
        off_diag = []
        for i in range(n):
            for j in range(i + 1, n):
                off_diag.append(abs(cos_mat[i, j]))

        d = int(np.prod(latent_shape))
        return {
            "n_users": n,
            "carrier_dim": d,
            "max_cos": float(max(off_diag)) if off_diag else 0.0,
            "mean_cos": float(np.mean(off_diag)) if off_diag else 0.0,
            "expected_std": 1.0 / np.sqrt(d),
            "orthogonality_ok": (max(off_diag) < 5.0 / np.sqrt(d)) if off_diag else True,
        }
