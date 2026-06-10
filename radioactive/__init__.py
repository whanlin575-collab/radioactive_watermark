"""
LSR — Latent Semantic Radioactivity
====================================

首个在潜扩散模型（LDM）中实现强放射性水印的理论驱动框架。

核心思想：
  现有水印方法（Tree-Ring, Stable Signature 等）在 LDM 微调后丧失放射性，
  因为 VAE autoencoder 过滤高频细节（Dubiński et al., ICLR 2026）。
  LSR 在 DDIM 采样中间步 t* 对预测 x̂₀ 施加范围空间（range-space）偏置：
    x̂₀_w = x̂₀ + β · v_w
  该偏置落在去噪器 Jacobian 的主子空间中，因而：
  (1) 视觉不可见（β 控制强度）
  (2) LoRA 微调时被学习（range-space 方向梯度非零）
  (3) 多代传递衰减可预测

理论链（审稿人可手推）：
  定理 1  Jacobian 低秩性（Shallow Diffuse, ICML 2025）→ range/null 分解
  定理 2  Range-space 注入不变性 → LoRA 微调保留偏置方向
  定理 3  Welch t-test 检测保证 → Neyman-Pearson 框架下 FPR/TPR 控制
  定理 4  多用户正交性 → 高维空间随机载波近正交

参考文献：
  [1] Sablayrolles et al. "Radioactive data: tracing through training." ICML 2020.
  [2] Dubiński et al. "Are Watermarks For Diffusion Models Radioactive?" ICLR 2026.
  [3] Meintz et al. "Radioactive Watermarks for LDMs." ICML 2026.
  [4] Yu et al. "Shallow Diffuse." ICML 2025.
  [5] Hu et al. "LoRA: Low-Rank Adaptation." ICLR 2022.
"""

from .config import RadioactiveConfig

__all__ = ["RadioactiveConfig"]
__version__ = "3.0.0"
