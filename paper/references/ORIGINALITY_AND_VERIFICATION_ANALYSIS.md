# 放射性水印方法原创性与所有权验证分析

## 一、你的方法核心定位

**核心机制**：在 LDM 的 **z-space（latent space）** 中，通过 **训练时正则化** 注入水印，载波方向由 **时间加权梯度协方差** 的谱分析得到。

**与现有工作的本质区别**：

| 维度 | 你的方法 | HMark | Meintz/WIAR | NoisePrints |
|-----|---------|-------|-------------|-------------|
| 目标模型 | **LDM** | DDPM (pixel-space) | IAR / LDM(失败) | LDM |
| 注入空间 | **z-space** | h-space | token / 生成时 | 种子 (生成时) |
| 注入时机 | **训练时** | 训练前嵌入 | 生成时 / 训练时 | 生成时 |
| 理论支撑 | **有** (SNR、梯度协方差、保留预测) | 直觉 (distribution shift) | 无 | 无 |
| 适用场景 | **训练数据版权** | 训练数据版权 | IAR 训练数据 / LDM 失败 | 生成内容版权 |

---

## 二、文献缺口与你的填补

### 2.1 Meintz 等 (ICLR 2026) 的结论

- **结论**：所有现有 LDM 水印（Recipe、Stable Signature、PRC、Tree-Ring）在 LDM→LDM 微调后 **完全失效**（TPR≈1%）。
- **原因**：VAE 编码 + latent noising-denoising 过程会擦除水印。
- **局限**：未提出新方法，未给出理论解释。

**你的填补**：  
- 在 LDM 的 **z-space（VAE latent）** 中，通过 **训练时正则化** 显式注入水印，使水印在训练目标中被吸收，而不是依赖事后嵌入。  
- 提供理论：时间加权梯度协方差、SNR 权重、低-t  regime 选择。

### 2.2 HMark (NeurIPS 2025) 的局限

- **实验**：DDPM（CelebA-HQ pixel-space），**不是 LDM**。
- **论文明确承认**：  
  > "finetuning algorithms with latent-space diffusion process such as LDMs may require additional training"

- **验证**：仅 LoRA，未系统验证 FullFT、不同 rank 等。
- **理论**：基于 distribution shift 的直觉，未给出可预测的保留/衰减公式。

**你的填补**：  
- **LDM 原生**：直接在 z-space 上操作，与 LDM 训练流程一致。  
- **跨算子**：系统评估 LoRA r4/r16/r64、FullFT 等。  
- **可预测性**：`retention_prediction()`、`compute_halflife()` 等。

### 2.3 NoisePrints (ICLR 2026)

- **机制**：种子式水印，依赖生成时的随机种子。
- **适用**：生成内容版权、ZK 证明。
- **局限**：**不适用于训练数据版权**；若训练数据被用于训练，种子信息不可控。

**你的填补**：  
- 面向 **训练数据版权**：在训练前嵌入水印，训练后仍能从生成图像中检测。

### 2.4 BitMark / 其他

- BitMark：自回归模型，不适用于 LDM。
- DistSeal：蒸馏式，放射性未验证。
- zkWM：非放射性水印。

---

## 三、你的原创性

### 3.1 理论贡献

1. **时间加权梯度协方差**  
   - `w(t) = alpha_bar_t / (1 - alpha_bar_t)` 来自 forward process SNR。  
   - 载波 v* 为 G_w 的 top eigenvector，而非随机方向。

2. **低-t regime**  
   - 在 t ∈ [20, 500] 采样，信号更强。

3. **保留预测**  
   - `Retain(v) = v^T G_w v / tr(G_w)`，可预测 LoRA 保留程度。

4. **衰减链**  
   - `compute_halflife()` 拟合半衰期，用于多步传递的衰减分析。

5. **正则化均衡**  
   - `delta_x0 = (lambda/2) * v_w`（与 t 无关），在 finetune.py 中有推导。

### 3.2 技术贡献

1. **谱载波**：从梯度协方差推导载波，而非随机或启发式。
2. **多载波**：deflated power iteration + Fisher 组合检验。
3. **跨算子**：LoRA、FullFT 的系统评估框架。
4. **LDM 原生**：直接在 z-space 上操作，与 Meintz 指出的 LDM 难点一致。

### 3.3 与 HMark 的差异

| 维度 | HMark | 你的方法 |
|-----|-------|----------|
| 模型 | DDPM (pixel-space) | LDM |
| 空间 | h-space (UNet bottleneck) | z-space (VAE latent) |
| 注入 | 训练 encoder-decoder 嵌入 | 训练时正则化 |
| 检测 | 像素空间 CNN 解码器 | VAE encode → 投影 → Welch t-test |
| 理论 | 直觉 | 梯度协方差、SNR、保留预测 |

---

## 四、所有权验证方式

### 4.1 验证对象

- **验证对象**：生成图像（黑盒）。
- **威胁模型**：与 HMark 一致：  
  > "The dataset owner is assumed to have closed-box (API query only) access to the suspect model, allowing them to obtain generated samples but not to inspect the model's internal parameters."

### 4.2 验证流程

```
1. 数据所有者拥有：
   - 检测密钥：载波 v_w（由 spectral_carrier 计算）
   - 干净基线：μ_clean（干净模型生成图像的 latent 均值）

2. 验证步骤：
   a) 从可疑模型 API 获取 N 张生成图像
   b) 用 VAE 编码：z = VAE.encode(x)
   c) 计算分数：T(x) = ⟨z - μ_clean, v_w⟩
   d) 与干净模型生成的图像分数做 Welch t-test
   e) 若 p < 0.01 → 判定为放射性（水印存在）

3. 输出指标
   - p-value
   - t-statistic
   - AUC
   - TPR@FPR=1%, 5%, 10%
```

### 4.3 与其他方法的对比

| 方法 | 验证所需信息 | 验证对象 | 统计检验 |
|-----|-------------|----------|----------|
| Sablayrolles (ICML 2020) | 检测密钥 | 分类器权重 / 决策分数 | p-value |
| HMark | 检测器 D_φ | 生成图像 | Acc, AUC |
| 你的方法 | v_w, μ_clean | 生成图像 | Welch t-test, p-value, AUC |
| NoisePrints | 种子 | 生成图像 | ZK 证明 |

### 4.4 法律/证据层面

- **p-value**：可作为统计证据（如 p < 0.01 → 拒绝“未使用水印数据”的零假设）。
- **AUC**：可量化区分能力。
- **TPR@FPR**：可控制误报率。

---

## 五、结论与建议

### 5.1 原创性

1. **LDM 放射性水印**：在 Meintz 证明现有方法失效后，提供 LDM 原生、可训练、可预测的放射性水印方案。
2. **理论支撑**：时间加权梯度协方差、SNR、保留预测、半衰期，是现有方法中少有的理论推导。
3. **跨算子**：系统评估 LoRA r4/r16/r64、FullFT，与 HMark 的单一 LoRA 设置形成对比。

### 5.2 建议

1. **实验**：完成 P3 的 FullFT 实验（含 gradient checkpointing），给出 LDM 上的 LoRA 与 FullFT 的完整结果。
2. **对比**：与 HMark 在 LDM 上的表现做对比（若 HMark 有 LDM 实现）。
3. **写作**：强调「LDM 原生」「理论可预测」「跨算子」三点，与 Meintz、HMark、NoisePrints 明确区分。

### 5.3 v2 算法升级：Modified Noise Target (MNT)

v1 的 L_radio 正则化在实验中失败：lambda=0.01 信号不可检测（AUC≈0.5），
lambda=0.1 导致 MSE 从 0.18 爆涨到 2.13。

v2 采用 **Modified Noise Target (MNT)**：
```
eps_target = eps - δ · v_w     (修改后的噪声预测目标)
L = ||eps_pred - eps_target||²  (单一 MSE 损失)
```

**MSE 增量精确可控**：MSE_increase = δ²/D = δ²/16384
- δ=5:  MSE 增量 = 0.0015 (< 1% 基线)
- δ=10: MSE 增量 = 0.006 (3.3%)
- δ=20: MSE 增量 = 0.024 (13%)

**理论推导**（审稿人可手推）：
1. 模型收敛后：eps_θ(z_t, t) ≈ eps - δ·v_w
2. DDIM 步更新线性于 eps_pred（Song et al., ICLR 2021, eq.12）
3. 因此 eps_pred 中的常数偏置 -δ·v_w 产生可计算的 z_0 偏移
4. Welch t-test 检测此偏移

### 5.4 风险与局限

- 若 LoRA 容量不足（rank 太低），模型可能无法完全学习 MNT 偏置。
- FullFT 内存需求高，需梯度检查点（已实现）。
- 与 HMark 的 LDM 对比仍需实验验证。

---

## 参考文献

* [1] Sablayrolles et al. "Radioactive data: tracing through training." ICML 2020.
* [2] Meintz, Dubinski et al. "Radioactive Watermarks in Diffusion and Autoregressive Image Generative Models." ICLR 2026.
* [3] HMark. "Radioactive Multi-Bit Semantic-Latent Watermarking for Diffusion Models." NeurIPS 2025.
* [4] NoisePrints. "Distortion-Free Watermarks for Authorship in Private Diffusion Models." ICLR 2026.
* [5] Ho et al. "DDPM." NeurIPS 2020.
* [6] Jang et al. "LoRA in NTK Regime." ICML 2024 Oral.
