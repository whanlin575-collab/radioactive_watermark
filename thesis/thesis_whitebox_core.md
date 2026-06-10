
# 面向潜扩散模型的训练数据溯源框架

## 摘要

本文研究潜扩散模型微调场景下的训练数据溯源问题：给定一个只能黑盒查询的可疑模型，审计方是否能够判断该模型是否使用过某一批带有私钥水印的训练图像。与 Tree-Ring、StableSignature 等生成图水印不同，本文追踪的不是某张图像是否由某个模型生成，而是某个模型是否在训练阶段吸收过特定数据集。这个问题的信道更长：水印图像先经过 VAE 编码，再被 LoRA 微调吸收，随后通过扩散采样和 VAE 解码体现在生成分布中。因此，审计方不能恢复原图或明文比特，只能检测模型生成 latent 在私钥载体方向上的统计偏移。

本文提出 Residual LSR 框架：在潜空间中构造私钥载体，将水印以残差形式写入训练图像；在 LoRA 微调时引入修正噪声目标和显式偏置 b_w，使水印信号更稳定地被模型吸收；审计时对可疑模型生成图像进行 latent 投影打分，并基于高斯二点检测给出审计预算的必要下界。白盒审计显示，本文最终能站住的理论姿态是“条件性必要下界 + 经验校准 transfer law”：Theorem 1 在 Gaussian iid score 假设下严格成立；A6 高斯性与 A7 within-cell independence 均有实验支持；从水印率 rho 到 SNR 的完整闭式传递机制仍是 open problem，需要作为 future work。

实验上，完整水印率下三个数据集均能稳定检测；rank 8–256 的 LoRA rank ablation 显示 b_w 与载体 alignment 基本不变；v_erasure 证明私钥 v 是安全性核心；sampler swap 说明 deterministic samplers 稳定，而 stochastic sampler 会稀释信号。低水印率边界实验显示，经验可行域不是单一幂律，而是三段 operating regimes：n_wm < 5 时接近 impossible；5 <= n_wm < 100 为 transition zone；n_wm >= 100 在当前协议下更可靠。这里的 5 和 100 不是类似临界雷诺数的公认相变常数，而是当前 SD1.x-LoRA 协议下的经验参考线，需要通过过渡区加密、occupancy collapse 和 query-budget 曲线继续校准。本文不声称闭式充分理论、不声称 universal scaling、不声称 all-LDM 验证，而是给出边界清楚、数据充分、可复现的训练数据溯源白盒框架。

关键词：潜扩散模型；训练数据溯源；放射性水印；LoRA 微调；黑盒审计；统计检测；版权保护

## 1 问题背景

潜扩散模型已经成为文本到图像生成的主流技术。Stable Diffusion 系列开源后，下游用户可以用少量领域图像和 LoRA 微调快速得到定制模型。这种低成本微调模式让模型开发变得容易，也让训练数据来源难以审计。数据提供方通常无法直接看到下游训练过程，只能看到一个可疑模型及其生成结果。若该模型使用了受保护图像进行微调，传统的文件水印、访问日志或像素级相似性证据都难以构成稳定证明。

图像级扩散水印方法主要回答“某张图是否由某模型生成”，例如把模板写入初始噪声或输出图像中。训练数据溯源要回答的问题不同：某个下游模型是否使用了我的训练数据。训练过程是多对一压缩，原图不会以可逆形式保存在参数中。LoRA 微调进一步把信息压缩到低秩参数子空间。因此，本文将训练数据溯源看成一个统计信道：水印信号先被训练过程吸收，再在生成分布中表现为统计偏移。

本文的核心思想是沿放射性数据追踪路线，把不可感知的私钥载体注入训练图像，使下游模型在微调中吸收该载体方向的偏移。审计阶段不需要访问训练集，也不需要白盒读取模型参数，只需要黑盒生成若干张图像，编码回 latent，计算在私钥方向上的投影分数。若该分数分布显著偏离 clean null，则说明模型吸收过水印数据。

## 2 威胁模型与审计协议

审计方拥有私钥载体 v、原始授权数据 D*、基础模型 M0，以及 clean null 的估计。攻击者从授权数据中偷取一部分水印图像，并混入干净图像做 LoRA 微调。审计方只能黑盒查询可疑模型，不能访问其权重或训练日志。本文主线限定攻击者使用 Stable Diffusion v1-5 类底座、LoRA rank 不超过 256、deterministic sampler，并且不知道私钥载体 v。

该威胁模型有明确边界。若攻击者知道 v，则可以直接从 latent 中减去 v 方向投影，实验中 known-v erasure 使 AUC 从 0.9988 降到 0.0012，说明私钥 v 是必要条件。若攻击者使用 full fine-tuning、DiffPure 潜空间净化、SDXL/Flux/SD3 新架构或主动 prompt screening，本文没有充分实验，必须写入 Limitations 或 Future Work。

审计协议使用 ranking-based metrics：AUC、TPR@1%FPR、TPR@5%FPR。P3 mu_clean mismatch 实验证明，对这些相对指标，mu_clean 的具体估计不会影响 AUC 与 TPR；canonical、seed-shift、small、zero 四种估计给出完全相同 AUC=0.9966。若未来部署使用固定绝对阈值，则需要额外校准。

## 3 方法：Residual LSR

Residual LSR 包含四个模块。

第一，潜空间残差注入。对训练图像 x，经 VAE encoder 得到 latent z，在 latent 中沿单位载体 v 加入 beta v，然后解码，并取相对于原图的残差作为水印。与 decode-replace 相比，残差注入避免直接引入 VAE 重建误差。实验中 CelebA 与 WikiArt 的 PSNR 从 24–29 dB 提升到 37–42 dB，Pokemon 保持在约 41.7 dB，均满足不可感知要求。

第二，谱载体构造。载体 v 在 latent 空间单位化，并通过 residual multi-masked sum 方案增强跨样本稳定性。多用户场景下，载体分解为全局方向 v_g 与用户私有方向 u_k：v_k = sqrt(lambda) v_g + sqrt(1-lambda) u_k。全局方向用于所有权检测，私有方向用于用户归属。

第三，修正噪声目标与显式偏置 b_w。LoRA 由于低秩乘性结构难以表达输入无关的常数偏移。因此本文在训练时同时优化 LoRA 参数和显式偏置 b_w。训练目标可读作：让模型预测的噪声加上 b_w，去拟合带有 -delta v 目标偏移的噪声。LoRA 负责输入相关残差，b_w 负责常数方向偏移。

第四，黑盒审计。审计方生成 n_audit 张图像，编码回 latent，计算每张图在 v 方向的投影分数 s。对 clean 模型，s 的均值应接近 0；对吸收过水印的模型，s 的均值会沿 v 方向偏移。检测器包括 mean、top-k 与 mixture。完整水印率或 reliable zone 中 mean detector 已足够；transition zone 中 sparse detector 更有效。

## 4 训练吸收的理论分析

在理想假设下，LoRA 完全吸收输入相关项，显式偏置 b_w 的平台值可以由一阶最优条件给出。若 b_w = alpha v + b_perp，则损失关于 alpha 的一阶条件给出：alpha = -delta * sum(w_i m_i) / sum(w_i)。在 sqrt-inverse-WR 权重下，水印样本权重为 1/sqrt(rho)，干净样本权重为 1，得到理想平台值：

alpha = -delta * sqrt(rho) / [sqrt(rho) + (1+lambda)(1-rho)]。

这就是 Lemma 1.1 的理想解析式。材料 B.1 中，实测 alpha 的 log-log slope 为 0.494，理论渐近为 0.500，说明 sqrt(rho) 指数成立。但实测值只达到理论幅度的 37%–49%。P4 residual-v 实验证明 LoRA 在 v 方向有约 12.6% 的残差泄漏。这意味着 Lemma 1.1 不能写成完整闭式机制，只能写成“理想解析式 + 经验校准”。

LoRA rank invariance 是另一个更强的实证结论。rank 从 8 到 256 时，b_w norm 基本在 1.79–1.81，alignment 基本在 0.858–0.862，AUC 保持在 0.95–0.98。因此，在本文威胁模型内扩大 rank 不会显著破坏水印吸收。这支持 Lemma 1.2。

## 5 审计预算必要下界

Theorem 1 是本文最稳固的数学结果。设审计分数在 H0 下服从 N(0, sigma^2)，在 H1 下服从 N(mu_1, sigma^2)，且样本近似独立。单样本高斯 KL 为 mu_1^2/(2 sigma^2)，n 个 iid 样本 KL 可加，得到 KL = n mu_1^2/(2 sigma^2)。Pinsker 不等式给出 TV <= sqrt(KL/2)，Le Cam 二点关系给出 power - FPR <= TV。若要求 FPR <= alpha 且 Type-II error <= beta，则 1-alpha-beta <= TV，合并得到必要条件：

n_audit >= 4 sigma^2 (1-alpha-beta)^2 / mu_1^2。

这个结论是必要下界，不是充分样本数公式。它说明如果审计预算低于该量级，任何检测器都不能同时保证 FPR 与 power。超过该下界是否成功，还需要经验校准。

A6 高斯性由 Anderson-Darling 检验支持：224 个 cell 中 6.7% 在 5% 水平拒绝正态性，低于 10% 预注册阈值。A7 independence 由新增 covariance 审计支持：正样本 lag-1 自相关中位绝对值为 0.049，block-10 方差比约 0.94。该结果刚好在阈值边界，应标注 borderline。若存在等相关 rho_c，则有效样本量 n_eff = n / [1+(n-1)rho_c]，iid 下界应乘以 slack factor 1+(n-1)rho_c。以 rho_c=0.049、n=100 计，保守 slack factor 为 5.87；block variance ratio 则显示实际更接近 iid。

## 6 生成端 transfer law

最初的简化理论假设 b_w 到生成 latent 的传递常数 C_DDIM 是 sampler-only 常数，即 mu_1 = C_DDIM alpha。R5/P5 实验证明该假设不成立。base 模型直注 b_w=alpha v 时，C_BASE 的绝对值随 alpha 增大而下降，CV 为 13.2%。WBI 训练后，C_WBI 随 rho 或 realized alpha 单调上升。两者方向相反。

因此本文不把 C_DDIM 写成常数，也不把 transfer chain 写成充分理论。最一致的机制解释是 H-C：训练后的 denoising dynamics 被重校准，base DDIM 非线性与 LoRA-conditioned local Jacobian 共同影响 transfer。经验上可写 C_WBI(rho) 约随 rho^0.30 变化，但其闭式机制仍是 future work。rank ablation 削弱了“LoRA Jacobian 容量主导”的单一解释，因为 rank 8–256 几乎不改变 b_w、alignment 和 AUC。

## 7 三段经验边界

D.5 的 96 个 rho-SNR 原始点给出 pooled exponent p=0.79，95% 区间约 [0.75,0.82]。但这个指数混合了不同 regime。重新拟合显示：rho>=0.05 时 p=0.70；n_wm>=100 的 reliable zone 中 p=0.67；5<=n_wm<100 的 transition zone 中 p=0.90。piecewise model 相比单一幂律的 F-test 为 F=20.8，p<1e-7，强烈拒绝单一 universal exponent。

因此论文中的边界应写成三段经验 operating regimes：n_wm<5 是 impossible-like zone，AUC 接近随机；5<=n_wm<100 是 transition zone，AUC 与 TPR 波动较大；n_wm>=100 是 current reliable zone，在现有协议下 success rate 较高。fig13 只能展示该三段经验区域，不能被表述为“精确临界点”。实测格子写 AUC；n_wm<5 标 impossible-like；n_wm>=100 但未实测的格子只标 zone-inferred，不计为实测。真正让审稿人信服的做法，是把临界问题改写为概率边界：给定 FPR、power/VSR 标准和置信区间，估计达到该标准的最小 n_wm，而不是二分寻找一个固定常数。

![三段可行域](fig13_dual_boundary.pdf)

fig11 也必须按三段解释。蓝色点是 96 个原始 cell；pooled fit 是经验汇总；红线只是简单 g(rho) 平台项，不包含 A_LoRA transfer。红线偏离数据不是图错，而是说明简单理论不完整。论文中应写：平台理论解释 alpha 的 sqrt-rho 指数，完整 SNR 还需要经验 transfer term。

![审计预算标度](fig11_n_audit_scaling.pdf)

## 8 训练步数与收敛

fig10 显示强水印率下检测信号随训练步数增强。200 步基本不可检测，500 步进入过渡，1000 步多数数据集 AUC 已达 0.91–0.97，2000 步接近 1.0，5000 步全部 AUC=1.0。这说明水印信号随微调逐步被吸收，并在强水印率下饱和。

但 fig10 不证明所有低水印率 cell 已收敛。材料 B.5 显示 n_ft=1000 的 b_w 在最后 5 epoch 仍增长 16%–19%。因此论文只把 fig10 写作“检测信号随训练步数增强并饱和”的证据，不把它写作“所有配置已 plateau”的证明。n_ft=1000/2000 plateau retraining 放入 future work。

![训练步数消融](fig10_step_convergence.pdf)

## 9 鲁棒性与反例边界

本文有三类已验证鲁棒性。第一，private-v 必要性明确。known-v erasure 使 AUC 从 0.9988 降到 0.0012，而 random-v erasure 无影响。第二，deterministic sampler 稳定。DDIM、PNDM、DPM++ 的 AUC 均接近 0.998，Euler-Ancestral 下降到 0.941，说明 stochastic sampler 会稀释确定性偏置。第三，rank 8–256 不破坏检测。

数据级扰动方面，FineTune-WBench 与 WAVES 覆盖 JPEG、noise、blur、VAE reconstruction 等攻击族，AUC 大多保持在 0.91 以上。这说明信号不是简单像素水印，而是经过训练被模型吸收的统计痕迹。

但仍有必须写入 Limitations 的边界：full fine-tuning 未测，DiffPure / latent purification 未测，SDXL/Flux/SD3 未测，approx-v erasure 未测，prompt screening 未测。这些不能靠第一性原理硬站住，必须未来实验裁决。

## 10 多用户归属

多用户设置中，每个用户拥有私有方向 u_k，并共享全局方向 v_g。全局方向回答“是否用过授权数据集”，私有方向回答“哪个用户的数据被用过”。实验中 K=1/2/5/10 时，全局所有权 AUC 均大于 0.93。K=10 时 per-user mean 下降明显，但 sparse detector 仍保持 0.87–0.91 AUC。该结果说明，全局-私有载体分解可以把训练数据溯源从二元检测扩展到多用户归属。

## 11 白盒审计结论

独立审计将全部声明分为三类。

第一类是已封口：Theorem 1 条件性必要下界，A6 高斯性，A7 within-cell independence，VAE 信号保留，mu_clean 对 ranking metrics 不敏感，private-v 必要性，rank 8–256 invariance，deterministic sampler robustness，three-zone empirical boundary。这些可以写入正文。

第二类是需谨慎表述：R5/P5 的机制解释，Lemma 1.1 的 LoRA leakage 是否 rho-independent，n_ft=1000 plateau 后 intercept 是否变化，Euler-A sampler drop 是否可接受。论文中相应位置都应标为 empirical / bounded / limitation，不写成完成理论。

第三类是仍开口：A_LoRA closed form、full FT、SDXL/Flux/SD3、DiffPure、approx-v erasure、prompt screening、long training。这些必须写入 Limitations 或 Future Work。

最重要的审计修正有三条。第一，原始审计偏 H-A，即 LoRA Jacobian 主导；独立审计认为 H-C 更一致，即 training-induced transfer recalibration。第二，原始 fig11 报单一 p=0.78；独立审计要求写成三段标度。第三，原始 V7 主要验证高斯性；新增 A7 covariance 才完成 independence 审计，且结果 borderline。

## 12 最终写法

本文应写成：在 LoRA-bounded、private-carrier、deterministic-sampler 的潜扩散微调威胁模型下，提出一个训练数据溯源框架。该框架有条件性必要下界，有经验校准的 transfer law，有三段经验可行域，有多用户归属机制。每个定理都有假设，每个经验规律都有数据，每个外推都写入 Limitations。

本文不应写成：完整闭式理论、充分检测条件、universal exponent、all-LDM 定理、LoRA Jacobian 主导机制、或对 full FT / DiffPure / SDXL 的已验证鲁棒性。只要按这个姿态提交，论文的数学链、实验链和审计链是一致的。

## 13 结论

Residual LSR 的核心价值在于把训练数据溯源从经验水印技巧推进为一个白盒可审计框架。它不试图恢复原图，而是检测训练过程在模型生成分布中留下的私钥方向统计偏移。理论上，Theorem 1 给出审计预算必要下界；实验上，三数据集、两底座、多攻击族、多用户设置与低水印率边界共同说明该统计偏移可以被可靠检测；审计上，所有强声明都被限制在清晰威胁模型内。

最终结论是：本文能安全主张“条件性必要下界 + 经验校准 transfer law + 三段可行边界”。这已经足够构成一个强白盒训练数据溯源工作；闭式 A_LoRA、full FT、DiffPure、SDXL/Flux/SD3 与 approximate-v erasure 是下一阶段研究问题，而不是本文需要强行解决的问题。

## 14 关键公式推导展开

本节把论文中最容易被审稿人追问的三条公式链单独展开。第一条是 b_w 平台值。训练样本分为水印样本和干净样本。水印样本目标噪声相对于原噪声多一个 -delta v，干净样本没有该偏移。若暂时把 LoRA 输入相关项视为已吸收到 eps_theta 中，则显式偏置 b_w 承担的任务就是在所有样本上折中拟合该常数偏移。令 b_w = alpha v + b_perp，垂直分量 b_perp 在二次损失中没有目标项，因此最优为 0。沿 v 的一维二次损失为 sum_i w_i (alpha + delta m_i)^2。令一阶导数为零，得到 alpha = -delta * sum_i w_i m_i / sum_i w_i。sqrt-inverse-WR 权重下，水印样本权重是 1/sqrt(rho)，总水印样本数是 rho n_ft，因此分子为 n_ft sqrt(rho)。分母为 n_ft sqrt(rho) + n_ft(1-rho)。加入 clean-leak 项后，干净样本部分多乘 (1+lambda)，得到 Lemma 1.1 的理想式。

第二条是审计预算下界。该推导不依赖扩散模型，只依赖审计分数的统计模型。若 H0 与 H1 都是同方差高斯位置族，则二者的 KL 距离随样本数线性增加。Pinsker 把 KL 转成 TV 上界，Le Cam 把任何检验的 power-FPR 差距限制在 TV 内。若想让 FPR 不超过 alpha 且 power 至少为 1-beta，则 TV 至少要达到 1-alpha-beta。把这些不等式合并，得到 n_audit 的必要下界。这个下界是“不能低于”的条件，不是“高于就一定成功”的充分条件。这个区分必须在论文里反复强调。

第三条是 A7 修正。如果样本存在正相关，n 张图像并不等价于 n 个独立样本。等相关协方差下，样本均值方差会被放大，等价于有效样本量 n_eff = n / [1+(n-1)rho_c]。这意味着 iid 下界需要乘以 1+(n-1)rho_c。本文实测 rho_c 约 0.049，位于预注册阈值边界；保守写法是给出 slack factor 5.87，经验写法是指出 block variance ratio 接近 1，因此实际更接近 iid。论文采用保守边界说明，避免过度乐观。

## 15 表格与图的论文解读

table_01_main_audit 是完整水印率下的主审计表。它回答最基本问题：如果攻击者全部使用带水印图像做 LoRA 微调，审计是否能成功。结论是三数据集均能成功，AUC 均大于 0.94。该表支撑“框架有效”的第一层结论。

fig02 与 fig03 支撑水印不可感知性。fig02 展示残差注入相对 decode-replace 的 PSNR 改善；fig03 展示原图、水印图和放大残差。它们回答“水印是否破坏图像质量”。结论是残差注入能在视觉上保持不可感知，同时保留足够训练信号。

fig04、fig09 与 fig13 共同支撑低水印率边界。fig04 展示低水印率下 mean 与 sparse detector 的差异；fig09 展示 SOTA boundary；fig13 是最终三段可行域图。论文主线应以 fig13 为最终边界图，以 fig04/fig09 作为形成过程与检测器对比。

fig05 支撑多用户归属。蓝色全局所有权条说明多个用户共用的全局方向不被摊薄；橙色 per-user mean 下降说明用户私有方向被 K 稀释；紫色 sparse detector 恢复部分归属能力。该图对应 Theorem 2 的经验验证。

fig06 与 fig07 支撑扰动鲁棒性。FineTune-WBench 覆盖常见数据级攻击，WAVES 覆盖更系统的图像扰动家族。它们说明水印不是简单像素信号，不会被普通 JPEG、noise、blur 或 VAE reconstruction 轻易洗掉。

fig10 支撑训练吸收过程。200 步到 5000 步的 AUC 上升说明水印信号随训练逐步进入模型；但 fig10 不支撑所有低水印率条件都收敛，所以不能用它替代 plateau retraining。

fig11 支撑审计预算标度。该图应作为理论-实验桥梁：蓝点是真实数据，经验线给出 pooled slope，红线是简单理论线。红线偏离数据说明 transfer term 需要经验校准，不应被解释为理论失败。

fig12 支撑 private-v 必要性。known-v erasure 直接让 AUC 接近 0，random-v erasure 不影响。这是威胁模型中“载体必须保密”的核心证据。

fig13 是当前边界诊断图。它把 attacker-side occupancy 与 auditor-side query budget 放在同一张图中，直观展示 impossible-like、transition、current reliable 三段。它适合答辩展示，但必须说明：这不是莫迪图级别的公认相图，5 和 100 不是物理临界常数；它们是待过渡区加密和 occupancy collapse 进一步验证的经验参考线。

## 16 与审计报告的一致性

白盒审计报告的结论与本文写法必须完全一致。审计报告认为已封口的内容包括 Theorem 1、A6、A7、VAE signal preservation、mu_clean ranking invariance、private-v 必要性、rank invariance、deterministic sampler robustness 与 three-zone boundary。论文正文只把这些内容写成强结论。

审计报告认为仍需谨慎的内容包括 R5/P5 机制、单一 p=0.78、V4 leakage 的泛化、Euler-A sampler drop、Pinsker vs BH 常数、利益冲突自评。论文中相应表述已经收紧：R5/P5 写 H-C 最一致而不是 H-A 主导；p=0.78 写成 pooled exponent 而不是 universal exponent；Euler-A 写成 stochastic sampler degradation；利益冲突通过 Limitations 显示。

审计报告认为仍开口的内容包括 full FT、SDXL/Flux/SD3、DiffPure、approx-v erasure、A_LoRA closed form、n_ft plateau。这些全部写入 Limitations，不进入正文强结论。这保证论文与白盒审计档案一致。

## 17 复现材料索引

论文使用的主结果都集中在 final_table_picture/opening_snapshot。表格文件包括 table_01_main_audit.csv、table_05_low_wr_frontier.csv、table_07_multiuser.csv、table_11_headline_sota.csv、table_23_n_audit_scaling.csv 等。图文件包括 fig01 到 fig13 的 pdf 与 png。审计文件包括 audit_pack_for_external_review.txt、audit_three_lists_zh.txt、enhanced_final_audit_summary_zh.txt、independent_cross_audit_report_zh.txt、audit_A7_covariance.json、audit_slope_sensitivity.json、audit_atom_dag.json、audit_literature_negative_search_log.json。

Theorem 1 的形式化材料在 formalization 目录下。INSTALL.md 记录 Lean 4.29.1 与 elan 的官方下载地址、SHA256 与镜像来源；PROOF_NOTES.md 给出自然语言证明；AuditBudget.lean 给出可编译结构。由于服务器网络访问 GitHub release 较慢，本文不把本机成功编译 Lean 作为提交依赖，但所有源文件和白盒安装记录已经提供。

实验脚本位于 watermark2/experiments。run_dwbench_wr_sweep.py 负责低水印率扫描；build_fig13_dual_boundary.py 生成三段边界图；audit_A7_covariance.py 计算 A7 covariance；audit_slope_sensitivity.py 计算 fig11 子集敏感性；merge_fill_na_into_headline.py 合并 fill_na partial cells。所有脚本都只读或写明确定义的输出路径，保证复现链可追踪。

## 18 答辩口径

如果被问“你的理论是不是完整闭式理论”，正确回答是：不是。本文给出了统计检测层面的条件性必要下界，并对 LoRA 训练吸收和生成端 transfer 做了经验校准。A_LoRA 的闭式机制是未来工作。

如果被问“为什么 p=0.78 不是 universal exponent”，正确回答是：因为 D.5 的 96 行数据混合了 impossible、transition 与 reliable 三段。子集拟合显示 reliable zone 的指数是 0.67，transition zone 是 0.90，F-test 强烈拒绝单一幂律。

如果被问“full fine-tuning 是否会破坏方法”，正确回答是：本文主威胁模型限定 LoRA/PEFT；full FT 已列入 limitations，需要单独实验裁决。现有结果不能外推到 full FT。

如果被问“DiffPure 或攻击者近似估计 v 怎么办”，正确回答是：known-v erasure 已证明 v 泄露会破坏方法；approx-v 与 DiffPure 是未来关键安全实验。本文的安全性不是密码学硬度，而是私钥载体 + 统计检测。

如果被问“fig13 的 zone-inferred 格子是不是实测”，正确回答是：不是。实测格子写 AUC；zone-inferred 是根据 n_wm>=100 的 empirical reliable 区间标注的推断，不计入实测点。这是白盒诚实标注。

如果被问“为什么论文还可以交”，正确回答是：主定理、主实验、三段边界、rank invariance、private-v 必要性和 sampler robustness 均已封口；未封口项已明确写入 Limitations，不影响主结论成立。

