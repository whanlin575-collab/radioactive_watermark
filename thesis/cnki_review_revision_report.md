# 知网智能评审意见落实报告

对象文档：`/root/autodl-tmp/watermark2/thesis/毕业设计终稿.final_audited.docx`

## 1. 标题

评审问题：系统把标题识别成重复的“学生姓名”，导致标题创新性无法评价。

处理：本轮按用户要求不再改封面；后续若再次提交知网仍出现该问题，需要在 Word 封面/文档属性中人工确认题目字段为“边缘人工智能高效模型水印方法设计与实现”，且没有 `学生姓名学生姓名` 模板残留。

## 2. 中文摘要

评审建议：摘要需扩展到 500--800 字，补充 LoRA 微调风险、方法细节、AUC 含义和低水印率结果的应用影响。

处理：已重写为三段式约 779 字摘要：
- 第一段说明文生图扩散模型、LoRA 低成本微调、数据来源审计和版权举证风险。
- 第二段说明 Residual LSR 的注入端、训练端和检测端机制。
- 第三段说明三数据集、双底座、AUC、PSNR、私钥载体擦除、低水印率、多用户以及适用边界。

## 3. 英文摘要

评审建议：英文摘要应与中文摘要对应。

处理：已按中文摘要三段内容对应重写英文摘要，覆盖 background / method / results / limitation。

## 4. 正文讨论深度

评审建议：补充私钥水印载体实际应用挑战、不同微调方式、模型假设、数据集差异和实际应用场景。

处理：
- 第 5 章已改成“条件性分析模块”，明确 Gaussian iid、LAN、小信号近似、局部线性 LoRA 邻域等假设。
- 第 6 章低水印率部分已改为经验趋势，不再说普适边界。
- 第 6.12 已补充私钥载体保存、载体泄露、重新生成载体等实际部署挑战。
- 第 7.3 保留并强调 full FT、DreamBooth、Textual Inversion、SDXL/SD3、开放世界 FPR 覆盖性等局限。

## 5. 图 6.7 / 图 6.8 重复

评审/用户问题：图 6.7 载体擦除消融与图 6.8 已知载体/随机载体擦除压力测试重复。

处理：
- 图 6.7 已替换为 `fig10_step_convergence.png`，题名改为“训练步数收敛与审计信号稳定性”。
- 图 6.8 保留为已知载体/随机载体擦除压力测试。
- 图 6.9 为近似载体估计擦除压力测试。

## 6. 长公式换行

评审/用户问题：两条长公式占两行。

处理：
- 所有 34 个编号公式已改成无边框三列表格：左列空白，中列公式居中，右列编号右对齐。
- 已进一步加宽中间列，尽量让长公式单行显示。
- 仍需在 Windows Word 中肉眼检查 (5.4)、(5.7)、(5.9)、(5.13) 是否因页面宽度仍被自动换行。

## 7. 参考文献核查与修改

用户要求：用 paper-search-mcp 严格审查并找知网可查文献。

实际情况：
- `paper-search-mcp` 当前返回 `Not connected`，无法完成 MCP 严格检索。
- 当前工具没有 CNKI 检索接口，因此不能保证“知网收录 100%”。
- 已使用公开网页检索核查关键文献存在性；知网提示“不存在”的最新 arXiv 或会议论文不等同于文献不存在。

已核查公开来源：
- Rombach et al., LDM, CVPR 2022：CVF/arXiv 可查。
- Hu et al., LoRA, ICLR 2022：ICLR/Semantic Scholar 可查。
- Wen et al., Tree-Rings, NeurIPS 2023：NeurIPS/arXiv 可查。
- Sablayrolles et al., Radioactive Data, ICML 2020：PMLR/arXiv 可查。
- Fernandez et al., Stable Signature, ICCV 2023：CVF/arXiv 可查。
- Zhang et al., ZoDiac, NeurIPS 2024：NeurIPS/arXiv/OpenReview 可查。
- An et al., WAVES, ICML 2024：公开会议/论文页面可查。
- Zhao et al., Invisible Image Watermarks Are Provably Removable, NeurIPS 2024：NeurIPS/OpenReview 可查。
- Cox et al., Secure Spread Spectrum Watermarking, IEEE TIP 1997：IEEE/PubMed/ADS 可查。
- Donoho and Jin, Higher Criticism, Annals of Statistics 2004：Project Euclid/arXiv/JSTOR 可查。
- Johnson and Lindenstrauss 1984：公开引文/扫描件可查。
- Meintz et al. 2025 与 DWBench 2026：arXiv 可查，但 CNKI 可能不收录，已按 `[EB/OL]` 处理。

参考文献处理：
- 删除 RAG-WM 等与本文主线较远且知网可能预警的引用。
- 增补 Cox et al. 1997 作为早期图像水印基础研究。
- 将 arXiv 预印本文献规范为 `[EB/OL]`。
- 将 Donoho--Jin、Ingster、van der Vaart、Vershynin、Johnson--Lindenstrauss 等理论文献改为更规范条目。

## 8. 仍需人工复核

1. CNKI 收录状态：当前环境没有 CNKI API，必须由用户在知网或学校系统中最终确认。
2. 封面标题识别：用户要求本轮不改封面，但标题项低分来自封面字段，建议最终提交前人工确认。
3. 长公式版式：编号公式已居中/右编号，但 Word 自动换行需肉眼确认。
4. 参考文献 GB/T 7714 细节：当前已改成接近 GB/T 7714 格式，但会议论文页码、出版社地等细节仍建议用学校模板或知网导出格式再核一遍。
5. “普适性/鲁棒性”口径：全文已尽量限定为 SD1.x + LoRA/PEFT + 私钥载体 + 经验校准协议，答辩中也应保持该限定。
