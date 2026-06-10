# Word 公式转换审计与宏使用说明

## 结论

`word-document-server` MCP 当前不提供 OMML / OMath / MathML 写入能力，只能抽取文本、查找替换、添加段落/表格/图片和格式化文字。因此无法用 doc-mcp 直接把 LaTeX 转成 Word 原生公式。

短期可行方案是使用 VBA 宏：

`/root/autodl-tmp/watermark2/thesis/latex_to_word_omath_macro.bas`

该宏不会重排 Word 版式，只会在你选中的范围内：

1. 转换 `$...$` 行内公式；
2. 转换独立公式段落；
3. 转换表格单元格里的公式；
4. 把常见 LaTeX 子集转成 Word 线性公式后调用 `OMaths.BuildUp` 生成 Word 原生公式对象。

## 当前文档状态

对比文件：

- 原始：`/root/autodl-tmp/watermark2/thesis/thesis_combined.docx`
- 你宏处理后：`/root/autodl-tmp/watermark2/thesis/宏公式毕设.docx`
- 当前最终：`/root/autodl-tmp/watermark2/thesis/毕业论文终稿.docx`

### 原始 thesis_combined.docx

- `$...$` 行内公式：772
- LaTeX 命令残留：1564
- 疑似问题段落/表格块：244

### 宏公式毕设.docx

- `$...$` 行内公式：0
- LaTeX 命令残留：462
- 疑似问题段落/表格块：35

这说明你原来的宏已经去掉了行内 `$...$`，但没有处理大量独立公式段落，也没有覆盖复杂命令。

### 毕业论文终稿.docx

- `$...$` 行内公式：699
- LaTeX 命令残留：1454
- 疑似问题段落/表格块：215

这说明当前终稿基本仍需要完整公式转换。

## 新宏覆盖范围

增强版宏覆盖：

- `$...$` 行内公式；
- 独立公式段落；
- 表格单元格公式；
- `\\frac{a}{b}`、`\\sqrt{...}`；
- `\\sum`、`\\prod`、`\\int`；
- `\\mathrm{}`、`\\mathcal{}`、`\\mathsf{}`、`\\mathbb{}`、`\\bm{}`、`\\mathbf{}`；
- `\\hat{}`、`\\widehat{}`、`\\bar{}`；
- `\\langle`、`\\rangle`、`\\|`；
- `\\leq`、`\\geq`、`\\neq`、`\\approx`、`\\sim`、`\\times`、`\\cdot`；
- 希腊字母；
- 你的项目宏：`\\vw`、`\\bw`、`\\zz`、`\\xx`、`\\EE`、`\\DD`、`\\loss`、`\\R`、`\\E`、`\\Var`、`\\Cov`。

## 必须人工抽查的公式清单

这些不是说一定无法转换，而是因为它们含嵌套、长式、混合文本或多行结构，宏转换后必须逐项检查。

### 第 2 章 相关工作与基础知识

1. 公式 (2.1)

```latex
\\zz_t = \\sqrt{\\bar\\alpha_t}\\,\\zz_0+\\sqrt{1-\\bar\\alpha_t}\\,\\bm\\epsilon,\\quad \\bm\\epsilon\\sim\\mathcal{N}(\\bm 0,\\bm I).
```

风险：`\sqrt{}`、`\bar\alpha`、`\bm`、`\mathcal{N}` 同时出现。

2. 公式 (2.2)

```latex
\\loss_{\\mathrm{LDM}}(\\theta)=\\E_{\\xx,\\bm\\epsilon,t,\\bm c}\\bigl\\|\\bm\\epsilon_\\theta(\\zz_t,t,\\bm c)-\\bm\\epsilon\\bigr\\|_2^2
```

风险：`\mathrm{}`、`\E`、`\bigl\|...\bigr\|`、上下标和范数。

3. 公式 (2.3)

```latex
\\Delta W = \\alpha\\,B A,\\quad A\\in\\R^{r\\times n},\\ B\\in\\R^{m\\times r},\\ r\\ll\\min(m,n).
```

风险：`\alpha\,B` 在旧宏里可能变成 `\alphaB`，需确认空格。

### 第 3 章 问题定义与评测协议

4. 公式 (3.1)

```latex
\\Lambda(\\theta)=\\mathsf{Aggregate}\\bigl(\\{\\mathcal{S}_{\\theta}(\\hat{\\bm{x}}_j;\\vw)\\}_{j=1}^{n_{query}}\\bigr)
```

风险：`\mathsf`、`\mathcal`、集合括号、hat、下标。

5. 公式 (3.2)

```latex
\\Pr_{\\theta\\sim\\Theta_0}[\\Lambda(\\theta)\\geq\\tau_\\alpha] \\leq \\alpha
\\Pr_{\\theta=\\theta^\\star,\\rho>0}[\\Lambda(\\theta)<\\tau_\\alpha] \\leq \\beta(...)
```

风险：原式是多行 align，VBA 会变成单行。需要检查是否仍可读。

6. 公式 (3.3)

```latex
\\Pr[n_{wm}\\geq 1]=1-(1-\\rho)^{n_{ft}}\\geq 1-e^{-\\rho n_{ft}}.
```

风险：上下标、指数、`\geq`。

### 第 4 章 方法

7. 公式 (4.1)

```latex
\\xx^\\star = \\xx + \\DD(\\zz+\\beta\\vw)-\\DD(\\zz), \\zz=\\EE(\\xx).
```

风险：自定义宏和星号。

8. 公式 (4.2)

```latex
\\DD(\\zz+\\beta\\vw)-\\DD(\\zz)=\\beta J_\\DD(\\zz)\\vw+\\mathcal{O}(\\beta^2)
```

风险：`\mathcal{O}` 和 `J_\DD`。

9. 公式 (4.3)

```latex
\\Sigma_t=\\E_{t,\\bm\\epsilon,\\xx}[w(t)\\nabla_{\\zz}\\loss_{\\mathrm{LDM}}(\\nabla_{\\zz}\\loss_{\\mathrm{LDM}})^\\top], 
w(t)=\\left(\\frac{\\bar\\alpha_t}{1-\\bar\\alpha_t}\\right)^{1/2}
```

风险：最复杂公式之一。含 `\frac`、`\nabla`、`\top`、`\bar`、`\left/right`。

10. 公式 (4.4)

```latex
\\loss_{\\mathrm{MNT}}(\\theta,\\bw)=\\E[...]\\|...\\|_2^2
```

风险：范数、`\mathrm`、自定义宏。

11. 公式 (4.5)

```latex
\\loss_{\\mathrm{MNT}}=\\|(...)+(...)\\|_2^2
```

风险：范数。

12. 公式 (4.6)

```latex
\\boxed{\\bw^\\ast=-\\rho\\delta\\vw+\\mathcal{O}(\\|\\Delta\\theta\\|^2).}
```

风险：`\boxed` 目前宏只会去掉反斜杠命令，不会保留盒子效果；公式本身可读即可。

13. 公式 (4.7)

```latex
\\loss_{\\mathrm{leak}}=\\lambda_{\\mathrm{leak}}\\E_{...}\\|\\Pi_{\\vw}(... )\\|_2^2
```

风险：范数、`\Pi`、下标。

14. 公式 (4.8)

```latex
\\loss(\\theta,\\bw)=\\E[\\mathbb{1}_{wm}\\cdot w_{wm}]\\cdot\\loss_{MNT}+...
```

风险：`\mathbb{1}` 在宏里会变成 `1`，语义可接受但需检查。

15. 公式 (4.9)

```latex
\\mathcal{S}(\\hat{\\bm{x}};\\vw)=\\langle\\EE(\\hat{\\bm{x}}),\\vw\\rangle / \\|\\vw\\|_2
```

风险：内积、hat、范数。

16. 公式 (4.10)

```latex
\\mathcal{S}_j\\sim\\pi\\mathcal{N}(\\mu_+,\\sigma^2)+(1-\\pi)\\mathcal{N}(0,\\sigma^2)
```

风险：混合分布符号。

17. 公式 (4.11)

```latex
T_{top-k}=1/k \\sum_{j\\in Top_k} S_j, T_mix=...
```

风险：`\sum`。

18. 公式 (4.13)

```latex
\\vw_k=\\sqrt{\\lambda}\\bm{v}_g+\\sqrt{1-\\lambda}\\bm{u}_k, \\langle...\\rangle=0
```

风险：根号和内积。

### 第 5 章 理论分析

19. 公式 (5.3)

```latex
TPR_mean = 1 - Phi(Phi^{-1}(1-alpha) - pi mu_+ sqrt(n_query)/sigma_0) + o(1)
```

风险：`\Phi^{-1}`、`\sqrt`、分式。

20. 公式 (5.4)

同 (5.3)，但多 `\eta(\pi)`。

21. 公式 (5.5)

```latex
\\ell(S)=\\log[(1-\\pi)\\phi(S/\\sigma_0)+...]
```

风险：`\ell`、`\phi` 当前宏未显式转成希腊 phi，建议人工检查。

22. 公式 (5.6)

```latex
\\rho n_ft \\gtrsim \\ln(1/\\beta) 且 ...
```

风险：`\gtrsim` 当前宏未显式转成 `≳`。可人工替换或加宏规则。

23. 多用户上界 (5.7)–(5.10)

风险：长公式、`\exp`、`\frac`、`\langle\rangle`、`\widehat`。

24. 合谋攻击 (5.11)

风险：`\sum`、根号、分式。

25. 对抗项 (5.12)

风险：`\min`、`\Pi`、范数、`\E`。

26. 最优查询数 (5.13)

```latex
n_query^* ≈ ((z_alpha+z_beta)^2 sigma_0^2)/(pi^2 mu_+^2 eta^2(pi))
```

风险：分式与平方。

### 附录

27. 公式 (7.1)

```latex
\\nabla^2_{\\bw}\\loss = 2\\bm{I}
```

风险：`\nabla` 目前宏未转成 `∇`，建议检查。

28. 公式 (7.2)

```latex
T_Welch = (sbar_+ - sbar_-) / sqrt(...)
```

风险：分式和根号嵌套。

## 建议手动补充的宏规则

如果你发现转换后这些还残留，可以加到 `LatexToLinear` 函数中：

```vb
s = Replace(s, "\nabla", "∇")
s = Replace(s, "\phi", "φ")
s = Replace(s, "\ell", "ℓ")
s = Replace(s, "\gtrsim", "≳")
s = Replace(s, "\lesssim", "≲")
s = Replace(s, "\boxed", "")
s = Replace(s, "\ln", "ln")
```

## 使用建议

1. 在 Word 中打开 `毕业论文终稿.docx`。
2. 另存为备份。
3. 导入 `latex_to_word_omath_macro.bas`。
4. 选中正文主体，不要选封面。
5. 运行 `ConvertLatexToWord_AllInSelection`。
6. 用 Word 搜索反斜杠 `\`，逐个检查剩余项。
7. 按本清单重点检查 (2.1)、(2.2)、(3.2)、(4.3)–(4.13)、(5.3)–(5.13)、(7.1)、(7.2)。

## 长期方案

不建议用 pandoc 整篇转换，因为会破坏学校模板、封面、页眉页脚、图表布局。

长期最稳方案是在 `build_final_thesis.py` 中加入 LaTeX-to-OMML 插入逻辑：段落、图片、表格仍由 `python-docx` 控制；遇到公式时插入 OMML 公式对象。这样既不破坏格式，又不依赖 Word 宏二次修复。

