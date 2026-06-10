# 英文空格与首页页眉修订核查报告

- 时间：2026-05-19 09:26:37
- 文档：`/root/autodl-tmp/watermark2/thesis最终/毕业设计最终版.docx`

## 修改内容
- 重写英文摘要两段和 Keywords，恢复英文单词间空格。
- 恢复参考文献英文作者、题名、会议/期刊名称中的空格。
- 仅修复英文术语内部空格，例如 `ResidualLSR` -> `Residual LSR`、`StableDiffusion` -> `Stable Diffusion`、`sample significance` 等；未主动重排中文正文。
- 第一节启用首页不同页眉，并清空首页页眉，使封面无页眉。

## 核查结果
- Section 1 different_first_page_header_footer：True
- 首页 first-page header：``
- Section 1 奇数页页眉：`中国石油大学（北京）本科毕业设计（论文）`
- Section 1 偶数页页眉：`摘要`
- 剩余疑似长英文粘连项数量：0