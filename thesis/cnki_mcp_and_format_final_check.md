# CNKI MCP 与格式最终核查记录

对象文档：`/root/autodl-tmp/watermark2/thesis/毕业设计最终稿过程装备与控制工程.docx`

## MCP 状态

- `cnki-mcp` 已下载到 `/root/autodl-tmp/mcp-tools/cnki-mcp`。
- 已将 `~/.cursor/mcp.json` 中的 `cnki` 改为本地 venv 启动方式，避免每次 `uvx` 重新下载依赖：
  - command: `/root/autodl-tmp/mcp-tools/cnki-mcp/.venv/bin/python`
  - args: `/root/autodl-tmp/mcp-tools/cnki-mcp/cnki_mcp_server.py`
- 终端测试显示 CNKI MCP 能启动 FastMCP stdio 服务。
- Cursor 内如仍显示 `Server not yet created`，需要 Reload MCP 或重启 Cursor；CNKI 搜索实际调用还可能受 Chrome/ChromeDriver、CNKI 反爬和 AutoDL 远程环境影响。

## Word 格式修复

已完成：

- 奇数页页眉：`中国石油大学（北京）本科毕业设计（论文）`。
- 偶数页页眉：按 section 写入对应章节标题，包括摘要、ABSTRACT、目录、前言、第1--7章、附录A。
- `摘    要`、`ABSTRACT`、`附录A  补充材料`、`参考文献`、`致    谢` 均设置为另起一页。
- `2.3.4  评测指标` 已补充 AUC、TPR@FPR、VSR、质量指标、显著性、审计开销、部分盗用变量和多用户归属指标。
- 图 6.7 已改为训练步数收敛与审计信号稳定性，避免与图 6.8 重复。
- 参考文献已去除 RAG-WM，补入 Cox 1997，并将 arXiv 预印本按 `[EB/OL]` 标注。

## CNKI/文献核查说明

- 已通过 `paper-search-mcp` 精确 arXiv ID 核验 DWBench、Stable Signature、Radioactive Watermarks、LDM、Tree-Ring、ZoDiac、Dataset Inference、Radioactive Data 等条目。
- 当前 CNKI MCP 服务可以启动，但 Cursor 工具列表需要重新加载后才能调用；CNKI 是否收录仍需以 CNKI 页面实际搜索为准。
- 知网评审中的“该文献不存在”多数针对国外会议/预印本或 CNKI 未收录，不等同于论文不存在。

## 仍需人工确认

1. 打开 Word 视觉检查页眉奇偶页是否符合学校模板。
2. 检查参考文献、附录、致谢是否真正另起一页。
3. 如果学校必须要求参考文献全为 CNKI 可查条目，则需在 CNKI 页面人工逐条替换/导出 GB/T 7714，而不是使用 arXiv/会议公开来源。
