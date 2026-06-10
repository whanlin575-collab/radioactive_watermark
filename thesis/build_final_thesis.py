#!/usr/bin/env python3
"""Strict CUP thesis docx builder.

- Keep cover of 毕设格式终稿.docx unchanged (first 9 paragraphs)
- Replace everything after cover
- Use thesis_combined.tex source, but only main matter up to bibliography
- Preserve LaTeX math as linear LaTeX text for manual Word equation conversion
- Insert figures/tables near relevant sections
- Create sections for 摘要 / ABSTRACT / 目录 / 前言 / every chapter / references
- Set odd/even headers:
    odd: 中国石油大学（北京）本科毕业设计（论文）
    even: current section/chapter title
"""
from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Iterable

from docx import Document
from docx.enum.section import WD_SECTION_START
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import parse_xml, OxmlElement
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Mm, Pt

ROOT = Path(__file__).parent
TEX_PATH = ROOT / "thesis_combined.tex"
TEMPLATE = ROOT / "毕设格式终稿.docx"
OUT = ROOT / "thesis_combined.docx"
FIG_DIR = Path("/root/autodl-tmp/final_table_picture/opening_snapshot/figures")
TABLE_DIR = Path("/root/autodl-tmp/final_table_picture/opening_snapshot/tables")
COVER_END = 9

HEITI = "黑体"
SONGTI = "宋体"
FANGSONG = "仿宋"
TNR = "Times New Roman"
ARIAL = "Arial"

PT_XIAOSAN = Pt(15)
PT_SIHAO = Pt(14)
PT_XIAOSI = Pt(12)
PT_WUHAO = Pt(10.5)

ODD_HEADER = "中国石油大学（北京）本科毕业设计（论文）"


CN_ABSTRACT_FINAL = """文生图扩散模型已成为个性化生成的重要工具，但低成本 LoRA 微调也带来了训练数据来源审计与版权归属风险。本文研究仅在黑盒查询条件下，如何判断一个可疑潜扩散模型是否使用过带私钥水印的受保护训练图像。与 Tree-Ring、StableSignature 等生成图水印不同，本文关注训练数据溯源：水印信号需要穿过 VAE 编码、LoRA 微调、扩散采样和 VAE 解码，并最终表现为生成分布在私钥载体方向上的统计偏移。\n\n本文提出 Residual LSR 框架。方法上，先在潜空间中构造谱载体，并采用残差保留注入以避免 VAE 重建误差；随后在微调目标中引入修正噪声目标和显式水印偏置，使 LoRA 模型能够吸收输入无关的载体偏移；审计阶段通过黑盒生成图像的 latent 投影分数完成统计检验。理论上，本文给出 Gaussian score 假设下的审计预算必要下界，并对样本相关性给出有效样本量修正；同时将水印率 rho、训练集规模 n_ft 和审计查询数 n_audit 联合纳入经验可审计区域。\n\n实验覆盖 CelebA-HQ、Pokemon、WikiArt 三个数据集和 Stable Diffusion v1-4/v1-5 底座。完整水印率下检测 AUC 均不低于 0.94；rank 8--256 的 LoRA 消融显示载体吸收稳定；已知载体擦除使 AUC 降至 0.001，证明私钥载体是必要安全条件；低水印率实验显示 n_wm 是重要控制变量，但 5 和 100 只能作为当前协议下的经验参考线，而不是类似临界雷诺数的公认相变常数。白盒审计表明，本文可安全主张“条件性必要下界 + 经验校准 transfer law + 经验 operating regimes”，而不声称闭式充分理论、单一 universal exponent 或 all-LDM 普适定理。"""
EN_ABSTRACT_FINAL = """Text-to-image latent diffusion models have become a common tool for personalized generation, while low-cost LoRA fine-tuning creates practical risks for training-data misuse and copyright disputes. This thesis studies whether a suspicious latent diffusion model can be audited, under strictly black-box access, to determine whether it was fine-tuned on a protected set of privately watermarked training images. Unlike image-level generation watermarks such as Tree-Ring or StableSignature, the goal here is training-data provenance: the watermark must pass through VAE encoding, LoRA optimization, diffusion sampling, and VAE decoding, and finally appear as a statistical shift along a secret carrier direction in generated latents.\n\nWe propose Residual LSR. The method constructs a spectral carrier in latent space, injects the watermark through residual-preserving perturbations to avoid VAE reconstruction artifacts, and introduces a modified noise target together with explicit watermark bias injection during LoRA fine-tuning. At audit time, the verifier queries the suspect model, encodes generated images back to latents, and tests their projection scores along the secret carrier. Theoretically, we derive a necessary audit-budget lower bound under Gaussian iid score assumptions, provide an effective-sample-size correction for correlated samples, and describe the empirical feasibility boundary jointly in terms of watermark rate, fine-tuning set size, and audit query budget.\n\nExperiments are conducted on CelebA-HQ, Pokemon, and WikiArt with Stable Diffusion v1-4/v1-5 backbones. Under full watermark rate, AUC is at least 0.94 across datasets. Rank ablation from 8 to 256 shows stable carrier absorption. Known-carrier erasure reduces AUC to 0.001, confirming that the secret carrier is a necessary security condition. Low-watermark-rate experiments reveal a three-zone boundary: n_wm<5 is empirically impossible, 5<=n_wm<100 is a transition region, and n_wm>=100 is reliable. The white-box audit supports a precise claim: the framework provides a conditional necessary lower bound and an empirically calibrated transfer law, but not a closed-form sufficient theorem, universal exponent, or all-LDM guarantee."""
PREFACE_FINAL = """近年来，生成式人工智能快速发展，潜扩散模型已经成为文本到图像生成的主流架构。Stable Diffusion 等开源基础模型降低了图像生成系统的使用门槛，而 LoRA 等参数高效微调技术进一步降低了定制模型的训练成本。一个下游用户只需要数百张图像和有限算力，就可以把公开基础模型适配到某个特定画风、品牌形象、人物特征或商业图库风格。这种技术便利带来了新的版权风险：数据所有者很难证明下游模型是否使用过自己的图像训练。\n\n传统版权保护通常面向文件本身。文件指纹、数字水印、访问日志和图像相似性比对都假设被侵权对象仍以某种可见或可还原的形式存在。但在模型训练场景中，图像不会被原样保存在模型中，而是通过优化过程被压缩进模型参数。下游模型生成的新图像也不一定与原训练图像逐像素相似，因此依赖内容相似性难以形成稳定证据。对于扩散模型，这个问题更复杂：训练图像先被 VAE 编码到潜空间，训练损失发生在带噪 latent 上，LoRA 只更新低秩适配器，最终审计方看到的又是重新采样生成的图像。水印要在这样的长信道中存活，本质上已不是普通图像水印问题。\n\n本文的研究目标是构建一种训练数据溯源框架，使数据所有者能在发布图像前植入不可感知、私钥控制的放射性信号，并在之后仅凭黑盒查询判断某个可疑模型是否使用过这些图像微调。本文强调白盒审计和诚实边界：能够证明的只写成定理，依赖实验校准的只写成经验规律，仍未覆盖的 full fine-tuning、DiffPure、SDXL 等情形明确列入局限。这样的写法避免把工程效果包装成无条件理论，也让后续研究能够直接沿着未封口问题继续推进。\n\n全文围绕“信号注入—模型吸收—统计检测—边界刻画”四条主线展开。首先回顾扩散模型、LoRA 和数据集水印相关工作；随后给出威胁模型和审计协议；接着提出 Residual LSR 方法；再给出必要下界和经验 transfer law；最后通过多数据集、多攻击、多用户和低水印率实验验证该框架的有效性与边界。"""

def set_run_font(run, cn=SONGTI, en=TNR, size=PT_XIAOSI, bold=False, italic=False):
    run.font.name = en
    run.font.size = size
    run.font.bold = bold
    run.font.italic = italic
    rPr = run._element.get_or_add_rPr()
    rf = rPr.find(qn("w:rFonts"))
    if rf is None:
        rf = parse_xml(f'<w:rFonts {nsdecls("w")} w:eastAsia="{cn}" w:ascii="{en}" w:hAnsi="{en}"/>')
        rPr.insert(0, rf)
    else:
        rf.set(qn("w:eastAsia"), cn)
        rf.set(qn("w:ascii"), en)
        rf.set(qn("w:hAnsi"), en)


def set_para_spacing(p, line=1.25, before=0, after=0, first_indent=True):
    pf = p.paragraph_format
    pf.line_spacing = line
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    if first_indent:
        pf.first_line_indent = Pt(24)


def enable_odd_even_headers(doc):
    settings = doc.settings.element
    if settings.find(qn("w:evenAndOddHeaders")) is None:
        settings.append(parse_xml(f'<w:evenAndOddHeaders {nsdecls("w")}/>'))


def _add_page_field(paragraph):
    paragraph.clear()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = paragraph.add_run()
    r._element.append(parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="begin"/>'))
    r = paragraph.add_run()
    r._element.append(parse_xml(f'<w:instrText {nsdecls("w")} xml:space="preserve"> PAGE </w:instrText>'))
    r = paragraph.add_run()
    r._element.append(parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="end"/>'))
    for run in paragraph.runs:
        set_run_font(run, SONGTI, "Arial", PT_WUHAO)


def _set_page_number_format(section, fmt="decimal", start=None):
    sectPr = section._sectPr
    old = sectPr.find(qn("w:pgNumType"))
    if old is not None:
        sectPr.remove(old)
    attrs = f'w:fmt="{fmt}"'
    if start is not None:
        attrs += f' w:start="{start}"'
    sectPr.append(parse_xml(f'<w:pgNumType {nsdecls("w")} {attrs}/>'))


def set_section_layout(section, even_header_text: str, odd_header_text: str = ODD_HEADER, footer=True, fmt="decimal", start=None):
    section.top_margin = Cm(3.0)
    section.bottom_margin = Cm(3.0)
    section.left_margin = Cm(3.0)
    section.right_margin = Cm(3.0)
    section.header_distance = Cm(2.0)
    section.footer_distance = Cm(2.0)

    for header, text in [(section.header, odd_header_text), (section.even_page_header, even_header_text)]:
        header.is_linked_to_previous = False
        p = header.paragraphs[0] if header.paragraphs else header.add_paragraph()
        p.clear()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(text)
        set_run_font(r, HEITI, TNR, PT_WUHAO, bold=True)
    for footer_obj in [section.footer, section.even_page_footer]:
        footer_obj.is_linked_to_previous = False
        p = footer_obj.paragraphs[0] if footer_obj.paragraphs else footer_obj.add_paragraph()
        if footer:
            _add_page_field(p)
        else:
            p.clear()
    _set_page_number_format(section, fmt, start)


def new_section(doc, header_text: str, odd_header_text: str = ODD_HEADER, fmt="decimal", start=None, footer=True):
    sec = doc.add_section(WD_SECTION_START.NEW_PAGE)
    set_section_layout(sec, header_text, odd_header_text, footer=footer, fmt=fmt, start=start)
    return sec


def add_h1(doc, title: str, numbered: bool = False, chapter_no: int | None = None):
    if numbered and chapter_no is not None:
        title = f"第{chapter_no}章  {title}"
    p = doc.add_paragraph(style="Heading 1")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(title)
    set_run_font(r, HEITI, TNR, PT_XIAOSAN, bold=True)
    set_para_spacing(p, line=1.5, before=0, after=11, first_indent=False)
    return p


def add_h2(doc, title: str, chapter_no: int, sec_no: int):
    p = doc.add_paragraph(style="Heading 2")
    r = p.add_run(f"{chapter_no}.{sec_no}  {title}")
    set_run_font(r, HEITI, TNR, PT_SIHAO, bold=True)
    set_para_spacing(p, line=1.5, before=6, after=0, first_indent=False)
    return p


def add_h3(doc, title: str, chapter_no: int, sec_no: int, sub_no: int):
    p = doc.add_paragraph(style="Heading 3")
    r = p.add_run(f"{chapter_no}.{sec_no}.{sub_no}  {title}")
    set_run_font(r, HEITI, TNR, PT_XIAOSI, bold=True)
    set_para_spacing(p, line=1.5, before=6, after=0, first_indent=False)
    return p


def add_body(doc, text: str):
    if not text.strip():
        return None
    p = doc.add_paragraph(style="Normal")
    r = p.add_run(text.strip())
    set_run_font(r, SONGTI, TNR, PT_XIAOSI)
    set_para_spacing(p, line=1.25, before=0, after=0, first_indent=True)
    return p


def add_center_text(doc, text: str, cn=HEITI, en=TNR, size=PT_XIAOSAN, bold=True, line=1.5, after=11):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(text)
    set_run_font(r, cn, en, size, bold=bold)
    set_para_spacing(p, line=line, before=0, after=after, first_indent=False)
    return p


def add_equation(doc, latex: str, chapter_no: int, eq_no: int):
    # Word-friendly: keep linear LaTeX source visible, centered, with right-side number.
    latex = latex.strip()
    latex = re.sub(r"\\label\{[^}]*\}", "", latex)
    latex = re.sub(r"\s+", " ", latex)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(latex)
    set_run_font(r, TNR, TNR, PT_XIAOSI)
    r2 = p.add_run(f"    ({chapter_no}.{eq_no})")
    set_run_font(r2, TNR, TNR, PT_XIAOSI)
    set_para_spacing(p, line=1.25, before=6, after=6, first_indent=False)


def set_cell_text(cell, text: str, bold=False):
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.text = ""
    r = p.add_run(str(text))
    set_run_font(r, SONGTI, TNR, PT_WUHAO, bold=bold)


def set_three_line_table(table):
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl = table._tbl
    tblPr = tbl.find(qn("w:tblPr"))
    if tblPr is None:
        tblPr = parse_xml(f'<w:tblPr {nsdecls("w")}/>')
        tbl.insert(0, tblPr)
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '<w:bottom w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '<w:left w:val="none" w:sz="0" w:space="0" w:color="000000"/>'
        '<w:right w:val="none" w:sz="0" w:space="0" w:color="000000"/>'
        '<w:insideH w:val="none" w:sz="0" w:space="0" w:color="000000"/>'
        '<w:insideV w:val="none" w:sz="0" w:space="0" w:color="000000"/>'
        '</w:tblBorders>'
    )
    old = tblPr.find(qn("w:tblBorders"))
    if old is not None:
        tblPr.remove(old)
    tblPr.append(borders)
    if table.rows:
        for cell in table.rows[0].cells:
            tcPr = cell._tc.get_or_add_tcPr()
            old = tcPr.find(qn("w:tcBorders"))
            if old is not None:
                tcPr.remove(old)
            tcPr.append(parse_xml(f'<w:tcBorders {nsdecls("w")}><w:bottom w:val="single" w:sz="4" w:space="0" w:color="000000"/></w:tcBorders>'))


def add_table(doc, chapter_no: int, tab_no: int, title_cn: str, headers: list[str], rows: list[list[str]]):
    # table title above table
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(f"表{chapter_no}.{tab_no}  {title_cn}")
    set_run_font(r, HEITI, ARIAL, PT_WUHAO, bold=True)
    set_para_spacing(p, line=1.25, before=6, after=3, first_indent=False)

    t = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    set_three_line_table(t)
    for j, h in enumerate(headers):
        set_cell_text(t.cell(0, j), h, bold=True)
    for i, row in enumerate(rows, start=1):
        for j, value in enumerate(row):
            set_cell_text(t.cell(i, j), value)
    doc.add_paragraph()


def add_figure(doc, chapter_no: int, fig_no: int, img_name: str, title_cn: str):
    img = FIG_DIR / img_name
    if img.exists():
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run()
        # use smaller width for giant visual triplet
        width = Mm(130) if img.stat().st_size > 600_000 else Mm(145)
        r.add_picture(str(img), width=width)
    else:
        add_body(doc, f"[图像文件缺失：{img_name}]")
    pcap = doc.add_paragraph()
    pcap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rr = pcap.add_run(f"图{chapter_no}.{fig_no}  {title_cn}")
    set_run_font(rr, HEITI, ARIAL, PT_WUHAO, bold=True)
    set_para_spacing(pcap, line=1.25, before=0, after=6, first_indent=False)


def latex_to_text_preserve_math(s: str) -> str:
    # Preserve inline math as LaTeX linear source in parentheses, do not drop symbols.
    s = re.sub(r"^\\item(?:\[[^\]]*\])?\s*", "", s)
    s = re.sub(r"\\textbf\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\textit\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\emph\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\cite\[[^\]]*\]\{[^}]*\}", "", s)
    s = re.sub(r"\\cite\{[^}]*\}", "", s)
    s = re.sub(r"\\ref\{[^}]*\}", "X", s)
    s = re.sub(r"\\eqref\{[^}]*\}", "(X)", s)
    s = re.sub(r"\\label\{[^}]*\}", "", s)
    s = s.replace(r"\,", "")
    s = s.replace(r"\;", " ")
    s = s.replace(r"\quad", " ")
    s = s.replace(r"\qquad", "  ")
    s = s.replace("\\'", "'")
    # remove remaining formatting commands but keep their argument
    s = re.sub(r"\\[a-zA-Z]+\*?\{([^{}]*)\}", r"\1", s)
    # keep math commands like \rho in inline math; outside math, remove obvious sectioning commands
    s = re.sub(r"\\(begin|end)\{[^}]*\}", "", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def extract_main_elements() -> list[dict]:
    tex = TEX_PATH.read_text(encoding="utf-8")
    # full matter: keep appendices for thesis length; skip bibliography commands during parsing.
    lines = tex.splitlines()
    in_doc = False
    in_eq = False
    eq_buf: list[str] = []
    skip_env: str | None = None
    elements: list[dict] = []
    for raw in lines:
        line = raw.strip()
        if r"\begin{document}" in line:
            in_doc = True
            continue
        if not in_doc:
            continue
        if not line or line.startswith("%"):
            continue

        if skip_env:
            if skip_env in line:
                skip_env = None
            continue

        if r"\begin{equation}" in line or r"\begin{align" in line:
            in_eq = True
            eq_buf = []
            continue
        if in_eq:
            if r"\end{equation}" in line or r"\end{align" in line:
                in_eq = False
                eq = " ".join(eq_buf)
                elements.append({"type": "equation", "text": eq})
            else:
                eq_buf.append(line)
            continue

        # We insert figures/tables manually from the latest snapshot, so skip original floats.
        if r"\begin{figure}" in line:
            skip_env = r"\end{figure}"
            continue
        if r"\begin{table}" in line or r"\begin{longtable}" in line:
            skip_env = r"\end{table}" if "table" in line else r"\end{longtable}"
            continue

        if line.startswith(r"\bibliographystyle") or line.startswith(r"\bibliography") or line.startswith(r"\appendix") or line.startswith(r"\renewcommand") or line.startswith(r"\addcontentsline") or line.startswith(r"\unifiedheader"):
            continue
        m = re.match(r"\\chapter\*?\{(.+?)\}", line)
        if m:
            elements.append({"type": "chapter", "text": latex_to_text_preserve_math(m.group(1)), "star": "*" in line[:20]})
            continue
        m = re.match(r"\\section\*?\{(.+?)\}", line)
        if m:
            elements.append({"type": "section", "text": latex_to_text_preserve_math(m.group(1))})
            continue
        m = re.match(r"\\subsection\*?\{(.+?)\}", line)
        if m:
            elements.append({"type": "subsection", "text": latex_to_text_preserve_math(m.group(1))})
            continue

        # Most important discussion paragraphs in the thesis start with
        # \textbf{...} or \noindent\textbf{...}; itemize/enumerate lines use \item.
        if line.startswith("\\") and not (
            line.startswith(r"\textbf")
            or line.startswith(r"\noindent")
            or line.startswith(r"\item")
        ):
            continue
        text = latex_to_text_preserve_math(line)
        if len(text) > 3:
            elements.append({"type": "body", "text": text})
    return elements



def insert_toc(doc):
    """Insert TOC title and Word TOC field between Abstract and main body."""
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p_title.add_run("目    录")
    set_run_font(r, HEITI, TNR, PT_XIAOSAN, bold=True)
    set_para_spacing(p_title, line=1.5, before=0, after=11, first_indent=False)

    p = doc.add_paragraph()
    run = p.add_run()
    run._element.append(parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="begin"/>'))
    run2 = p.add_run()
    run2._element.append(parse_xml(f'<w:instrText {nsdecls("w")} xml:space="preserve"> TOC \\o "1-3" \\h \\z \\u </w:instrText>'))
    run3 = p.add_run()
    run3._element.append(parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="separate"/>'))
    run4 = p.add_run("（在 Word 中右键 → 更新域 → 更新整个目录）")
    set_run_font(run4, SONGTI, TNR, PT_XIAOSI)
    set_para_spacing(p, line=1.25, before=0, after=0, first_indent=False)
    run5 = p.add_run()
    run5._element.append(parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="end"/>'))


def add_appendix_h2(doc, title: str, idx: int):
    p = doc.add_paragraph(style="Heading 2")
    r = p.add_run(f"A.{idx}  {title}")
    set_run_font(r, HEITI, TNR, PT_SIHAO, bold=True)
    set_para_spacing(p, line=1.5, before=6, after=0, first_indent=False)
    return p

def bib_to_references() -> list[str]:
    bib = (ROOT / "references.bib").read_text(encoding="utf-8")
    entries = []
    for block in re.split(r"\n@", bib):
        if "title" not in block or "author" not in block:
            continue
        def field(name):
            m = re.search(name + r"\s*=\s*\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", block, re.S)
            return re.sub(r"\s+", " ", m.group(1)).replace("{", "").replace("}", "") if m else ""
        author = field("author")
        title = field("title")
        year = field("year")
        venue = field("booktitle") or field("journal") or field("publisher")
        if author and title:
            entries.append(f"{author}. {title}. {venue}, {year}.")
    return entries[:32]


def parse_csv_rows(path: Path, limit: int = 6) -> tuple[list[str], list[list[str]]]:
    with path.open() as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:1+limit]


def select_csv_rows(path: Path, columns: list[str], limit: int = 6, where=None) -> tuple[list[str], list[list[str]]]:
    """Read selected columns from a CSV, dropping long run/path fields for Word layout."""
    import csv as _csv
    with path.open() as f:
        reader = _csv.DictReader(f)
        rows = []
        for r in reader:
            if where and not where(r):
                continue
            rows.append([r.get(c, "") for c in columns])
            if len(rows) >= limit:
                break
    pretty = {
        "dataset": "数据集", "method": "方法", "protocol": "协议", "auc": "AUC",
        "tpr_at_fpr_001": "TPR@1%", "tpr_at_fpr_005": "TPR@5%",
        "attack": "攻击", "n_ft": "n_ft", "wr_target": "rho", "n_wm": "n_wm",
        "snr": "SNR", "n_audit_min_theoretical": "n_min", "AUC": "AUC",
        "TPR_at_1pct_FPR": "TPR@1%", "TPR_at_5pct_FPR": "TPR@5%",
        "work_root": "来源", "best_detector": "检测器", "best_n_query": "查询数",
    }
    return [pretty.get(c, c) for c in columns], rows


def build():
    print("[1] Loading template and preserving cover")
    doc = Document(str(TEMPLATE))
    enable_odd_even_headers(doc)
    # Remove everything after cover.
    body = doc.element.body
    for p in body.findall(qn("w:p"))[COVER_END:]:
        body.remove(p)
    for t in body.findall(qn("w:tbl")):
        body.remove(t)
    for sec in doc.sections:
        set_section_layout(sec, "封面", "")

    print("[2] Extracting TeX main matter")
    elements = extract_main_elements()
    print(f"    elements={len(elements)}")

    # Front matter: 摘要, ABSTRACT, 目录, 前言
    # 摘要/Abstract are already first chapters in TeX. We treat them specially.
    chapter_no = 0
    sec_no = 0
    sub_no = 0
    fig_no = 0
    tab_no = 0
    eq_no = 0
    in_chapter = None
    toc_inserted = False

    # Write elements, with sections.
    print("[3] Writing document with sections, headers, figures, tables, equations")
    for elem in elements:
        typ, text = elem["type"], elem["text"]
        if typ == "chapter":
            # Skip duplicate empty/format artifacts.
            title = text.strip()
            if not title:
                continue
            if "Abstract" == title or title.upper() == "ABSTRACT":
                new_section(doc, "ABSTRACT", "ABSTRACT", fmt="upperRoman", start=2)
                add_h1(doc, "ABSTRACT", numbered=False)
                for para in EN_ABSTRACT_FINAL.split("\n"):
                    add_body(doc, para)
                p = doc.add_paragraph(); r = p.add_run("Key words: diffusion model; training-data provenance; radioactive watermark; latent bias injection; sparse mixture detection; partial-theft frontier"); set_run_font(r, SONGTI, TNR, PT_XIAOSI, bold=True)
                in_chapter = "ABSTRACT_SKIP"
                continue
            if "摘" in title and "要" in title:
                new_section(doc, "摘    要", "摘    要", fmt="upperRoman", start=1)
                add_h1(doc, "摘    要", numbered=False)
                for para in CN_ABSTRACT_FINAL.split("\n"):
                    add_body(doc, para)
                p = doc.add_paragraph(); r = p.add_run("关键词：扩散模型；训练数据溯源；放射性水印；潜空间偏置注入；稀疏混合检测；部分盗用边界"); set_run_font(r, SONGTI, TNR, PT_XIAOSI, bold=True)
                in_chapter = "摘要_SKIP"
                continue
            if "致" in title and "谢" in title:
                continue
            # Insert TOC between Abstract and first main chapter, as required by the format specification.
            if not toc_inserted:
                new_section(doc, "目    录", "目    录", fmt="upperRoman", start=3)
                insert_toc(doc)
                new_section(doc, "前    言", "前    言", fmt="decimal", start=1)
                add_h1(doc, "前    言", numbered=False)
                for para in PREFACE_FINAL.split("\n"):
                    add_body(doc, para)
                toc_inserted = True
            # Appendix chapters after the seven main chapters are grouped under Appendix A, not numbered as chapters 8-12.
            if chapter_no >= 7:
                if not in_chapter or not str(in_chapter).startswith("附录A"):
                    new_section(doc, "附录A 补充材料")
                    add_h1(doc, "附录A  补充材料", numbered=False)
                    in_chapter = "附录A"
                    appendix_sec_no = 0
                try:
                    appendix_sec_no += 1
                except UnboundLocalError:
                    appendix_sec_no = 1
                add_appendix_h2(doc, title, appendix_sec_no)
                continue
            # Main numbered chapter.
            chapter_no += 1
            sec_no = sub_no = fig_no = tab_no = eq_no = 0
            new_section(doc, title)
            add_h1(doc, title, numbered=True, chapter_no=chapter_no)
            in_chapter = title
            continue

        if typ == "section":
            # Insert TOC between abstract and preface/ch1 if seeing first main section? Easier: when section title is 研究背景 in Ch1, we've already started Ch1.
            sec_no += 1
            sub_no = 0
            add_h2(doc, text, max(chapter_no, 1), sec_no)
            # Place figures and tables immediately after the relevant textual section heading.
            if chapter_no == 1 and "研究背景" in text:
                fig_no += 1; add_figure(doc, chapter_no, fig_no, "fig01_pipeline_overview.png", "训练数据溯源框架总览")
            if chapter_no == 4 and "残差保留注入" in text:
                fig_no += 1; add_figure(doc, chapter_no, fig_no, "fig02_residual_vs_old.png", "残差注入与旧版 decode-replace 的质量对比")
                fig_no += 1; add_figure(doc, chapter_no, fig_no, "fig03_wm_before_after.png", "干净图、水印图与放大残差示例")
            if chapter_no == 5 and "部分盗用" in text:
                fig_no += 1; add_figure(doc, chapter_no, fig_no, "fig11_n_audit_scaling.png", "审计预算标度与经验 transfer law")
            if chapter_no == 6 and "核心审计" in text:
                tab_no += 1; add_table(doc, chapter_no, tab_no, "主审计结果与协议对齐基线节选", *select_csv_rows(TABLE_DIR / "table_02_baseline_protocol_aligned.csv", ["dataset","method","protocol","auc","tpr_at_fpr_001","tpr_at_fpr_005"], 8))
            if chapter_no == 6 and "部分盗用边界" in text:
                fig_no += 1; add_figure(doc, chapter_no, fig_no, "fig09_headline_sota_boundary.png", "低水印率 SOTA 边界热图")
                fig_no += 1; add_figure(doc, chapter_no, fig_no, "fig13_dual_boundary.png", "三段可行域边界")
                tab_no += 1; add_table(doc, chapter_no, tab_no, "低水印率可行域节选", *select_csv_rows(TABLE_DIR / "table_11_headline_sota_with_fillna.csv", ["dataset","n_ft","wr_target","AUC","TPR_at_1pct_FPR","TPR_at_5pct_FPR","best_detector"], 8))
            if chapter_no == 6 and "多用户" in text:
                fig_no += 1; add_figure(doc, chapter_no, fig_no, "fig05_multiuser_attribution.png", "多用户所有权与用户归属")
                tab_no += 1; add_table(doc, chapter_no, tab_no, "多用户归属节选", *select_csv_rows(TABLE_DIR / "table_21_multiuser_attribution.csv", ["dataset","scenario","ownership_auc","per_user_mean_auc","per_user_sparse_auc"], 8))
            if chapter_no == 6 and "鲁棒性" in text:
                fig_no += 1; add_figure(doc, chapter_no, fig_no, "fig06_finetune_wbench.png", "FineTune-WBench 攻击鲁棒性")
                fig_no += 1; add_figure(doc, chapter_no, fig_no, "fig07_waves_family_ranking.png", "WAVES 攻击族鲁棒性排序")
                tab_no += 1; add_table(doc, chapter_no, tab_no, "FineTune-WBench 攻击鲁棒性节选", *select_csv_rows(TABLE_DIR / "table_03_finetune_wbench.csv", ["dataset","attack","auc","tpr_at_fpr_001","tpr_at_fpr_005","t_statistic"], 8))
            if chapter_no == 6 and "协议对齐" in text:
                fig_no += 1; add_figure(doc, chapter_no, fig_no, "fig08_baseline_protocol_aligned.png", "协议对齐基线对比")
            if chapter_no == 6 and "消融" in text:
                fig_no += 1; add_figure(doc, chapter_no, fig_no, "fig12_v_erasure_ablation.png", "载体擦除消融")
            if chapter_no == 6 and "训练" in text:
                fig_no += 1; add_figure(doc, chapter_no, fig_no, "fig10_step_convergence.png", "训练步数收敛曲线")
            continue
        if typ == "subsection":
            sub_no += 1
            add_h3(doc, text, max(chapter_no, 1), max(sec_no, 1), sub_no)
            continue
        if typ == "equation":
            eq_no += 1
            add_equation(doc, text, max(chapter_no, 1), eq_no)
            continue
        if typ == "body":
            if in_chapter in {"摘要_SKIP", "ABSTRACT_SKIP"}:
                continue
            add_body(doc, text)
            continue

    print("[4] Inserting references and acknowledgements")
    new_section(doc, "参考文献")
    add_h1(doc, "参考文献", numbered=False)
    for i, ref in enumerate(bib_to_references(), start=1):
        p = doc.add_paragraph()
        r = p.add_run(f"[{i}] {ref}")
        set_run_font(r, SONGTI, TNR, PT_WUHAO)
        set_para_spacing(p, line=1.25, before=0, after=0, first_indent=False)
        p.paragraph_format.left_indent = Pt(18)
        p.paragraph_format.first_line_indent = Pt(-18)

    # If no thanks in source, add it.
    if not any("致" in p.text and "谢" in p.text for p in doc.paragraphs[-20:]):
        new_section(doc, "致谢")
        add_h1(doc, "致    谢", numbered=False)
        add_body(doc, "感谢指导教师赵碧丹老师在本研究过程中给予的悉心指导和耐心帮助。感谢学院提供的实验条件与硬件支持，感谢同学和朋友在代码调试、实验设计和论文审阅中提出的宝贵意见。")

    # Insert TOC field after cover by appending a section at top is not supported simply;
    # create it now at the beginning would require XML reorder. We instead add a note in final report.

    print("[5] Saving")
    doc.save(str(OUT))
    # Verify.
    doc2 = Document(str(OUT))
    cn = sum(len(re.findall(r"[\u4e00-\u9fff]", p.text)) for p in doc2.paragraphs)
    total = sum(len(p.text) for p in doc2.paragraphs)
    pics = len(doc2.element.findall(".//" + qn("wp:inline")))
    tables = len(doc2.tables)
    latex_resid = sum(1 for p in doc2.paragraphs if re.search(r"\\[a-zA-Z]{3,}", p.text))
    h1 = sum(1 for p in doc2.paragraphs if p.style and p.style.name == "Heading 1")
    h2 = sum(1 for p in doc2.paragraphs if p.style and p.style.name == "Heading 2")
    print(f"DONE {OUT}")
    print(f"Chinese chars: {cn}; total chars: {total}; figures: {pics}; tables: {tables}; H1: {h1}; H2: {h2}; latex-residue-paragraphs: {latex_resid}")


if __name__ == "__main__":
    build()
