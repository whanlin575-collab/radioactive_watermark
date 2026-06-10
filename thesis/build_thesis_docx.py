#!/usr/bin/env python3
"""Build thesis_combined.docx from thesis_whitebox_core.md with full CUP formatting.

Format spec (中国石油大学本科毕业设计格式规范):
  Page:        A4, top 30mm, bottom 20mm, left 30mm, right 20mm
  Chapter:     黑体, 小三 (15pt), 1.5x line spacing, before 0, after 11pt, centered
  Section:     黑体, 四号 (14pt), 1.5x line spacing, before 0.5 line, after 0
  Subsection:  黑体, 小四 (12pt), 1.5x line spacing, before 0.5 line, after 0
  Body:        宋体, 小四 (12pt), 1.25x line spacing; Latin: Times New Roman
  Header:      宋体 五号, chapter title on body pages
  Figure cap:  宋体 五号, centered
  TOC:         auto-generated field (refresh in Word)
"""
from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.shared import Pt, Mm, Cm, Emu
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_ORIENT
from docx.oxml.ns import qn, nsdecls
from docx.oxml import parse_xml
import docx.oxml

THESIS_DIR = Path(__file__).parent
MD_PATH = THESIS_DIR / "thesis_whitebox_core.md"
FIG_DIR = Path("/root/autodl-tmp/final_table_picture/opening_snapshot/figures")
OUT_PATH = THESIS_DIR / "thesis_combined.docx"

FONT_HEITI = "黑体"
FONT_SONGTI = "宋体"
FONT_TIMES = "Times New Roman"


def set_run_font(run, cn_font, en_font, size_pt):
    run.font.size = Pt(size_pt)
    run.font.name = en_font
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = parse_xml(f'<w:rFonts {nsdecls("w")} w:eastAsia="{cn_font}"/>')
        rPr.insert(0, rFonts)
    else:
        rFonts.set(qn("w:eastAsia"), cn_font)


def set_paragraph_spacing(para, line_spacing_mult, before_pt=None, after_pt=None):
    pPr = para._element.get_or_add_pPr()
    spacing = pPr.find(qn("w:spacing"))
    if spacing is None:
        spacing = parse_xml(f'<w:spacing {nsdecls("w")}/>')
        pPr.append(spacing)
    spacing.set(qn("w:line"), str(int(line_spacing_mult * 240)))
    spacing.set(qn("w:lineRule"), "auto")
    if before_pt is not None:
        spacing.set(qn("w:before"), str(int(before_pt * 20)))
    if after_pt is not None:
        spacing.set(qn("w:after"), str(int(after_pt * 20)))


def add_chapter_heading(doc, text):
    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = para.add_run(text)
    run.bold = True
    set_run_font(run, FONT_HEITI, FONT_TIMES, 15)
    set_paragraph_spacing(para, 1.5, before_pt=0, after_pt=11)
    para.style = doc.styles["Heading 1"]
    for r in para.runs:
        set_run_font(r, FONT_HEITI, FONT_TIMES, 15)
        r.bold = True
    return para


def add_section_heading(doc, text):
    para = doc.add_paragraph()
    run = para.add_run(text)
    run.bold = True
    set_run_font(run, FONT_HEITI, FONT_TIMES, 14)
    set_paragraph_spacing(para, 1.5, before_pt=6, after_pt=0)
    para.style = doc.styles["Heading 2"]
    for r in para.runs:
        set_run_font(r, FONT_HEITI, FONT_TIMES, 14)
        r.bold = True
    return para


def add_subsection_heading(doc, text):
    para = doc.add_paragraph()
    run = para.add_run(text)
    run.bold = True
    set_run_font(run, FONT_HEITI, FONT_TIMES, 12)
    set_paragraph_spacing(para, 1.5, before_pt=6, after_pt=0)
    para.style = doc.styles["Heading 3"]
    for r in para.runs:
        set_run_font(r, FONT_HEITI, FONT_TIMES, 12)
        r.bold = True
    return para


def add_body_paragraph(doc, text):
    para = doc.add_paragraph()
    run = para.add_run(text)
    set_run_font(run, FONT_SONGTI, FONT_TIMES, 12)
    set_paragraph_spacing(para, 1.25)
    para.paragraph_format.first_line_indent = Pt(24)
    return para


def add_figure(doc, img_path, caption=""):
    if not img_path.exists():
        add_body_paragraph(doc, f"[图片缺失: {img_path.name}]")
        return
    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = para.add_run()
    run.add_picture(str(img_path), width=Mm(150))
    if caption:
        cap_para = doc.add_paragraph()
        cap_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap_run = cap_para.add_run(caption)
        set_run_font(cap_run, FONT_SONGTI, FONT_TIMES, 10.5)


def add_page_break(doc):
    doc.add_page_break()


def insert_toc(doc):
    """Insert a TOC field code that Word will render on open/refresh."""
    para = doc.add_paragraph()
    run = para.add_run()
    fldChar1 = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="begin"/>')
    run._element.append(fldChar1)
    run2 = para.add_run()
    instrText = parse_xml(
        f'<w:instrText {nsdecls("w")} xml:space="preserve"> TOC \\o "1-3" \\h \\z \\u </w:instrText>'
    )
    run2._element.append(instrText)
    run3 = para.add_run()
    fldChar2 = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="separate"/>')
    run3._element.append(fldChar2)
    run4 = para.add_run("（请在 Word 中右键更新目录）")
    set_run_font(run4, FONT_SONGTI, FONT_TIMES, 12)
    run5 = para.add_run()
    fldChar3 = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="end"/>')
    run5._element.append(fldChar3)


def set_page_margins(section):
    section.top_margin = Mm(30)
    section.bottom_margin = Mm(20)
    section.left_margin = Mm(30)
    section.right_margin = Mm(20)


def set_header(section, text):
    header = section.header
    header.is_linked_to_previous = False
    if header.paragraphs:
        para = header.paragraphs[0]
    else:
        para = header.add_paragraph()
    para.text = ""
    run = para.add_run(text)
    set_run_font(run, FONT_SONGTI, FONT_TIMES, 10.5)
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER


def build():
    doc = Document()

    section = doc.sections[0]
    set_page_margins(section)
    section.page_width = Mm(210)
    section.page_height = Mm(297)

    # ---- Cover page ----
    for _ in range(4):
        doc.add_paragraph()
    title_para = doc.add_paragraph()
    title_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title_run = title_para.add_run("面向潜扩散模型的放射性追踪水印框架")
    set_run_font(title_run, FONT_HEITI, FONT_TIMES, 22)
    title_run.bold = True

    subtitle_para = doc.add_paragraph()
    subtitle_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub_run = subtitle_para.add_run("谱载体优化、修正噪声目标与显式偏置注入")
    set_run_font(sub_run, FONT_HEITI, FONT_TIMES, 16)

    for _ in range(6):
        doc.add_paragraph()

    info_lines = [
        ("学院名称", "机械与储运工程学院"),
        ("专业名称", "过程装备与控制工程"),
        ("学生姓名", "王瀚林"),
        ("指导教师", "赵碧丹老师"),
    ]
    for label, value in info_lines:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(f"{label}：{value}")
        set_run_font(r, FONT_SONGTI, FONT_TIMES, 14)

    add_page_break(doc)

    # ---- Header for body pages ----
    set_header(section, "中国石油大学（北京）本科毕业设计(论文)")

    # ---- TOC placeholder ----
    toc_title = doc.add_paragraph()
    toc_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    toc_run = toc_title.add_run("目  录")
    set_run_font(toc_run, FONT_HEITI, FONT_TIMES, 15)
    toc_run.bold = True
    insert_toc(doc)
    add_page_break(doc)

    # ---- Parse markdown and write content ----
    md_text = MD_PATH.read_text(encoding="utf-8")
    lines = md_text.split("\n")

    img_re = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
    chapter_count = 0

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue

        if stripped.startswith("# "):
            chapter_count += 1
            add_page_break(doc)
            title = stripped[2:].strip()
            if not title.startswith("第") and chapter_count > 1:
                title = f"第{chapter_count - 1}章 {title}"
            add_chapter_heading(doc, title)
        elif stripped.startswith("## "):
            title = stripped[3:].strip()
            add_section_heading(doc, title)
        elif stripped.startswith("### "):
            title = stripped[4:].strip()
            add_subsection_heading(doc, title)
        elif img_re.match(stripped):
            m = img_re.match(stripped)
            caption = m.group(1)
            filename = m.group(2)
            stem = Path(filename).stem
            img_path = FIG_DIR / (stem + ".png")
            if not img_path.exists():
                img_path = FIG_DIR / filename
            add_figure(doc, img_path, caption)
        else:
            add_body_paragraph(doc, stripped)

    # ---- Save ----
    doc.save(str(OUT_PATH))
    print(f"[build_thesis_docx] saved {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    build()
