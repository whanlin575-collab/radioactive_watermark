#!/usr/bin/env python3
"""Build thesis docx by:
1. Opening 毕设格式终稿.docx (preserving cover pages 0-8)
2. Stripping LaTeX from thesis_combined.tex to get plain Chinese text
3. Writing all content with proper CUP formatting into the docx

Format:
  Chapter (Heading 1): 黑体 15pt 1.5x centered, after 11pt
  Section (Heading 2): 黑体 14pt 1.5x, before 6pt
  Subsection (Heading 3): 黑体 12pt 1.5x, before 6pt
  Body (Normal): 宋体/TNR 12pt 1.25x, first-line indent 24pt
  Page: A4, 30/20/30/20 mm
"""
from __future__ import annotations
import re, copy
from pathlib import Path
from docx import Document
from docx.shared import Pt, Mm, Cm, Emu
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn, nsdecls
from docx.oxml import parse_xml

THESIS_DIR = Path(__file__).parent
TEX_PATH = THESIS_DIR / "thesis_combined.tex"
DOCX_TEMPLATE = THESIS_DIR / "毕设格式终稿.docx"
OUT_PATH = THESIS_DIR / "thesis_combined.docx"
FIG_DIR = Path("/root/autodl-tmp/final_table_picture/opening_snapshot/figures")

COVER_END = 9  # paragraphs 0-8 are cover; paragraph 9 onwards gets replaced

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


def set_spacing(para, line_mult, before_pt=None, after_pt=None):
    pPr = para._element.get_or_add_pPr()
    spacing = pPr.find(qn("w:spacing"))
    if spacing is None:
        spacing = parse_xml(f'<w:spacing {nsdecls("w")}/>')
        pPr.append(spacing)
    spacing.set(qn("w:line"), str(int(line_mult * 240)))
    spacing.set(qn("w:lineRule"), "auto")
    if before_pt is not None:
        spacing.set(qn("w:before"), str(int(before_pt * 20)))
    if after_pt is not None:
        spacing.set(qn("w:after"), str(int(after_pt * 20)))


def add_heading1(doc, text):
    p = doc.add_paragraph(style="Heading 1")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(text)
    r.bold = True
    set_run_font(r, FONT_HEITI, FONT_TIMES, 15)
    set_spacing(p, 1.5, before_pt=0, after_pt=11)
    return p


def add_heading2(doc, text):
    p = doc.add_paragraph(style="Heading 2")
    r = p.add_run(text)
    r.bold = True
    set_run_font(r, FONT_HEITI, FONT_TIMES, 14)
    set_spacing(p, 1.5, before_pt=6, after_pt=0)
    return p


def add_heading3(doc, text):
    p = doc.add_paragraph(style="Heading 3")
    r = p.add_run(text)
    r.bold = True
    set_run_font(r, FONT_HEITI, FONT_TIMES, 12)
    set_spacing(p, 1.5, before_pt=6, after_pt=0)
    return p


def add_body(doc, text):
    p = doc.add_paragraph()
    r = p.add_run(text)
    set_run_font(r, FONT_SONGTI, FONT_TIMES, 12)
    set_spacing(p, 1.25)
    p.paragraph_format.first_line_indent = Pt(24)
    return p


def add_figure(doc, img_path, caption=""):
    if not img_path.exists():
        add_body(doc, f"[图片缺失: {img_path.name}]")
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run()
    r.add_picture(str(img_path), width=Mm(140))
    if caption:
        cp = doc.add_paragraph()
        cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cr = cp.add_run(caption)
        set_run_font(cr, FONT_SONGTI, FONT_TIMES, 10.5)


# --- LaTeX stripping ---

def strip_latex(tex_content: str) -> list[dict]:
    """Parse tex into structured list of {type, text} dicts."""
    lines = tex_content.split("\n")
    result = []
    in_document = False
    skip_until_end = None
    
    for line in lines:
        stripped = line.strip()
        
        if r"\begin{document}" in stripped:
            in_document = True
            continue
        if not in_document:
            continue
        if r"\end{document}" in stripped:
            break
            
        # Skip certain environments
        if skip_until_end:
            if skip_until_end in stripped:
                skip_until_end = None
            continue
        if r"\begin{table}" in stripped or r"\begin{figure}" in stripped:
            skip_until_end = r"\end{table}" if "table" in stripped else r"\end{figure}"
            continue
            
        # Detect structure
        ch_m = re.match(r"\\chapter\*?\{(.+?)\}", stripped)
        sec_m = re.match(r"\\section\*?\{(.+?)\}", stripped)
        sub_m = re.match(r"\\subsection\*?\{(.+?)\}", stripped)
        
        if ch_m:
            result.append({"type": "chapter", "text": clean_text(ch_m.group(1))})
        elif sec_m:
            result.append({"type": "section", "text": clean_text(sec_m.group(1))})
        elif sub_m:
            result.append({"type": "subsection", "text": clean_text(sub_m.group(1))})
        elif stripped.startswith(r"\includegraphics"):
            fig_m = re.search(r"\{([^}]+)\}", stripped)
            if fig_m:
                result.append({"type": "figure", "text": fig_m.group(1)})
        elif stripped.startswith(r"\caption"):
            cap_m = re.search(r"\{(.+)\}", stripped)
            if cap_m:
                result.append({"type": "caption", "text": clean_text(cap_m.group(1))})
        elif stripped and not stripped.startswith("\\") and not stripped.startswith("%"):
            cleaned = clean_text(stripped)
            if cleaned and len(cleaned) > 2:
                result.append({"type": "body", "text": cleaned})
        elif stripped.startswith(r"\textbf{"):
            cleaned = clean_text(stripped)
            if cleaned:
                result.append({"type": "body", "text": cleaned})
    
    return result


def clean_text(s: str) -> str:
    """Remove LaTeX commands, keep readable text."""
    s = re.sub(r"\\\\", " ", s)
    s = re.sub(r"\\textbf\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\textit\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\emph\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\cite\{[^}]*\}", "", s)
    s = re.sub(r"\\cite\[[^\]]*\]\{[^}]*\}", "", s)
    s = re.sub(r"\\ref\{[^}]*\}", "X", s)
    s = re.sub(r"\\label\{[^}]*\}", "", s)
    s = re.sub(r"\\eqref\{[^}]*\}", "(X)", s)
    s = re.sub(r"\$([^$]+)\$", r"\1", s)
    s = re.sub(r"\\[a-zA-Z]+\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\[a-zA-Z]+", "", s)
    s = re.sub(r"[{}]", "", s)
    s = re.sub(r"\s+", " ", s)
    s = s.replace("~", " ").replace("\\,", " ").replace("\\;", " ")
    s = s.replace("\\quad", " ").replace("\\qquad", "  ")
    return s.strip()


def build():
    print("[1] Loading template docx...")
    doc = Document(str(DOCX_TEMPLATE))
    
    print(f"[2] Removing paragraphs after cover (keeping first {COVER_END})...")
    body = doc.element.body
    paras = body.findall(qn("w:p"))
    for p in paras[COVER_END:]:
        body.remove(p)
    # Also remove tables that might be in the body
    for tbl in body.findall(qn("w:tbl")):
        body.remove(tbl)
    
    print("[3] Parsing thesis_combined.tex...")
    tex = TEX_PATH.read_text(encoding="utf-8")
    elements = strip_latex(tex)
    print(f"    Parsed {len(elements)} elements")
    
    print("[4] Writing content to docx...")
    chapter_count = 0
    for elem in elements:
        t = elem["type"]
        text = elem["text"]
        
        if t == "chapter":
            chapter_count += 1
            doc.add_page_break()
            add_heading1(doc, text)
        elif t == "section":
            add_heading2(doc, text)
        elif t == "subsection":
            add_heading3(doc, text)
        elif t == "figure":
            stem = Path(text).stem
            img = FIG_DIR / (stem + ".png")
            if not img.exists():
                img = FIG_DIR / (stem + ".pdf")
            if img.exists() and img.suffix == ".png":
                add_figure(doc, img)
            else:
                add_body(doc, f"[图: {stem}]")
        elif t == "caption":
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(text)
            set_run_font(r, FONT_SONGTI, FONT_TIMES, 10.5)
        elif t == "body":
            add_body(doc, text)
    
    # Add 致谢
    doc.add_page_break()
    add_heading1(doc, "致  谢")
    add_body(doc, "感谢指导教师赵碧丹老师在本研究过程中给予的悉心指导和耐心帮助。感谢中国石油大学（北京）机械与储运工程学院提供的实验条件和学术支持。感谢所有在研究中给予帮助的同学和朋友。")
    
    print(f"[5] Saving to {OUT_PATH}...")
    doc.save(str(OUT_PATH))
    
    # Verify
    size_kb = OUT_PATH.stat().st_size / 1024
    print(f"[DONE] {OUT_PATH.name}: {size_kb:.0f} KB, {chapter_count} chapters")
    
    # Count characters
    doc2 = Document(str(OUT_PATH))
    total_chars = sum(len(p.text) for p in doc2.paragraphs)
    print(f"       Total characters: {total_chars}")


if __name__ == "__main__":
    build()
