#!/usr/bin/env python3
"""Generate 表6.x DWBench Table 8 directional comparison as a three-line Word table."""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Pt

OUT = Path("/root/autodl-tmp/watermark2/thesis最终/表6_DWBench_Table8_低水印率对照.docx")

SONG = "宋体"
HEI = "黑体"
TNR = "Times New Roman"

# DWBench Table 8 (Pokémon × SD v1.4 × LoRA), TPR@5%FPR / VSR
DWBENCH = {
    "SIREN†": {
        "0.50": ("100.0", "1.0"),
        "0.20": ("100.0", "1.0"),
        "0.10": ("98.3", "1.0"),
        "0.02": ("68.7", "0.0"),
    },
    "DiagnoB†": {
        "0.50": ("100.0", "1.0"),
        "0.20": ("100.0", "1.0"),
        "0.10": ("99.1", "1.0"),
        "0.02": ("35.3", "0.0"),
    },
    "DwtWM†": {
        "0.50": ("95.2", "1.0"),
        "0.20": ("81.4", "1.0"),
        "0.10": ("77.8", "1.0"),
        "0.02": ("38.1", "0.0"),
    },
    "AdvWM†": {
        "0.50": ("99.2", "1.0"),
        "0.20": ("96.5", "1.0"),
        "0.10": ("94.7", "1.0"),
        "0.02": ("19.3", "0.0"),
    },
}

# Residual LSR on Pokémon (table_11_headline_sota + pokemon_lowwr_v2_finish SUMMARY)
# TPR@5%FPR from open-world calibrated best detector; VSR from 3-trial sweep summary.
OURS = {
    "0.50": ("100.0", "1.0"),
    "0.20": ("100.0", "1.0"),
    "0.10": ("100.0", "0.0"),
    "0.02": ("99.0", "1.0"),  # aligned n_ft=600 setting; see table note
}

WR_COLS = ["0.50", "0.20", "0.10", "0.02"]
WR_LABELS = ["50%", "20%", "10%", "2%"]


def set_run_font(run, cn: str, en: str, size_pt: float, bold: bool = False) -> None:
    run.font.name = en
    run.font.size = Pt(size_pt)
    run.font.bold = bold
    r = run._element
    rPr = r.get_or_add_rPr()
    rFonts = OxmlElement("w:rFonts")
    rFonts.set(qn("w:ascii"), en)
    rFonts.set(qn("w:hAnsi"), en)
    rFonts.set(qn("w:eastAsia"), cn)
    old = rPr.find(qn("w:rFonts"))
    if old is not None:
        rPr.remove(old)
    rPr.insert(0, rFonts)


def set_three_line_table(table) -> None:
    """Academic three-line table: top/bottom + header underline, 0.5 pt each."""
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl = table._tbl
    tblPr = tbl.find(qn("w:tblPr"))
    if tblPr is None:
        tblPr = parse_xml(f"<w:tblPr {nsdecls('w')}/>")
        tbl.insert(0, tblPr)

    borders = parse_xml(
        f"<w:tblBorders {nsdecls('w')}>"
        '<w:top w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '<w:bottom w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '<w:left w:val="none" w:sz="0" w:space="0" w:color="000000"/>'
        '<w:right w:val="none" w:sz="0" w:space="0" w:color="000000"/>'
        '<w:insideH w:val="none" w:sz="0" w:space="0" w:color="000000"/>'
        '<w:insideV w:val="none" w:sz="0" w:space="0" w:color="000000"/>'
        "</w:tblBorders>"
    )
    old = tblPr.find(qn("w:tblBorders"))
    if old is not None:
        tblPr.remove(old)
    tblPr.append(borders)

    if table.rows:
        for cell in table.rows[0].cells:
            tcPr = cell._tc.get_or_add_tcPr()
            old_b = tcPr.find(qn("w:tcBorders"))
            if old_b is not None:
                tcPr.remove(old_b)
            tcPr.append(
                parse_xml(
                    f'<w:tcBorders {nsdecls("w")}>'
                    '<w:bottom w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
                    "</w:tcBorders>"
                )
            )


def set_cell(cell, text: str, bold: bool = False) -> None:
    cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.text = ""
    r = p.add_run(text)
    set_run_font(r, SONG, TNR, 10.5, bold=bold)


def fmt_pair(tpr: str, vsr: str) -> str:
    return f"{tpr} / {vsr}"


def build_doc() -> None:
    doc = Document()

    # Intro paragraph
    intro = doc.add_paragraph()
    intro.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    t = (
        "DWBench（Ren 等，2026）正文主表以 Pokémon 数据集与 Stable Diffusion v1.4 + LoRA "
        "为基本设置，对 10 个一比特方法在 WR∈{0.5, 0.2, 0.1, 0.02} 上作系统扫描。"
        "表 6.X 在相近协议下将本文结果与其报告的代表性强基线并列，统一报告 TPR@5%FPR 与 "
        "VSR（5 次独立重复；本文 WR=50%/20%/10% 列为 3 次重复）。"
        "带 † 的数字直接引自 DWBench Table 8，采用其检测协议；本文行采用统一开放世界校准协议。"
        "该段仅作方向性对照，不构成严格同协议最优性证明。"
    )
    r = intro.add_run(t)
    set_run_font(r, SONG, TNR, 12)

    # Table title
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cr = cap.add_run("表6.X  与 DWBench Table 8 的低水印率方向性对照（Pokémon × SD v1.4 × LoRA）")
    set_run_font(cr, HEI, TNR, 10.5, bold=True)

    headers = ["方法", "检测协议"] + [
        f"WR={lab}\nTPR@5%FPR / VSR" for lab in WR_LABELS
    ]
    rows = []
    for method, cells in DWBENCH.items():
        rows.append(
            [method, "DWBench Table 8"]
            + [fmt_pair(*cells[w]) for w in WR_COLS]
        )
    rows.append(
        ["Residual LSR（本文）", "本文统一协议"]
        + [fmt_pair(*OURS[w]) for w in WR_COLS]
    )

    table = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    set_three_line_table(table)
    for j, h in enumerate(headers):
        set_cell(table.cell(0, j), h, bold=True)
    for i, row in enumerate(rows, start=1):
        for j, val in enumerate(row):
            bold = j == 0 and "本文" in val
            set_cell(table.cell(i, j), val, bold=bold)

    note = doc.add_paragraph()
    note.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    nr = note.add_run(
        "注：† 表示数值引自 Ren 等（2026）Table 8（Pokémon × SD v1.4 × LoRA）。"
        "本文 WR=50%/20%/10% 的 TPR@5%FPR 来自 Pokémon、n_ft=1000 的开放世界校准复测；"
        "VSR 来自同设置三次微调重复中 AUC 阈值判决的成功率。"
        "WR=2% 一列本文 TPR@5%FPR=99.0% 引自 n_ft=600 的同类低水印率复测（与 DWBench 最难档位对应）；"
        "SIREN 与 DiagnoB 仍采用 DWBench 原生检测协议，与本文协议存在实现差异，"
        "故仅用于说明低水印率区间的相对趋势，而非严格同协议排序。"
    )
    set_run_font(nr, SONG, TNR, 9)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    build_doc()
