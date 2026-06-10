#!/usr/bin/env python3
from __future__ import annotations
import re, csv
from pathlib import Path
from docx import Document
from docx.shared import Pt, Cm, Mm
from docx.enum.section import WD_SECTION_START
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import parse_xml
from docx.oxml.ns import qn, nsdecls

ROOT = Path('/root/autodl-tmp/watermark2/thesis')
TEX = ROOT/'thesis_combined.tex'
TEMPLATE = ROOT/'毕设格式终稿.docx'
OUT = ROOT/'thesis_combined.docx'
FIG = Path('/root/autodl-tmp/final_table_picture/opening_snapshot/figures')
TAB = Path('/root/autodl-tmp/final_table_picture/opening_snapshot/tables')
COVER_END = 9
HEITI='黑体'; SONG='宋体'; TNR='Times New Roman'; ARIAL='Arial'
XIAOSAN=Pt(15); SIHAO=Pt(14); XIAOSI=Pt(12); WUHAO=Pt(10.5)
SCHOOL='中国石油大学（北京）本科毕业设计（论文）'

CN_ABSTRACT = '''文生图扩散模型已成为个性化生成的主流工具，但其低成本 LoRA 微调能力也使训练数据来源审计和版权归属面临现实风险。本文研究仅在黑盒查询条件下，如何判断一个可疑潜扩散模型是否使用过带私钥水印的受保护训练图像。与 Tree-Ring、StableSignature 等生成图水印不同，本文关注训练数据溯源：水印信号必须穿过 VAE 编码、LoRA 微调、扩散采样和 VAE 解码，最终表现为生成分布在私钥载体方向上的统计偏移。\n\n本文提出 Residual LSR 框架。方法上，先在潜空间中构造谱载体，并采用残差保留注入以避免 VAE 重建误差；随后在微调目标中引入修正噪声目标和显式水印偏置，使 LoRA 模型能够吸收输入无关的载体偏移；审计阶段通过黑盒生成图像的 latent 投影分数完成统计检验。理论上，本文给出 Gaussian score 假设下的审计预算必要下界，并对样本相关性给出有效样本量修正；同时将水印率 rho、训练集规模 n_ft 和查询预算 n_audit 统一纳入经验可审计区域。\n\n实验覆盖 CelebA-HQ、Pokemon、WikiArt 三个数据集和 Stable Diffusion v1-4/v1-5 底座。完整水印率下检测 AUC 均不低于 0.94；rank 8--256 的 LoRA 消融显示载体吸收稳定；已知载体擦除会使 AUC 降至 0.001，证明私钥载体是必要安全条件；低水印率实验显示 n_wm 是重要控制变量，但 5 和 100 只是当前协议下的经验参考线，不是类似临界雷诺数的公认相变常数。白盒审计进一步表明，本文可安全主张“条件性必要下界 + 经验校准 transfer law + 经验 operating regimes”，而不声称闭式充分理论、单一 universal exponent 或 all-LDM 普适定理。'''
EN_ABSTRACT = '''Text-to-image latent diffusion models have become a common tool for personalized generation, while low-cost LoRA fine-tuning creates practical risks for training-data misuse and copyright disputes. This thesis studies whether a suspicious latent diffusion model can be audited, under strictly black-box access, to determine whether it was fine-tuned on a protected set of privately watermarked training images. Unlike image-level generation watermarks such as Tree-Ring or StableSignature, the goal here is training-data provenance: the watermark must pass through VAE encoding, LoRA optimization, diffusion sampling, and VAE decoding, and finally appear as a statistical shift along a secret carrier direction in generated latents.\n\nWe propose Residual LSR. The method constructs a spectral carrier in latent space, injects the watermark through residual-preserving perturbations to avoid VAE reconstruction artifacts, and introduces a modified noise target together with explicit watermark bias injection during LoRA fine-tuning. At audit time, the verifier queries the suspect model, encodes generated images back to latents, and tests their projection scores along the secret carrier. Theoretically, we derive a necessary audit-budget lower bound under Gaussian iid score assumptions, provide an effective-sample-size correction for correlated samples, and describe the empirical feasibility boundary jointly in terms of watermark rate, fine-tuning set size, and audit query budget.\n\nExperiments are conducted on CelebA-HQ, Pokemon, and WikiArt with Stable Diffusion v1-4/v1-5 backbones. Under full watermark rate, AUC is at least 0.94 across datasets. Rank ablation from 8 to 256 shows stable carrier absorption. Known-carrier erasure reduces AUC to 0.001, confirming that the secret carrier is a necessary security condition. Low-watermark-rate experiments reveal a three-zone boundary: n_wm<5 is empirically impossible, 5<=n_wm<100 is a transition region, and n_wm>=100 is reliable. The white-box audit supports a precise claim: the framework provides a conditional necessary lower bound and an empirically calibrated transfer law, but not a closed-form sufficient theorem, universal exponent, or all-LDM guarantee.'''
PREFACE = '''近年来，生成式人工智能快速发展，潜扩散模型已经成为文本到图像生成的主流架构。Stable Diffusion 等开源基础模型降低了图像生成系统的使用门槛，而 LoRA 等参数高效微调技术又进一步降低了定制模型的训练成本。一个下游用户只需要数百张图像和有限算力，就可以把公开基础模型适配到某个特定画风、品牌形象、人物特征或商业图库风格。这种技术便利带来了新的版权风险：数据所有者很难证明下游模型是否使用过自己的图像训练。\n\n传统版权保护通常面向文件本身。文件指纹、数字水印、访问日志和图像相似性比对都假设被侵权对象仍以某种可见或可还原的形式存在。但在模型训练场景中，图像不会被原样保存在模型中，而是通过优化过程被压缩进模型参数。下游模型生成的新图像也不一定与原训练图像逐像素相似，因此依赖内容相似性难以形成稳定证据。对于扩散模型，这个问题更复杂：训练图像先被 VAE 编码到潜空间，训练损失发生在带噪 latent 上，LoRA 只更新低秩适配器，最终审计方看到的又是重新采样生成的图像。水印要在这样的长信道中存活，本质上已不是普通图像水印问题。\n\n本文的研究目标是构建一种训练数据溯源框架，使数据所有者能在发布图像前植入不可感知、私钥控制的放射性信号，并在之后仅凭黑盒查询判断某个可疑模型是否使用过这些图像微调。本文强调白盒审计和诚实边界：能够证明的只写成定理，依赖实验校准的只写成经验规律，仍未覆盖的 full fine-tuning、DiffPure、SDXL 等情形明确列入局限。这样的写法避免把工程效果包装成无条件理论，也让后续研究能够直接沿着未封口问题继续推进。\n\n全文围绕“信号注入—模型吸收—统计检测—边界刻画”四条主线展开。首先回顾扩散模型、LoRA 和数据集水印相关工作；随后给出威胁模型和审计协议；接着提出 Residual LSR 方法；再给出必要下界和经验 transfer law；最后通过多数据集、多攻击、多用户和低水印率实验验证该框架的有效性与边界。'''

def set_run_font(run, cn=SONG, en=TNR, size=XIAOSI, bold=False):
    run.font.name=en; run.font.size=size; run.bold=bold
    rpr=run._element.get_or_add_rPr(); rf=rpr.find(qn('w:rFonts'))
    if rf is None:
        rf=parse_xml(f'<w:rFonts {nsdecls("w")} w:eastAsia="{cn}" w:ascii="{en}" w:hAnsi="{en}"/>'); rpr.insert(0,rf)
    else:
        rf.set(qn('w:eastAsia'),cn); rf.set(qn('w:ascii'),en); rf.set(qn('w:hAnsi'),en)

def set_spacing(p,line=1.25,before=0,after=0,indent=True):
    pf=p.paragraph_format; pf.line_spacing=line; pf.space_before=Pt(before); pf.space_after=Pt(after)
    if indent: pf.first_line_indent=Pt(24)

def enable_odd_even(doc):
    settings=doc.settings.element
    if settings.find(qn('w:evenAndOddHeaders')) is None:
        settings.append(parse_xml(f'<w:evenAndOddHeaders {nsdecls("w")}/>'))

def set_page_num(section, fmt='decimal', start=None):
    sectPr=section._sectPr; old=sectPr.find(qn('w:pgNumType'))
    if old is not None: sectPr.remove(old)
    attrs=f'w:fmt="{fmt}"'
    if start is not None: attrs += f' w:start="{start}"'
    sectPr.append(parse_xml(f'<w:pgNumType {nsdecls("w")} {attrs}/>'))

def add_page_field(paragraph):
    paragraph.alignment=WD_ALIGN_PARAGRAPH.CENTER
    r=paragraph.add_run(); r._element.append(parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="begin"/>'))
    r=paragraph.add_run(); r._element.append(parse_xml(f'<w:instrText {nsdecls("w")} xml:space="preserve"> PAGE </w:instrText>'))
    r=paragraph.add_run(); r._element.append(parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="end"/>'))
    for run in paragraph.runs: set_run_font(run, SONG, ARIAL, WUHAO)

def set_section(section, header_even, header_odd=SCHOOL, footer=True, fmt='decimal', start=None):
    section.top_margin=Cm(3); section.bottom_margin=Cm(3); section.left_margin=Cm(3); section.right_margin=Cm(3)
    section.header_distance=Cm(2); section.footer_distance=Cm(2)
    for hdr,text in [(section.header,header_odd),(section.even_page_header,header_even)]:
        hdr.is_linked_to_previous=False
        p=hdr.paragraphs[0] if hdr.paragraphs else hdr.add_paragraph(); p.clear(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
        r=p.add_run(text); set_run_font(r,HEITI,TNR,WUHAO,True)
    for ftr in [section.footer, section.even_page_footer]:
        ftr.is_linked_to_previous=False
        p=ftr.paragraphs[0] if ftr.paragraphs else ftr.add_paragraph(); p.clear()
        if footer: add_page_field(p)
    set_page_num(section,fmt,start)

def new_sec(doc, even, odd=SCHOOL, fmt='decimal', start=None):
    sec=doc.add_section(WD_SECTION_START.NEW_PAGE); set_section(sec,even,odd,True,fmt,start); return sec

def h1(doc,text,number=None):
    p=doc.add_paragraph(style='Heading 1'); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    title=f'第{number}章  {text}' if number else text
    r=p.add_run(title); set_run_font(r,HEITI,TNR,XIAOSAN,True); set_spacing(p,1.5,0,11,False); return p

def h2(doc,text,ch,sec):
    p=doc.add_paragraph(style='Heading 2'); r=p.add_run(f'{ch}.{sec}  {text}'); set_run_font(r,HEITI,TNR,SIHAO,True); set_spacing(p,1.5,6,0,False)

def h3(doc,text,ch,sec,sub):
    p=doc.add_paragraph(style='Heading 3'); r=p.add_run(f'{ch}.{sec}.{sub}  {text}'); set_run_font(r,HEITI,TNR,XIAOSI,True); set_spacing(p,1.5,6,0,False)

def body(doc,text):
    if not text.strip(): return
    p=doc.add_paragraph(); r=p.add_run(text.strip()); set_run_font(r,SONG,TNR,XIAOSI); set_spacing(p,1.25,0,0,True)

def eq(doc,text,ch,no):
    p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    text=re.sub(r'\\label\{[^}]*\}','',text).strip(); text=re.sub(r'\s+',' ',text)
    r=p.add_run(text); set_run_font(r,TNR,TNR,XIAOSI)
    r=p.add_run(f'    ({ch}.{no})'); set_run_font(r,TNR,TNR,XIAOSI); set_spacing(p,1.25,6,6,False)

def cap_fig(doc,ch,no,img,title):
    path=FIG/img
    if path.exists():
        p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; r=p.add_run(); r.add_picture(str(path), width=Mm(140 if path.stat().st_size<600000 else 125))
    p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; r=p.add_run(f'图{ch}.{no}  {title}'); set_run_font(r,HEITI,ARIAL,WUHAO,True); set_spacing(p,1.25,0,6,False)

def set_cell(cell,text,bold=False):
    cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER; p=cell.paragraphs[0]; p.text=''; p.alignment=WD_ALIGN_PARAGRAPH.CENTER; r=p.add_run(str(text)); set_run_font(r,SONG,TNR,WUHAO,bold)

def three_line(table):
    table.alignment=WD_TABLE_ALIGNMENT.CENTER; tblPr=table._tbl.find(qn('w:tblPr')) or parse_xml(f'<w:tblPr {nsdecls("w")}/>')
    if table._tbl.find(qn('w:tblPr')) is None: table._tbl.insert(0,tblPr)
    old=tblPr.find(qn('w:tblBorders'))
    if old is not None: tblPr.remove(old)
    tblPr.append(parse_xml(f'<w:tblBorders {nsdecls("w")}><w:top w:val="single" w:sz="4" w:space="0" w:color="000000"/><w:bottom w:val="single" w:sz="4" w:space="0" w:color="000000"/><w:left w:val="none"/><w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/></w:tblBorders>'))
    for cell in table.rows[0].cells:
        tcPr=cell._tc.get_or_add_tcPr(); old=tcPr.find(qn('w:tcBorders'))
        if old is not None: tcPr.remove(old)
        tcPr.append(parse_xml(f'<w:tcBorders {nsdecls("w")}><w:bottom w:val="single" w:sz="4" w:space="0" w:color="000000"/></w:tcBorders>'))

def table(doc,ch,no,title,headers,rows):
    p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; r=p.add_run(f'表{ch}.{no}  {title}'); set_run_font(r,HEITI,ARIAL,WUHAO,True); set_spacing(p,1.25,6,3,False)
    t=doc.add_table(rows=len(rows)+1, cols=len(headers)); three_line(t)
    for j,h in enumerate(headers): set_cell(t.cell(0,j),h,True)
    for i,row in enumerate(rows,1):
        for j,v in enumerate(row[:len(headers)]): set_cell(t.cell(i,j),v)
    doc.add_paragraph()

def toc(doc):
    p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; r=p.add_run('目    录'); set_run_font(r,HEITI,TNR,XIAOSAN,True); set_spacing(p,1.5,0,11,False)
    p=doc.add_paragraph(); r=p.add_run(); r._element.append(parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="begin"/>'))
    r=p.add_run(); r._element.append(parse_xml(f'<w:instrText {nsdecls("w")} xml:space="preserve"> TOC \\o "1-3" \\h \\z \\u </w:instrText>'))
    r=p.add_run(); r._element.append(parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="separate"/>'))
    r=p.add_run('（在 Word 中右键 → 更新域 → 更新整个目录）'); set_run_font(r,SONG,TNR,XIAOSI)
    r=p.add_run(); r._element.append(parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="end"/>'))

def clean_text(s):
    s=re.sub(r'\\textbf\{([^}]*)\}',r'\1',s); s=re.sub(r'\\emph\{([^}]*)\}',r'\1',s); s=re.sub(r'\\cite\[[^\]]*\]\{[^}]*\}','',s); s=re.sub(r'\\cite\{[^}]*\}','',s); s=re.sub(r'\\ref\{[^}]*\}','X',s); s=re.sub(r'\\eqref\{[^}]*\}','(X)',s); s=re.sub(r'\\label\{[^}]*\}','',s)
    s=s.replace('\\,','').replace('\\;',' ').replace("\\'", "'").replace('\\quad',' ').replace('\\qquad',' ')
    s=re.sub(r'\\[a-zA-Z]+\*?\{([^{}]*)\}',r'\1',s)
    s=re.sub(r'\\(begin|end)\{[^}]*\}','',s)
    return re.sub(r'\s+',' ',s).strip()

def refs():
    bib=(ROOT/'references.bib').read_text(encoding='utf-8'); out=[]
    for block in re.split(r'\n@',bib):
        if 'title' not in block or 'author' not in block: continue
        def f(name):
            m=re.search(name+r'\s*=\s*\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}',block,re.S)
            return re.sub(r'\s+',' ',m.group(1)).replace('{','').replace('}','') if m else ''
        a,t,y,v=f('author'),f('title'),f('year'),f('booktitle') or f('journal') or f('publisher')
        if a and t: out.append(f'{a}. {t}. {v}, {y}.')
    return out[:35]

def parse(full_appendix=True):
    tex=TEX.read_text(encoding='utf-8'); lines=tex.splitlines(); elems=[]; indoc=False; ineq=False; eqbuf=[]; skip=None; appendix=False
    for raw in lines:
        line=raw.strip()
        if r'\begin{document}' in line: indoc=True; continue
        if not indoc: continue
        if r'\end{document}' in line: break
        if r'\appendix' in line: appendix=True; continue
        if line.startswith('%') or not line: continue
        if line.startswith(r'\bibliographystyle') or line.startswith(r'\bibliography') or line.startswith(r'\unifiedheader') or line.startswith(r'\addcontentsline') or line.startswith(r'\renewcommand'): continue
        if skip:
            if skip in line: skip=None
            continue
        if r'\begin{equation}' in line or r'\begin{align' in line: ineq=True; eqbuf=[]; continue
        if ineq:
            if r'\end{equation}' in line or r'\end{align' in line: ineq=False; elems.append({'type':'eq','text':' '.join(eqbuf),'appendix':appendix})
            else: eqbuf.append(line)
            continue
        if r'\begin{figure}' in line: skip=r'\end{figure}'; continue
        if r'\begin{table}' in line or r'\begin{longtable}' in line: skip=r'\end{table}' if 'table}' in line else r'\end{longtable}'; continue
        m=re.match(r'\\chapter\*?\{(.+?)\}',line)
        if m: elems.append({'type':'chapter','text':clean_text(m.group(1)),'appendix':appendix,'star':'*' in line[:20]}); continue
        m=re.match(r'\\section\*?\{(.+?)\}',line)
        if m: elems.append({'type':'section','text':clean_text(m.group(1)),'appendix':appendix}); continue
        m=re.match(r'\\subsection\*?\{(.+?)\}',line)
        if m: elems.append({'type':'subsection','text':clean_text(m.group(1)),'appendix':appendix}); continue
        if line.startswith('\\') and not (line.startswith(r'\textbf') or line.startswith(r'\noindent')): continue
        txt=clean_text(line)
        if len(txt)>3: elems.append({'type':'body','text':txt,'appendix':appendix})
    return elems


def build():
    doc=Document(str(TEMPLATE)); enable_odd_even(doc)
    bodyel=doc.element.body
    for p in bodyel.findall(qn('w:p'))[9:]: bodyel.remove(p)
    for tb in bodyel.findall(qn('w:tbl')): bodyel.remove(tb)
    for sec in doc.sections:
        set_section(sec,'封面','',False,'decimal',None)
    # abstract sections
    new_sec(doc,'摘    要','摘    要','upperRoman',1); h1(doc,'摘    要')
    for para in CN_ABSTRACT.split('\n'):
        if para.strip(): body(doc,para)
    p=doc.add_paragraph(); r=p.add_run('关键词：扩散模型；训练数据溯源；放射性水印；潜空间偏置注入；稀疏混合检测；部分盗用边界'); set_run_font(r,SONG,TNR,XIAOSI,True); set_spacing(p,1.25,0,0,False)
    new_sec(doc,'ABSTRACT','ABSTRACT','upperRoman',2); h1(doc,'ABSTRACT')
    for para in EN_ABSTRACT.split('\n'):
        if para.strip(): body(doc,para)
    p=doc.add_paragraph(); r=p.add_run('Key words: diffusion model; training-data provenance; radioactive watermark; latent bias injection; sparse mixture detection; partial-theft frontier'); set_run_font(r,TNR,TNR,XIAOSI,True); set_spacing(p,1.25,0,0,False)
    new_sec(doc,'目    录','目    录','upperRoman',3); toc(doc)
    new_sec(doc,'前    言','前    言','decimal',1); h1(doc,'前    言')
    for para in PREFACE.split('\n'):
        if para.strip(): body(doc,para)
    elems=parse(); ch=0; secno=0; sub=0; fig=0; tabno=0; eqno=0; in_app=False; app_sec=0; app_sub=0
    figmap={1:[('fig01_pipeline_overview.png','训练数据溯源框架总览')],4:[('fig02_residual_vs_old.png','残差注入与旧版方法的质量对比'),('fig03_wm_before_after.png','干净图、水印图与放大残差示例')],6:[('fig09_headline_sota_boundary.png','低水印率 SOTA 边界'),('fig11_n_audit_scaling.png','审计预算标度'),('fig13_dual_boundary.png','三段可行域边界'),('fig10_step_convergence.png','训练步数收敛'),('fig12_v_erasure_ablation.png','载体擦除消融'),('fig05_multiuser_attribution.png','多用户归属')]} 
    for e in elems:
        if e['type']=='chapter':
            title=e['text']
            if '摘' in title or 'Abstract'==title or 'ABSTRACT'==title or '致' in title: continue
            if e.get('appendix'):
                if not in_app:
                    in_app=True; new_sec(doc,'附录A 补充材料',SCHOOL,'decimal',None); h1(doc,'附录A  补充材料')
                app_sec+=1; app_sub=0; h2(doc,title,0,app_sec); continue
            ch+=1; secno=sub=fig=tabno=eqno=0; new_sec(doc,title,SCHOOL,'decimal',None); h1(doc,title,True,ch)
            for im,cap in figmap.get(ch,[]): fig+=1; cap_fig(doc,ch,fig,im,cap)
            if ch==6:
                tabno+=1; table(doc,ch,tabno,'协议对齐基线对比',*read_csv(TABLE_DIR/'table_02_baseline_protocol_aligned.csv',8))
                tabno+=1; table(doc,ch,tabno,'FineTune-WBench 攻击鲁棒性',*read_csv(TABLE_DIR/'table_03_finetune_wbench.csv',8))
                tabno+=1; table(doc,ch,tabno,'审计预算标度数据节选',*read_csv(TABLE_DIR/'table_23_n_audit_scaling.csv',8))
        elif e['type']=='section':
            if e.get('appendix') or in_app:
                app_sec+=1; app_sub=0; h2(doc,e['text'],0,app_sec)
            else:
                secno+=1; sub=0; h2(doc,e['text'],ch,secno)
        elif e['type']=='subsection':
            if e.get('appendix') or in_app:
                app_sub+=1; h3(doc,e['text'],0,app_sec,app_sub)
            else:
                sub+=1; h3(doc,e['text'],ch,secno,sub)
        elif e['type']=='eq':
            eqno+=1; eq(doc,e['text'],ch if ch else 1,eqno)
        elif e['type']=='body': body(doc,e['text'])
    new_sec(doc,'参考文献',SCHOOL,'decimal',None); h1(doc,'参考文献')
    for i,ref in enumerate(refs(),1):
        p=doc.add_paragraph(); r=p.add_run(f'[{i}] {ref}'); set_run_font(r,SONG,TNR,WUHAO); set_para_spacing(p,1.25,0,0,False); p.paragraph_format.left_indent=Pt(18); p.paragraph_format.first_line_indent=Pt(-18)
    new_sec(doc,'致谢',SCHOOL,'decimal',None); h1(doc,'致    谢')
    for para in ['感谢指导教师赵碧丹老师在本研究过程中给予的悉心指导和耐心帮助。','感谢学院提供的实验条件与硬件支持，感谢同学和朋友在代码调试、实验设计和论文审阅中提出的宝贵意见。','感谢家人一直以来的理解和支持。']:
        body(doc,para)
    doc.save(str(OUT))
    d=Document(str(OUT)); import re as _re
    print('DONE',OUT)
    print('Chinese',sum(len(_re.findall(r'[\u4e00-\u9fff]',p.text)) for p in d.paragraphs),'Total',sum(len(p.text) for p in d.paragraphs),'figs',len(d.element.findall('.//'+qn('wp:inline'))),'tables',len(d.tables),'sections',len(d.sections),'H1',sum(1 for p in d.paragraphs if p.style and p.style.name=='Heading 1'))

def read_csv(path,limit):
    rows=list(csv.reader(open(path)))
    return rows[0], rows[1:1+limit]

if __name__=='__main__': build()
