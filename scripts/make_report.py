"""Generate report.docx and report.pdf from report.md.

We do *not* aim to perfectly clone the 软件学报 official Word template (which
relies on proprietary styles).  Instead we produce a clean single-column
document with reasonable Chinese typography that the user can paste into
the official .dot template if pixel-perfect formatting is required.
"""
from __future__ import annotations
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "report"
FIG_DIR = ROOT / "results" / "figures"
MD = REPORT_DIR / "report.md"


def parse_blocks(text: str):
    """Yield (kind, content) blocks. kind in {h1,h2,h3,p,quote,blank}."""
    for raw in text.splitlines():
        line = raw.rstrip()
        if not line.strip():
            yield "blank", ""
        elif line.startswith("# "):
            yield "h1", line[2:].strip()
        elif line.startswith("## "):
            yield "h2", line[3:].strip()
        elif line.startswith("### "):
            yield "h3", line[4:].strip()
        elif line.startswith("> "):
            yield "quote", line[2:].strip()
        elif line.startswith("$$") and line.endswith("$$") and len(line) > 4:
            yield "math", line.strip("$ ").strip()
        else:
            yield "p", line


def strip_md_inline(text: str) -> str:
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"\*(.+?)\*", r"\1", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"<sup>(.+?)</sup>", r"[\1]", text)
    text = re.sub(r"\$\$?(.+?)\$\$?", r"\1", text)
    return text


def build_docx(out_path: Path):
    from docx import Document
    from docx.shared import Pt, Cm, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml.ns import qn
    from docx.oxml import OxmlElement

    def _set_east_asia(run_or_style, font_name: str = "宋体"):
        rpr = run_or_style._element.get_or_add_rPr() if hasattr(run_or_style._element, "get_or_add_rPr") else None
        # styles use _element which is CT_Style; runs use _element which is CT_R
        if rpr is None:
            rpr = run_or_style._element.rPr
            if rpr is None:
                rpr = OxmlElement("w:rPr")
                run_or_style._element.insert(0, rpr)
        rfonts = rpr.find(qn("w:rFonts"))
        if rfonts is None:
            rfonts = OxmlElement("w:rFonts")
            rpr.append(rfonts)
        rfonts.set(qn("w:eastAsia"), font_name)

    doc = Document()
    # Page setup ~ A4 single column, narrow margins similar to JOS body
    section = doc.sections[0]
    section.top_margin = Cm(2.5)
    section.bottom_margin = Cm(2.5)
    section.left_margin = Cm(2.5)
    section.right_margin = Cm(2.5)

    # Default body style: Songti SimSun, 10.5pt (五号)
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(10.5)
    _set_east_asia(style, "宋体")

    text = MD.read_text(encoding="utf-8")

    title_para = None
    for kind, content in parse_blocks(text):
        clean = strip_md_inline(content)
        if kind == "h1":
            p = doc.add_paragraph()
            run = p.add_run(clean)
            run.font.size = Pt(16); run.font.bold = True
            _set_east_asia(run, "黑体")
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            title_para = p
        elif kind == "h2":
            p = doc.add_paragraph()
            run = p.add_run(clean)
            run.font.size = Pt(12); run.font.bold = True
            _set_east_asia(run, "黑体")
        elif kind == "h3":
            p = doc.add_paragraph()
            run = p.add_run(clean)
            run.font.size = Pt(10.5); run.font.bold = True
            _set_east_asia(run, "黑体")
        elif kind == "quote":
            p = doc.add_paragraph()
            run = p.add_run(clean)
            run.italic = True
            run.font.color.rgb = RGBColor(0x33, 0x33, 0x33)
            # Try to embed referenced figures
            m = re.search(r"results/figures/([\w\.\-]+\.png)", content)
            if m:
                fig_path = FIG_DIR / m.group(1)
                if fig_path.exists():
                    doc.add_picture(str(fig_path), width=Cm(13))
                    cap = doc.paragraphs[-1]
                    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif kind == "math":
            p = doc.add_paragraph()
            run = p.add_run(clean)
            run.italic = True
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif kind == "p" and clean.strip():
            p = doc.add_paragraph(clean)
            p.paragraph_format.first_line_indent = Pt(21)  # 2字符
        elif kind == "blank":
            pass

    doc.save(str(out_path))
    print(f"[docx] -> {out_path}")


def build_pdf(out_path: Path):
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                    Image as RLImage, PageBreak)
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    # Try registering a CJK font; fall back gracefully.
    cjk_name = "Helvetica"
    for candidate in [
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/Library/Fonts/Songti.ttc",
        "/System/Library/Fonts/Supplemental/Songti.ttc",
    ]:
        try:
            pdfmetrics.registerFont(TTFont("CJK", candidate))
            cjk_name = "CJK"
            break
        except Exception:
            continue

    styles = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=styles["BodyText"],
                          fontName=cjk_name, fontSize=10.5, leading=15,
                          firstLineIndent=21, spaceAfter=2)
    h1 = ParagraphStyle("h1", parent=styles["Title"], fontName=cjk_name,
                        fontSize=16, leading=20, spaceAfter=10, alignment=1)
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], fontName=cjk_name,
                        fontSize=12, leading=16, spaceBefore=8, spaceAfter=4)
    h3 = ParagraphStyle("h3", parent=styles["Heading3"], fontName=cjk_name,
                        fontSize=10.5, leading=14, spaceBefore=4, spaceAfter=2)
    quote = ParagraphStyle("quote", parent=body, textColor="#333333",
                           leftIndent=10, fontName=cjk_name)

    flow = []
    text = MD.read_text(encoding="utf-8")
    for kind, content in parse_blocks(text):
        clean = strip_md_inline(content).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        if kind == "h1":
            flow.append(Paragraph(clean, h1))
        elif kind == "h2":
            flow.append(Paragraph(clean, h2))
        elif kind == "h3":
            flow.append(Paragraph(clean, h3))
        elif kind == "quote":
            flow.append(Paragraph(clean, quote))
            m = re.search(r"results/figures/([\w\.\-]+\.png)", content)
            if m:
                fig = FIG_DIR / m.group(1)
                if fig.exists():
                    flow.append(Spacer(1, 4))
                    flow.append(RLImage(str(fig), width=14 * cm, height=8 * cm,
                                         kind="proportional"))
                    flow.append(Spacer(1, 4))
        elif kind == "math":
            flow.append(Paragraph(f"<i>{clean}</i>", ParagraphStyle(
                "math", parent=body, alignment=1, firstLineIndent=0)))
        elif kind == "p" and clean.strip():
            flow.append(Paragraph(clean, body))
        elif kind == "blank":
            flow.append(Spacer(1, 3))

    doc = SimpleDocTemplate(str(out_path), pagesize=A4,
                            leftMargin=2.5 * cm, rightMargin=2.5 * cm,
                            topMargin=2.5 * cm, bottomMargin=2.5 * cm)
    doc.build(flow)
    print(f"[pdf]  -> {out_path}")


def main():
    REPORT_DIR.mkdir(exist_ok=True, parents=True)
    docx_path = REPORT_DIR / "report.docx"
    pdf_path = REPORT_DIR / "report.pdf"
    try:
        build_docx(docx_path)
    except Exception as e:
        print(f"[docx] FAILED: {e}", file=sys.stderr)
    try:
        build_pdf(pdf_path)
    except Exception as e:
        print(f"[pdf]  FAILED: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
