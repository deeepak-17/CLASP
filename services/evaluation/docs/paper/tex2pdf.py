"""Readable PDF of a P5 .tex section (citations numbered from refs_p5.bib). No LaTeX needed.

Usage (from this folder):  ~/venvs/clasp-gpu/bin/python tex2pdf.py related_work_p5.tex related_work_p5.pdf
For the reference list itself:  ~/venvs/clasp-gpu/bin/python bib2pdf.py refs_p5.bib refs_p5.pdf
This is a reading copy only; the paper itself is compiled from the .tex with LaTeX.
"""
import re
import sys
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import HRFlowable, Paragraph, SimpleDocTemplate, Spacer

HERE = Path(__file__).resolve().parent
_ns: dict = {}
_src = (HERE / "bib2pdf.py").read_text(encoding="utf-8").split("ss = getSampleStyleSheet()")[0]
exec(_src.replace("src, out = sys.argv[1], sys.argv[2]", f"src = {str(HERE / 'refs_p5.bib')!r}; out = None"), _ns)
BIB = {key: fields for _, key, fields in _ns["entries"](_ns["text"])}


def main(tex_path: str, out_path: str) -> None:
    tex = Path(tex_path).read_text(encoding="utf-8")
    body = "\n".join(line for line in tex.splitlines() if not line.lstrip().startswith("%"))
    title = re.search(r"\\subsection\{(.+?)\}", body).group(1)
    body = re.sub(r"\\subsection\{.+?\}|\\label\{.+?\}", "", body)
    order: list[str] = []

    def cite(match):
        nums = []
        for key in match.group(1).split(","):
            key = key.strip()
            if key not in order:
                order.append(key)
            nums.append(str(order.index(key) + 1))
        return " [" + ", ".join(nums) + "]"

    body = re.sub(r"~?\\cite\{([^}]+)\}", cite, body)
    body = re.sub(r"Section~\\ref\{sec:stats\}", "the statistics section", body)
    for a, b in (("~", " "), ("\\ ", " "), ("$n$", "n"), ("\\%", "%"), ("et al.\\", "et al.")):
        body = body.replace(a, b)
    paras = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    paras = [re.sub(r"\\emph\{(.+?)\}", r"<i>\1</i>", escape(p)) for p in paras]

    ss = getSampleStyleSheet()
    head = ParagraphStyle("t", parent=ss["Title"], fontSize=16, spaceAfter=2)
    sub = ParagraphStyle("s", parent=ss["Normal"], fontSize=9, textColor=colors.grey, alignment=1, spaceAfter=10)
    para = ParagraphStyle("p", parent=ss["Normal"], fontSize=11, leading=16, spaceAfter=10, alignment=4)
    sec = ParagraphStyle("h", parent=ss["Heading2"], fontSize=12, textColor=colors.HexColor("#1f3a5f"))
    ref = ParagraphStyle("r", parent=ss["Normal"], fontSize=9.5, leading=12.5, leftIndent=0.8 * cm,
                         firstLineIndent=-0.8 * cm, spaceAfter=4)
    story = [Paragraph("CLASP · Related Work (P5)", head),
             Paragraph(f"Draft paper subsection · Aditya S (P5) · source: {Path(tex_path).name} + refs_p5.bib", sub),
             HRFlowable(width="100%", color=colors.lightgrey), Spacer(1, 6), Paragraph(escape(title), sec)]
    story += [Paragraph(p, para) for p in paras]
    story.append(Paragraph("References", sec))
    for i, key in enumerate(order, 1):
        f = BIB[key]
        venue = f.get("booktitle") or f.get("journal", "")
        t = f["title"] + ("" if f["title"][-1] in "?!." else ".")
        story.append(Paragraph(f"[{i}] {escape(_ns['authors'](f['author']))}. “{escape(t)}” "
                               f"<i>{escape(venue)}</i>, {f['year']}.", ref))
    SimpleDocTemplate(out_path, pagesize=A4, leftMargin=2.2 * cm, rightMargin=2.2 * cm, topMargin=1.8 * cm,
                      bottomMargin=1.8 * cm, title="CLASP P5 Related Work").build(story)
    print("wrote", out_path)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
