import re, sys
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, HRFlowable
from xml.sax.saxutils import escape

src, out = sys.argv[1], sys.argv[2]
text = open(src, encoding="utf-8").read()

def entries(t):
    i = 0
    while True:
        m = re.compile(r"@(\w+)\s*\{\s*([^,]+),").search(t, i)
        if not m: return
        depth, j = 1, t.index("{", m.start()) + 1
        while depth:
            depth += {"{": 1, "}": -1}.get(t[j], 0); j += 1
        body = t[m.end():j-1]
        fields, k = {}, 0
        for fm in re.finditer(r"(\w+)\s*=\s*", body):
            if fm.start() < k: continue
            s = fm.end()
            if body[s] == "{":
                d, e = 1, s + 1
                while d:
                    d += {"{": 1, "}": -1}.get(body[e], 0); e += 1
                val = body[s+1:e-1]
            else:
                e = body.find(",", s); e = len(body) if e < 0 else e; val = body[s:e]
            fields[fm.group(1).lower()] = re.sub(r"\s+", " ", val.replace("{", "").replace("}", "")).strip()
            k = e
        yield m.group(1).lower(), m.group(2).strip(), fields
        i = j

def authors(a):
    names = [n.strip() for n in a.split(" and ")]
    fmt = []
    for n in names:
        if "," in n:
            last, first = [x.strip() for x in n.split(",", 1)]
            fmt.append(f"{' '.join(p[0] + '.' for p in first.split())} {last}")
        else:
            fmt.append(n)
    return ", ".join(fmt[:-1]) + (", and " if len(fmt) > 2 else " and ") + fmt[-1] if len(fmt) > 1 else fmt[0]

ss = getSampleStyleSheet()
title = ParagraphStyle("t", parent=ss["Title"], fontSize=17, spaceAfter=4)
sub = ParagraphStyle("s", parent=ss["Normal"], fontSize=9.5, textColor=colors.grey, alignment=1, spaceAfter=10)
sec = ParagraphStyle("h", parent=ss["Heading2"], fontSize=12, spaceBefore=10, spaceAfter=4, textColor=colors.HexColor("#1f3a5f"))
ref = ParagraphStyle("r", parent=ss["Normal"], fontSize=10.5, leading=14, leftIndent=0.9*cm, firstLineIndent=-0.9*cm, spaceAfter=3)
meta = ParagraphStyle("m", parent=ss["Normal"], fontSize=8.5, leading=11, leftIndent=0.9*cm, textColor=colors.HexColor("#555555"))
note = ParagraphStyle("n", parent=ss["Normal"], fontSize=9.5, leading=13, leftIndent=0.9*cm, spaceAfter=10, textColor=colors.HexColor("#222222"))

story = [Paragraph("CLASP · P5 References", title),
         Paragraph("Code-completion evaluation · Aditya S (P5, Evaluation &amp; Data) · read 23–24 Nov 2026 · generated from refs_p5.bib", sub),
         HRFlowable(width="100%", color=colors.lightgrey), Spacer(1, 4)]
groups = [("Benchmark papers (Mon 23 Nov)", 3), ("Completion-metric papers (Tue 24 Nov)", 2)]
es = list(entries(text)); idx = 0; n = 1
for heading, count in groups:
    story.append(Paragraph(heading, sec))
    for kind, key, f in es[idx: idx + count]:
        venue = f.get("booktitle") or f.get("journal", "")
        extra = ", ".join(x for x in [f"vol. {f['volume']}" if "volume" in f else "", f"art. {f['pages']}" if "pages" in f else ""] if x)
        line = f"[{n}] {escape(authors(f['author']))}. “{escape(f['title'])}{'' if f['title'][-1] in '?!.' else '.'}” <i>{escape(venue)}</i>{', ' + extra if extra else ''}, {f.get('year','')}."
        story.append(Paragraph(line, ref))
        ids = [f"arXiv:{f['eprint']}" if "eprint" in f else "", f"doi:{f['doi']}" if "doi" in f else "", f"BibTeX key: {key}"]
        story.append(Paragraph(escape(" · ".join(x for x in ids if x)), meta))
        if "note" in f:
            story.append(Paragraph("<b>Note:</b> " + escape(f["note"]), note))
        n += 1
    idx += count
story += [HRFlowable(width="100%", color=colors.lightgrey), Spacer(1, 3),
          Paragraph("Authors and arXiv IDs verified on arXiv abstract pages (25 Nov 2026). Venue fields marked “verify” are from the papers' text or general knowledge.", meta)]
SimpleDocTemplate(out, pagesize=A4, leftMargin=2*cm, rightMargin=2*cm, topMargin=1.8*cm, bottomMargin=1.8*cm,
                  title="CLASP P5 References", author="Aditya S (P5)").build(story)
print("wrote", out, n - 1, "references")
