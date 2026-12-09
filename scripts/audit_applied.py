"""Compliance audit for the applied-reframe manuscript (venue not yet selected).

Interim limits, chosen to fit every candidate applied journal:

  * abstract at most 200 words;
  * 3-5 highlights, each at most 85 characters, in the manuscript and in a
    standalone file;
  * 1-6 keywords;
  * numbered references, not author-year.

Also verifies the journal-independent gates carried over from earlier
submissions, checks the compiled PDF for a real reference list, and confirms
that figures and tables are byte-identical to the frozen submitted source.

Usage: python experiment/scripts/audit_applied.py
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WRITING = ROOT.parent / "Writing" / "Applied_Reframe"
SRC = WRITING / "05_LaTeX_Source"
PACKAGE = WRITING / "04_Submission_Files"
FROZEN = ROOT.parent / "Writing" / "_archive" / "Environmental Modelling & Software" / "05_LaTeX_Source"

FLOAT = re.compile(r"\\begin\{(figure\*?|table)\}(?P<body>.*?)\\end\{\1\}", re.S)
LABEL = re.compile(r"\\label\{(?P<label>[^}]+)\}")
CAPTION = re.compile(r"\\caption(?:\{[^}]*\})?\{(?P<cap>.*?)\}\s*(?=\\label|\\end)", re.S)
GRAPHIC = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{(?P<file>[^}]+)\}")
CITE = re.compile(r"\\cite[pt]?\*?(?:\[[^\]]*\])?(?:\[[^\]]*\])?\{([^}]+)\}")

BANNED = ("1095", "matched capacity", "headline", "\u2014", "---")

DEPLOYMENT_PARAGRAPHS = (
    "Model choice and reproducibility.",
    "Compute budget.",
    "Volume bias before publication.",
    "Training stability and monitoring.",
    "When Mamba-3 remains worth testing.",
)


def words(text: str) -> int:
    text = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", " ", text)
    text = re.sub(r"[{}$&%#_^~\\]", " ", text)
    return len([w for w in re.split(r"\s+", text) if w.strip()])


def main() -> int:
    problems: list[str] = []
    notes: list[str] = []

    main_tex = (SRC / "Manuscript_Applied.tex").read_text(encoding="utf-8")
    section_files = sorted((SRC / "sections").glob("*.tex"))
    all_text = main_tex + "".join(p.read_text(encoding="utf-8") for p in section_files)

    # 1 abstract
    m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", main_tex, re.S)
    if not m:
        problems.append("no abstract environment")
    else:
        n = words(m.group(1))
        notes.append(f"abstract words: {n} (interim limit 200)")
        if n > 200:
            problems.append(f"abstract {n} words (interim limit 200)")
        if "Who remembers the rain?" in m.group(1):
            problems.append("abstract still opens with the question-title hook")

    # 2 highlights
    m = re.search(r"\\begin\{highlights\}(.*?)\\end\{highlights\}", main_tex, re.S)
    if not m:
        problems.append("no highlights block in the manuscript")
        hl: list[str] = []
    else:
        hl = [x.strip() for x in re.findall(r"\\item\s+(.*)", m.group(1))]
        if not 3 <= len(hl) <= 5:
            problems.append(f"{len(hl)} highlights (need 3-5)")
        for h in hl:
            if len(h) > 85:
                problems.append(f"highlight too long ({len(h)}): {h[:40]}...")
    notes.append(f"highlights: {len(hl)} [{[len(h) for h in hl]}]")
    txt = PACKAGE / "Highlights.txt"
    if not txt.is_file():
        problems.append("missing Highlights.txt")
    else:
        standalone = [ln.strip() for ln in txt.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if standalone != hl:
            problems.append("Highlights.txt does not match the manuscript bullets")
    if not (PACKAGE / "Highlights.pdf").is_file():
        problems.append("missing Highlights.pdf")

    # 3 keywords
    m = re.search(r"\\begin\{keywords\}(.*?)\\end\{keywords\}", main_tex, re.S)
    if not m:
        problems.append("no keywords")
    else:
        kws = [k.strip() for k in m.group(1).split(r"\sep") if k.strip()]
        notes.append(f"keywords: {len(kws)}")
        if not 1 <= len(kws) <= 6:
            problems.append(f"{len(kws)} keywords (limit 6)")

    # 4 graphical abstract
    ga = PACKAGE / "graphical_abstract.png"
    if not ga.is_file():
        problems.append("missing graphical_abstract.png")
    else:
        try:
            from PIL import Image
            w, h = Image.open(ga).size
            notes.append(f"graphical abstract: {w} x {h} px")
            if w < 1328 or h < 531:
                problems.append(f"graphical abstract {w}x{h} below 1328x531")
        except Exception as exc:  # noqa: BLE001
            problems.append(f"cannot read graphical abstract: {exc}")

    ga_pdf = PACKAGE / "graphical_abstract.pdf"
    if not ga_pdf.is_file():
        problems.append("missing graphical_abstract.pdf")
    else:
        try:
            import pymupdf as _fitz
            banner = _fitz.open(str(ga_pdf))[0].get_text()
        except ImportError:
            banner = ""
            notes.append("pymupdf unavailable, graphical abstract banner not checked")
        if banner:
            if "daily streamflow forecasting" not in banner:
                problems.append("graphical abstract banner is not the current title")
            if "conditional" in banner:
                problems.append("graphical abstract banner says conditional, but this title does not")
            if "Gated recurrence versus" in banner:
                problems.append("graphical abstract still carries the pre-reframe banner")
            notes.append("graphical abstract banner: current title")

    if re.search(r"\\begin\{graphicalabstract\}", main_tex):
        problems.append("graphical abstract embedded in the manuscript")

    # 5-6 floats
    refs = set(re.findall(r"\\ref\{([^}]+)\}", all_text))
    floats = []
    for p in section_files:
        for match in FLOAT.finditer(p.read_text(encoding="utf-8")):
            body = match.group("body")
            outer = re.sub(r"\\begin\{subfigure\}.*?\\end\{subfigure\}", "", body, flags=re.S)
            label = LABEL.search(outer)
            cap = CAPTION.search(outer)
            graphic = GRAPHIC.search(outer)
            floats.append((match.group(1), label.group("label") if label else "",
                           cap.group("cap") if cap else "",
                           graphic.group("file") if graphic else ""))
    for kind, label, cap, graphic in floats:
        if not label:
            problems.append(f"{kind} without label")
            continue
        if not cap.strip():
            problems.append(f"{label}: empty caption")
        if label not in refs:
            problems.append(f"{label}: never cited")
        if graphic and not (SRC / f"{graphic}.pdf").is_file():
            problems.append(f"{label}: missing vector PDF")
    notes.append(f"figures: {sum(1 for f in floats if f[0].startswith('figure'))} "
                 f"| tables: {sum(1 for f in floats if f[0] == 'table')}")

    # 7 back matter
    for head in ("Declaration of interests", "Funding", "Data availability",
                 "Acknowledgements", "Declaration of generative AI"):
        if head not in main_tex:
            problems.append(f"missing section: {head}")
    if r"\printcredits" not in main_tex:
        problems.append("missing CRediT statement")

    # 8 numbered references
    if r"\bibliographystyle{elsarticle-num-names}" not in main_tex:
        problems.append("bibliography style is not the numbered author-name Elsevier style")
    if r"\usepackage[numbers]{natbib}" not in main_tex:
        problems.append("natbib is not in numbers mode")

    # 9 hygiene and carried-over gates
    for p in [SRC / "Manuscript_Applied.tex", SRC / "references.bib", *section_files]:
        t = p.read_text(encoding="utf-8")
        for b in BANNED:
            if b in t:
                problems.append(f"{p.name}: banned string {b!r}")
        bad = sorted({c for c in t if ord(c) > 127})
        if bad:
            problems.append(f"{p.name}: non-ASCII {[hex(ord(c)) for c in bad]}")
    for ratio in ("1.14", "1.91", "4.15"):
        if ratio not in all_text:
            problems.append(f"missing per-tier epoch ratio {ratio}")

    # 10 appendix
    if r"\renewcommand{\thefigure}{A." not in all_text:
        problems.append("appendix figures not in A.x form")

    # 11 bibliography
    bib = (SRC / "references.bib").read_text(encoding="utf-8")
    keys = set(re.findall(r"@\w+\{([^,]+),", bib))
    cited = set()
    for group in CITE.findall(all_text):
        cited.update(k.strip() for k in group.split(",") if k.strip())
    notes.append(f"references: {len(keys)} entries, {len(cited)} cited")
    if cited - keys:
        problems.append(f"cited but not in bib: {sorted(cited - keys)}")
    if keys - cited:
        problems.append(f"in bib but never cited: {sorted(keys - cited)}")

    # 12 applied reframe
    disc = (SRC / "sections" / "05_discussion.tex").read_text(encoding="utf-8")
    for para in DEPLOYMENT_PARAGRAPHS:
        if rf"\paragraph{{{para}}}" not in disc:
            problems.append(f"deployment subsection missing: {para}")
    if "Choosing a sequence model for daily streamflow forecasting" not in main_tex:
        problems.append("title was not changed")
    if "Operational forecasting services must choose" not in main_tex:
        problems.append("abstract was not reframed")

    # 13 figures and tables byte-identical to the frozen submitted source
    compared = 0
    for sub in ("figures", "tables"):
        for p in sorted((SRC / sub).rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(SRC)
            q = FROZEN / rel
            if not q.is_file():
                problems.append(f"missing frozen counterpart: {rel}")
                continue
            if hashlib.sha256(p.read_bytes()).digest() != hashlib.sha256(q.read_bytes()).digest():
                problems.append(f"drifted from frozen source: {rel}")
            compared += 1
    notes.append(f"byte-identical figure/table files vs frozen source: {compared}")

    # 14 compiled PDF
    pdf = WRITING / "01_Manuscript" / "Manuscript_Applied.pdf"
    if not pdf.is_file():
        problems.append("no compiled manuscript PDF")
    else:
        try:
            import pymupdf
            doc = pymupdf.open(str(pdf))
            text = "\n".join(doc[i].get_text() for i in range(doc.page_count))
            notes.append(f"PDF pages: {doc.page_count}")
            if text.count("References") < 1:
                problems.append("PDF has no reference list")
            if "[?]" in text:
                problems.append("PDF has unresolved citations")
            if "[1]" not in text:
                problems.append("PDF has no [1] citation; bibliography may be empty")
            if "(author?)" in text:
                problems.append("PDF has (author?) placeholders from \\citet under a numbered style")
            if not re.search(r"\[\d+(?:,\s*\d+)*\]", text):
                problems.append("PDF has no numbered citations")
        except ImportError:
            notes.append("pymupdf unavailable, PDF text check skipped")

    print("=== Applied reframe audit ===")
    for n in notes:
        print("  ", n)
    print()
    if problems:
        print(f"PROBLEMS ({len(problems)}):")
        for pr in problems:
            print("  -", pr)
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
