"""Compliance audit for the Environmental Modelling & Software submission.

Checks the Elsevier Guide for Authors requirements that can be verified
mechanically:

 1. abstract present and <= 150 words;
 2. highlights: 3-5 bullets, each <= 85 characters, one file in the package;
 3. keywords: 1-7;
 4. graphical abstract file present and >= 1328 px wide;
 5. every figure/table labelled, captioned and cited;
 6. every graphic has a PDF (Elsevier vector format);
 7. the required back-matter sections exist;
 8. no literal em dash and no non-ASCII in the sources;
 9. the appendix uses A.x numbering;
10. bibliography keys resolve both ways.

Usage: python scripts/audit_ems.py
Exit code is non-zero on any failure.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WRITING = (ROOT.parent / "Writing" / "_archive" / "Environmental Modelling & Software")
SRC = WRITING / "05_LaTeX_Source"
PACKAGE = WRITING / "04_Submission_Files"

FLOAT = re.compile(r"\\begin\{(figure\*?|table)\}(?P<body>.*?)\\end\{\1\}", re.S)
LABEL = re.compile(r"\\label\{(?P<label>[^}]+)\}")
CAPTION = re.compile(r"\\caption(?:\{[^}]*\})?\{(?P<cap>.*?)\}\s*(?=\\label|\\end)", re.S)
GRAPHIC = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{(?P<file>[^}]+)\}")
CITE = re.compile(r"\\cite[pt]?\*?(?:\[[^\]]*\])?(?:\[[^\]]*\])?\{(?P<keys>[^}]+)\}")


def words(text: str) -> int:
    text = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", " ", text)
    text = re.sub(r"[{}$&%#_^~\\]", " ", text)
    return len([w for w in re.split(r"\s+", text) if w.strip()])


def main() -> int:
    problems: list[str] = []
    notes: list[str] = []

    main_tex = (SRC / "Manuscript_EMS.tex").read_text(encoding="utf-8")
    section_files = sorted((SRC / "sections").glob("*.tex"))
    all_text = main_tex + "".join(p.read_text(encoding="utf-8") for p in section_files)

    # 1. abstract
    m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", main_tex, re.S)
    if not m:
        problems.append("no abstract environment")
        abstract_words = 0
    else:
        abstract_words = words(m.group(1))
        if abstract_words > 150:
            problems.append(f"abstract {abstract_words} words (limit 150)")
    notes.append(f"abstract words: {abstract_words}")

    # 2. highlights: a separate submission file, never inside the manuscript
    hl_file = PACKAGE / "Highlights.txt"
    if not hl_file.is_file():
        problems.append("missing 04_Submission_Files/Highlights.txt")
        hl = []
    else:
        hl = [ln.strip() for ln in hl_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not 3 <= len(hl) <= 5:
            problems.append(f"{len(hl)} highlights (need 3-5)")
        for h in hl:
            if len(h) > 85:
                problems.append(f"highlight too long ({len(h)}): {h[:40]}...")
    notes.append(f"highlights file: {len(hl)} [{[len(h) for h in hl]}]")
    # Highlights appear both in the manuscript front matter and as a standalone
    # PDF; the graphical abstract stays a separate upload only.
    hl_pdf = PACKAGE / "Highlights.pdf"
    if not hl_pdf.is_file():
        problems.append("missing 04_Submission_Files/Highlights.pdf")
    if not re.search(r"\\begin\{highlights\}", main_tex):
        problems.append("highlights missing from the manuscript front matter")
    if re.search(r"\\begin\{graphicalabstract\}", main_tex):
        problems.append("graphical abstract embedded in the manuscript (must be a separate file)")

    # 3. keywords
    m = re.search(r"\\begin\{keywords\}(.*?)\\end\{keywords\}", main_tex, re.S)
    if not m:
        problems.append("no keywords environment")
    else:
        kws = [k.strip() for k in m.group(1).split(r"\sep") if k.strip()]
        if not 1 <= len(kws) <= 7:
            problems.append(f"{len(kws)} keywords (need 1-7)")
        notes.append(f"keywords: {len(kws)}")

    # 4. graphical abstract
    ga = PACKAGE / "graphical_abstract.png"
    if not ga.is_file():
        problems.append("missing graphical_abstract.png")
    else:
        try:
            from PIL import Image
            w, _h = Image.open(ga).size
            notes.append(f"graphical abstract: {w} px wide")
            if w < 1328:
                problems.append(f"graphical abstract {w} px (need >= 1328)")
        except Exception as exc:  # noqa: BLE001
            problems.append(f"cannot read graphical abstract: {exc}")

    # 5-6. floats
    refs = set(re.findall(r"\\ref\{([^}]+)\}", all_text))
    floats = []
    for p in section_files:
        text = p.read_text(encoding="utf-8")
        for match in FLOAT.finditer(text):
            body = match.group("body")
            # Sub-figure labels are cited through the parent figure.
            outer = re.sub(r"\\begin\{subfigure\}.*?\\end\{subfigure\}", "", body, flags=re.S)
            label = LABEL.search(outer)
            cap = CAPTION.search(outer)
            graphic = GRAPHIC.search(outer)
            floats.append({
                "kind": match.group(1),
                "label": label.group("label") if label else "",
                "caption": cap.group("cap") if cap else "",
                "file": graphic.group("file") if graphic else "",
                "src": p.name,
            })
    for f in floats:
        if not f["label"]:
            problems.append(f"{f['src']}: {f['kind']} without label")
            continue
        if not f["caption"].strip():
            problems.append(f"{f['label']}: empty caption")
        if f["label"] not in refs:
            problems.append(f"{f['label']}: never cited")
        if f["file"]:
            pdf = SRC / f"{f['file']}.pdf"
            png = SRC / f"{f['file']}.png"
            if not pdf.is_file():
                problems.append(f"{f['label']}: missing vector PDF")
            if not (pdf.is_file() or png.is_file()):
                problems.append(f"{f['label']}: graphic not found")
    n_fig = sum(1 for f in floats if f["kind"].startswith("figure"))
    n_tab = sum(1 for f in floats if f["kind"] == "table")
    notes.append(f"figures: {n_fig} | tables: {n_tab}")

    # 7. required back matter
    required = [
        "Declaration of interests",
        "Funding",
        "Data and software availability",
        "Acknowledgements",
        "Declaration of generative AI",
    ]
    for head in required:
        if head not in main_tex:
            problems.append(f"missing section: {head}")
    if r"\printcredits" not in main_tex or r"\credit{" not in main_tex:
        problems.append("missing CRediT author statement")

    # 8. dash / ascii hygiene
    for p in [SRC / "Manuscript_EMS.tex", SRC / "references.bib", *section_files]:
        t = p.read_text(encoding="utf-8")
        if "\u2014" in t:
            problems.append(f"{p.name}: contains a literal em dash")
        bad = sorted({ch for ch in t if ord(ch) > 127})
        if bad:
            problems.append(f"{p.name}: non-ASCII {[hex(ord(c)) for c in bad]}")

    # 9. appendix numbering
    if r"\renewcommand{\thefigure}{A." not in all_text:
        problems.append("appendix figures not in A.x form")

    # 10. bibliography
    bib = (SRC / "references.bib").read_text(encoding="utf-8")
    bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib))
    cited = set()
    for keys in CITE.findall(all_text):
        cited.update(k.strip() for k in keys.split(",") if k.strip())
    missing = sorted(cited - bib_keys)
    uncited = sorted(bib_keys - cited)
    if missing:
        problems.append(f"cited but not in bib: {missing}")
    if uncited:
        problems.append(f"in bib but never cited: {uncited}")
    notes.append(f"references: {len(bib_keys)} entries, {len(cited)} cited")

    print("=== Environmental Modelling & Software audit ===")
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
