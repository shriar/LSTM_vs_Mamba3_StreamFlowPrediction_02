"""Compliance audit for the Advances in Water Resources submission.

Verifies the journal rules that can be checked mechanically:

 1. abstract present and <= 250 words;
 2. highlights: 3-5 bullets, each <= 85 characters, present in the manuscript
    and in a standalone file;
 3. keywords: 1-6;
 4. graphical abstract file present and at least 531 x 1328 px (h x w);
 5. every figure/table labelled, captioned and cited;
 6. every graphic has a vector PDF;
 7. required back-matter sections exist;
 8. numbered reference style, not author-year;
 9. no literal em dash and no non-ASCII in the sources;
10. appendix uses A.x numbering;
11. bibliography keys resolve both ways.

Usage: python scripts/audit_awr.py
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WRITING = ROOT.parent / "Writing" / "_archive" / "Advances in Water Resources"
SRC = WRITING / "05_LaTeX_Source"
PACKAGE = WRITING / "04_Submission_Files"

FLOAT = re.compile(r"\\begin\{(figure\*?|table)\}(?P<body>.*?)\\end\{\1\}", re.S)
LABEL = re.compile(r"\\label\{(?P<label>[^}]+)\}")
CAPTION = re.compile(r"\\caption(?:\{[^}]*\})?\{(?P<cap>.*?)\}\s*(?=\\label|\\end)", re.S)
GRAPHIC = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{(?P<file>[^}]+)\}")
CITE = re.compile(r"\\cite[pt]?\*?(?:\[[^\]]*\])?(?:\[[^\]]*\])?\{([^}]+)\}")


def words(text: str) -> int:
    text = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", " ", text)
    text = re.sub(r"[{}$&%#_^~\\]", " ", text)
    return len([w for w in re.split(r"\s+", text) if w.strip()])


def main() -> int:
    problems: list[str] = []
    notes: list[str] = []

    main_tex = (SRC / "Manuscript_AWR.tex").read_text(encoding="utf-8")
    section_files = sorted((SRC / "sections").glob("*.tex"))
    all_text = main_tex + "".join(p.read_text(encoding="utf-8") for p in section_files)

    # 1 abstract
    m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", main_tex, re.S)
    if not m:
        problems.append("no abstract environment")
    else:
        n = words(m.group(1))
        notes.append(f"abstract words: {n}")
        if n > 250:
            problems.append(f"abstract {n} words (limit 250)")

    # 2 highlights
    m = re.search(r"\\begin\{highlights\}(.*?)\\end\{highlights\}", main_tex, re.S)
    if not m:
        problems.append("no highlights block in the manuscript")
        hl = []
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
    if "\\bibliographystyle{elsarticle-num}" not in main_tex:
        problems.append("bibliography style is not the numbered Elsevier style")
    if "\\usepackage[numbers]{natbib}" not in main_tex:
        problems.append("natbib is not in numbers mode")
    bbl = SRC / "Manuscript_AWR.bbl"
    if not bbl.is_file():
        problems.append("no .bbl: bibliography did not build")
    else:
        b = bbl.read_text(encoding="utf-8", errors="replace")
        if not re.search(r"\\bibitem\[", b) and not re.search(r"\\bibitem\{", b):
            problems.append("bibliography has no items")

    # 9 hygiene
    for p in [SRC / "Manuscript_AWR.tex", SRC / "references.bib", *section_files]:
        t = p.read_text(encoding="utf-8")
        if "\u2014" in t:
            problems.append(f"{p.name}: literal em dash")
        bad = sorted({c for c in t if ord(c) > 127})
        if bad:
            problems.append(f"{p.name}: non-ASCII {[hex(ord(c)) for c in bad]}")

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

    print("=== Advances in Water Resources audit ===")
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
