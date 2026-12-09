"""Compliance audit for the International Journal of Forecasting submission.

Verifies the IJF rules that can be checked mechanically:

 1. abstract between 100 and 150 words;
 2. keywords match the journal's preferred list;
 3. author-year citations, not numbered ones;
 4. double-anonymization: no identity strings in the manuscript or its PDF,
    and a separate title page that does contain them;
 5. highlights: 3-5 bullets, each at most 85 characters, anonymized;
 6. graphical abstract present and large enough;
 7. floats labelled, captioned and cited, with vector artwork;
 8. required back matter, and no CRediT or interests block in the blinded file;
 9. dash and non-ASCII hygiene plus the carried-over banned strings;
10. appendix in A.x form and a complete bibliography;
11. figures and tables byte-identical to the frozen submitted source.

Usage: python experiment/scripts/audit_ijf.py
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WRITING = ROOT.parent / "Writing" / "_archive" / "International Journal of Forecasting"
SRC = WRITING / "05_LaTeX_Source"
PACKAGE = WRITING / "04_Submission_Files"
FROZEN = ROOT.parent / "Writing" / "_archive" / "Environmental Modelling & Software" / "05_LaTeX_Source"

FLOAT = re.compile(r"\\begin\{(figure\*?|table)\}(?P<body>.*?)\\end\{\1\}", re.S)
LABEL = re.compile(r"\\label\{(?P<label>[^}]+)\}")
CAPTION = re.compile(r"\\caption(?:\{[^}]*\})?\{(?P<cap>.*?)\}\s*(?=\\label|\\end)", re.S)
GRAPHIC = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{(?P<file>[^}]+)\}")
CITE = re.compile(r"\\cite[pt]?\*?(?:\[[^\]]*\])?(?:\[[^\]]*\])?\{([^}]+)\}")

BANNED = ("1095", "matched capacity", "headline", "\u2014", "---")
IDENTITY = ("Shahriar", "BUET", "Bangladesh", "Dhaka", "0009-0009", "mdshahriar", "shriar")

IJF_KEYWORDS = [
    "Comparative studies",
    "Environmental forecasting",
    "Evaluating forecasts",
    "Model selection",
    "Neural networks",
    "State space models",
]

# Banner text baked into the graphical abstract. It must track the manuscript title.
GA_TITLE = "Choosing a sequence model for conditional daily streamflow forecasting"
GA_STALE = "Gated recurrence versus"


def words(text: str) -> int:
    text = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", " ", text)
    text = re.sub(r"[{}$&%#_^~\\]", " ", text)
    return len([w for w in re.split(r"\s+", text) if w.strip()])


def main() -> int:
    problems: list[str] = []
    notes: list[str] = []

    main_tex = (SRC / "Manuscript_IJF_Anon.tex").read_text(encoding="utf-8")
    section_files = sorted((SRC / "sections").glob("*.tex"))
    all_text = main_tex + "".join(p.read_text(encoding="utf-8") for p in section_files)

    # 1 abstract
    m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", main_tex, re.S)
    if not m:
        problems.append("no abstract environment")
    else:
        n = words(m.group(1))
        notes.append(f"abstract words: {n} (IJF range 100-150)")
        if not 100 <= n <= 150:
            problems.append(f"abstract {n} words (IJF range 100-150)")

    # 2 keywords
    m = re.search(r"\\begin\{keywords\}(.*?)\\end\{keywords\}", main_tex, re.S)
    if not m:
        problems.append("no keywords")
    else:
        kws = [k.strip() for k in m.group(1).split(r"\sep") if k.strip()]
        notes.append(f"keywords: {len(kws)}")
        if [k.lower() for k in kws] != [k.lower() for k in IJF_KEYWORDS]:
            problems.append(f"keywords are not the IJF preferred list: {kws}")

    # 3 author-year references
    if r"\usepackage[authoryear]{natbib}" not in main_tex:
        problems.append("natbib is not in authoryear mode")
    if r"\bibliographystyle{cas-model2-names}" not in main_tex:
        problems.append("bibliography style is not cas-model2-names")
    if r"\usepackage[numbers]{natbib}" in main_tex:
        problems.append("manuscript still loads natbib in numbers mode")

    # 4 double anonymization
    if r"\begin{highlights}" in main_tex:
        problems.append("highlights block is still in the anonymized manuscript")
    if r"\printcredits" in main_tex:
        problems.append("CRediT block is still in the anonymized manuscript")
    for p in [SRC / "Manuscript_IJF_Anon.tex", SRC / "references.bib", *section_files]:
        t = p.read_text(encoding="utf-8")
        for ident in IDENTITY:
            if ident.lower() in t.lower():
                problems.append(f"{p.name}: identity string {ident!r} in anonymized source")

    # 5 highlights files
    hl_tex = PACKAGE / "Highlights.tex"
    hl_txt = PACKAGE / "Highlights.txt"
    if not hl_tex.is_file() or not hl_txt.is_file():
        problems.append("missing Highlights.tex or Highlights.txt")
    else:
        tex_items = [x.strip() for x in re.findall(r"\\item\s+(.*)", hl_tex.read_text(encoding="utf-8"))]
        txt_items = [ln.strip() for ln in hl_txt.read_text(encoding="utf-8").splitlines() if ln.strip()]
        notes.append(f"highlights: {len(tex_items)} [{[len(h) for h in tex_items]}]")
        if not 3 <= len(tex_items) <= 5:
            problems.append(f"{len(tex_items)} highlights (need 3-5)")
        for h in tex_items:
            if len(h) > 85:
                problems.append(f"highlight too long ({len(h)}): {h[:40]}...")
        if tex_items != txt_items:
            problems.append("Highlights.txt does not match Highlights.tex")
        for ident in IDENTITY:
            if ident.lower() in hl_tex.read_text(encoding="utf-8").lower():
                problems.append(f"Highlights.tex: identity string {ident!r}")
    if not (PACKAGE / "Highlights.pdf").is_file():
        problems.append("missing Highlights.pdf")

    # 6 graphical abstract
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
            if GA_TITLE not in banner:
                problems.append("graphical abstract banner is not the current title")
            if GA_STALE in banner:
                problems.append("graphical abstract still carries the pre-reframe banner")
            notes.append("graphical abstract banner: current title")

    # 7 floats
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

    # 8 back matter
    for head in ("Data availability", "Declaration of generative AI"):
        if head not in main_tex:
            problems.append(f"missing section in anonymized manuscript: {head}")
    if "Declaration of interests" in main_tex:
        problems.append("declaration of interests should be on the title page, not the blinded file")

    # 9 hygiene and carried-over gates
    for p in [SRC / "Manuscript_IJF_Anon.tex", SRC / "references.bib", *section_files]:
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

    # 10 appendix and bibliography
    if r"\renewcommand{\thefigure}{A." not in all_text:
        problems.append("appendix figures not in A.x form")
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

    # 11 byte identity of figures and tables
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

    # 12 compiled PDFs
    anon = WRITING / "01_Manuscript" / "Manuscript_IJF_Anon.pdf"
    title = WRITING / "01_Manuscript" / "Title_Page_IJF.pdf"
    if not anon.is_file():
        problems.append("no anonymized manuscript PDF")
    if not title.is_file():
        problems.append("no title page PDF")
    try:
        import pymupdf
    except ImportError:
        notes.append("pymupdf unavailable, PDF checks skipped")
        pymupdf = None
    if pymupdf is not None and anon.is_file():
        doc = pymupdf.open(str(anon))
        text = "\n".join(doc[i].get_text() for i in range(doc.page_count))
        notes.append(f"anonymized PDF pages: {doc.page_count}")
        for ident in IDENTITY:
            if ident.lower() in text.lower():
                problems.append(f"anonymized PDF: identity string {ident!r}")
        if "(author?)" in text:
            problems.append("anonymized PDF has (author?) placeholders")
        if "[?]" in text:
            problems.append("anonymized PDF has unresolved citations")
        if text.count("References") < 1:
            problems.append("anonymized PDF has no reference list")
        if not re.search(r"\([A-Z][A-Za-z\-]+ et al\., \d{4}\)", text):
            problems.append("anonymized PDF has no author-year citations")
        if re.search(r"\[\d+\]", text):
            problems.append("anonymized PDF still has numbered citations")
    if pymupdf is not None and title.is_file():
        doc = pymupdf.open(str(title))
        text = "\n".join(doc[i].get_text() for i in range(doc.page_count))
        notes.append(f"title page pages: {doc.page_count}")
        for need in ("Md. Shahriar", "BUET", "0009-0009-4616-7459"):
            if need not in text:
                problems.append(f"title page missing {need!r}")

    print("=== International Journal of Forecasting audit ===")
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
