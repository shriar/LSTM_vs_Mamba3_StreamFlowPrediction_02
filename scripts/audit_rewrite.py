"""Compliance gate for the post-IJF rewrite manuscript.

Combines the carried-over hard gates with a prose-style check that fails if
generative-AI scaffolding creeps back in. Usage:

    python experiment/scripts/audit_rewrite.py
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT.parent / "Writing" / "Manuscript_Rewrite"
SRC = BASE / "05_LaTeX_Source"
SECTIONS = SRC / "sections"
PDF = BASE / "01_Manuscript" / "Manuscript_Rewrite.pdf"
FROZEN = (ROOT.parent / "Writing" / "_archive" / "Environmental Modelling & Software"
          / "05_LaTeX_Source")

BANNED = ("1095", "matched capacity", "headline", "\u2014", "---")
LOCKED = ("0.0107", "0.1001", "0.0259", "0.0208", "0.0330", "1.14", "1.91", "4.15",
          "28.9", "32.9", "29.1", "55.6", "45.0", "186.6", "1.082", "1.035",
          "1.131", "1.072", "218{,}053", "219{,}685",
          "0.021", "0.338", "76.9", "0.034", "0.027", "0.009", "0.008", "0.029",
          "0.305", "0.297", "0.707", "0.073", "0.036", "0.063", "0.145",
          "0.091", "0.201")

# Artifacts created after the frozen EMS snapshot; they have no counterpart there.
NEW_SINCE_FREEZE = {
    Path("figures/results/fig10_basin_controls.pdf"),
    Path("figures/results/fig10_basin_controls.png"),
    Path("tables/tab_basin_controls.tex"),
}
# Frozen files that were deliberately redrawn; their numbers are unchanged and
# the source CSV is still byte-compared against the snapshot.
REDESIGNED = {
    Path("figures/results/fig03_ecdf.pdf"),
    Path("figures/results/fig03_ecdf.png"),
    Path("figures/results/fig04_param_scaling_all_layers.pdf"),
    Path("figures/results/fig04_param_scaling_all_layers.png"),
    Path("figures/results/fig05_training_time.pdf"),
    Path("figures/results/fig05_training_time.png"),
    Path("figures/results/fig06_learning_curves.pdf"),
    Path("figures/results/fig06_learning_curves.png"),
    Path("figures/results/fig07_spatial.pdf"),
    Path("figures/results/fig07_spatial.png"),
    Path("figures/results/fig08_seasonal_heatmaps.pdf"),
    Path("figures/results/fig08_seasonal_heatmaps.png"),
    Path("figures/results/fig09_hydrographs.pdf"),
    Path("figures/results/fig09_hydrographs.png"),
    Path("figures/results/figA1_signatures.pdf"),
    Path("figures/results/figA1_signatures.png"),
    Path("figures/results/figA2_flow_duration.pdf"),
    Path("figures/results/figA2_flow_duration.png"),
    Path("figures/results/figA3_residual_diagnostics.pdf"),
    Path("figures/results/figA3_residual_diagnostics.png"),
    Path("figures/results/figA4_peak_events.pdf"),
    Path("figures/results/figA4_peak_events.png"),
}

STOCK = (
    "under one shared", "at this scale", "the safer default", "the result is bounded to",
    "the contribution is", "It does not follow", "Two further results", "The practical question",
    "Every quantity comes from", "no new runs were made", "These limits define",
    "is a hypothesis, not a result", "cannot by themselves establish", "is deliberate",
    "the design, not an appendix control", "The decision is not close", "The paragraphs below",
    "turn that recommendation into", "both models receive", "Both architectures receive",
    "the same 40-dimensional input", "validation-only tuning budget", "intervals that exclude zero",
    "best-depth view is descriptive", "natural next test", "specific to the operating point",
    "The result applies to", "Within those limits",
)
CONTRAST = (
    r"\bdescriptive, not\b", r"\bnot a causal\b", r"\brather than\b",
    r"\bnot \w+ but\b", r"\bnot a verdict\b", r"\bnot a search\b",
)

FLOAT = re.compile(r"\\begin\{(figure\*?|table)\}(?P<body>.*?)\\end\{\1\}", re.S)
GRAPHIC = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{(?P<file>[^}]+)\}")
CITE = re.compile(r"\\cite[pt]?\*?(?:\[[^\]]*\])?(?:\[[^\]]*\])?\{([^}]+)\}")


def narrative(text: str) -> str:
    """Strip captions, table bodies and comments before style scanning."""
    text = re.sub(r"%[^\n]*", "", text)
    text = re.sub(r"\\caption(?:\[[^\]]*\])?\{.*?\}(?=\s*\\label|\s*\\end)", "", text, flags=re.S)
    for m in list(FLOAT.finditer(text)):
        if m.group(1) == "table":
            text = text.replace(m.group(0), "")
    text = re.sub(r"\\(?:label|ref|eqref|citep|citet|cite)\{[^}]*\}", "", text)
    text = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?", " ", text)
    text = re.sub(r"[{}$&%#_^~]", " ", text)
    return re.sub(r"\s+", " ", text)


def main() -> int:
    problems: list[str] = []
    notes: list[str] = []

    main_tex = (SRC / "Manuscript_Rewrite.tex").read_text(encoding="utf-8")
    section_files = sorted(SECTIONS.glob("*.tex"))
    all_tex = main_tex + "".join(p.read_text(encoding="utf-8") for p in section_files)
    all_text = narrative(main_tex) + "".join(narrative(p.read_text(encoding="utf-8")) for p in section_files)
    refs_all = set(re.findall(r"\\ref\{([^}]+)\}", all_tex))

    # 1 hard gates
    for b in BANNED:
        if b in all_tex:
            problems.append(f"banned string {b!r}")
    for tok in LOCKED:
        if tok not in all_tex:
            problems.append(f"locked number missing: {tok}")
    notes.append(f"locked numbers checked: {len(LOCKED)}")

    # 2 determinism and mechanism claims
    if "bitwise reproducible" not in all_tex:
        problems.append("LSTM determinism statement missing")
    if "fused kernels" not in all_tex and "not deterministic" not in all_tex:
        problems.append("Mamba-3 non-determinism statement missing")
    if "Establishing a cause" not in all_tex and "intervening on the state" not in all_tex:
        problems.append("no-causal-claim statement missing")

    # 3 voice markers in narrative prose only
    low = all_text.lower()
    stock_hits = [p for p in STOCK if p in low]
    notes.append(f"stock phrases in narrative: {len(stock_hits)}")
    if stock_hits:
        problems.append(f"stock phrases: {stock_hits}")
    contr_hits = [p for p in CONTRAST if re.search(p, all_text, re.I)]
    notes.append(f"rhetorical contrasts in narrative: {len(contr_hits)}")
    if len(contr_hits) > 2:
        problems.append(f"too many contrasts: {contr_hits}")

    # 4 abstract and framing
    m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", main_tex, re.S)
    if not m:
        problems.append("no abstract")
    else:
        a = re.sub(r"\\[a-zA-Z]+\*?", " ", m.group(1))
        a = re.sub(r"[{}$&%#_^~]", " ", a)
        n = len([w for w in re.split(r"\s+", a) if w.strip()])
        notes.append(f"abstract words: {n}")
        if not 100 <= n <= 150:
            problems.append(f"abstract {n} words (HSJ limit 150)")
    for s in ("cheap to repeat", "0.0107", "0.1001", "15 cases", "12 of 21"):
        if s not in (m.group(1) if m else ""):
            problems.append(f"abstract missing {s!r}")

    # 4b HSJ manuscript order and required back matter
    bib_at = main_tex.find("\\bibliography{")
    apx_at = main_tex.find("\\appendix")
    if bib_at < 0 or apx_at < 0 or bib_at > apx_at:
        problems.append("HSJ order: references must appear before the appendix")
    for head in ("Data availability", "Declaration of interests", "Funding",
                 "Acknowledgements", "Ethics", "Originality and accuracy",
                 "CRediT authorship contribution statement",
                 "Declaration of generative AI"):
        if head not in main_tex:
            problems.append(f"missing required declaration: {head}")

    # 5 floats and vector artwork
    refs = set(re.findall(r"\\ref\{([^}]+)\}", all_tex))
    figures = tables = 0
    for p in section_files:
        for match in FLOAT.finditer(p.read_text(encoding="utf-8")):
            body = match.group("body")
            outer = re.sub(r"\\begin\{subfigure\}.*?\\end\{subfigure\}", "", body, flags=re.S)
            label = re.search(r"\\label\{([^}]+)\}", outer)
            cap = re.search(r"\\caption(?:\[[^\]]*\])?\{(.*?)\}(?=\s*\\label|\s*\\end)", body, re.S)
            graphic = GRAPHIC.search(body)
            kind = match.group(1)
            if kind.startswith("figure"):
                figures += 1
            else:
                tables += 1
            if not label:
                problems.append(f"{kind} without label")
                continue
            if not cap or not cap.group(1).strip():
                problems.append(f"{label}: empty caption")
            if label.group(1) not in refs:
                problems.append(f"{label.group(1)}: never cited")
            if graphic and not (SRC / f"{graphic.group('file')}.pdf").is_file():
                problems.append(f"{label}: missing vector PDF")
    notes.append(f"figures: {figures} | tables: {tables}")

    # 6 bibliography
    bib = (SRC / "references.bib").read_text(encoding="utf-8")
    keys = set(re.findall(r"@\w+\{([^,]+),", bib))
    cited = set()
    for group in CITE.findall(all_tex):
        cited.update(k.strip() for k in group.split(",") if k.strip())
    notes.append(f"references: {len(keys)} entries, {len(cited)} cited")
    if cited - keys:
        problems.append(f"cited but not in bib: {sorted(cited - keys)}")
    if keys - cited:
        problems.append(f"in bib but never cited: {sorted(keys - cited)}")

    # 7 byte-identity of figures and tables
    compared = 0
    new_files = 0
    redrawn = 0
    for sub in ("figures", "tables"):
        for p in sorted((SRC / sub).rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(SRC)
            if rel in NEW_SINCE_FREEZE:
                new_files += 1
                continue
            if rel in REDESIGNED:
                redrawn += 1
                continue
            q = FROZEN / rel
            if not q.is_file():
                problems.append(f"missing frozen counterpart: {rel}")
                continue
            if hashlib.sha256(p.read_bytes()).digest() != hashlib.sha256(q.read_bytes()).digest():
                problems.append(f"drifted from frozen source: {rel}")
            compared += 1
    notes.append(f"byte-identical figure/table files: {compared}")
    notes.append(f"new since frozen snapshot: {new_files}")
    notes.append(f"deliberately redrawn: {redrawn}")

    # 8 compiled PDF
    if not PDF.is_file():
        problems.append("no compiled PDF")
    else:
        try:
            import pymupdf
            d = pymupdf.open(str(PDF))
            t = "\n".join(d[i].get_text() for i in range(d.page_count))
            notes.append(f"PDF pages: {d.page_count}")
            if "(author?)" in t or "[?]" in t:
                problems.append("unresolved citation placeholder in PDF")
            for s in ("did not support equivalence", "0.0107", "0.1001", "controlled protocol"):
                if s not in t:
                    problems.append(f"PDF missing {s!r}")
        except ImportError:
            notes.append("pymupdf unavailable, PDF content check skipped")

    print("=== Rewrite compliance audit ===")
    for n in notes:
        print("  ", n)
    print()
    if problems:
        print(f"PROBLEMS ({len(problems)}):")
        for p in problems:
            print("  -", p)
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
