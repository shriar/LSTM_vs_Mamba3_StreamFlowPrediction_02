"""Find generative-AI stylistic markers in the rewrite manuscript.

Usage: python experiment/scripts/audit_voice.py [path/to/sections]
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

DEFAULT = (Path(__file__).resolve().parent.parent.parent / "Writing"
           / "Manuscript_Rewrite" / "05_LaTeX_Source" / "sections")

# Phrases that read as machine-generated scaffolding in this manuscript.
STOCK = [
    "under one shared", "at this scale", "the safer default", "the result is bounded to",
    "the contribution is", "we therefore describe", "we therefore use", "It does not follow",
    "Two further results", "The practical question", "This study reports", "Every quantity comes from",
    "no new runs were made", "Both patterns are real", "Neither supports", "These limits define",
    "is a hypothesis, not a result", "are reported as diagnostics", "cannot by themselves establish",
    "matched rather than ablated", "is deliberate", "This is conditional forecasting",
    "states the distinction", "the design, not an appendix control", "the contribution is therefore",
    "The decision is not close", "The paragraphs below", "turn that recommendation into",
    "This is the second signature", "both models receive", "Both architectures receive",
    "the same 40-dimensional input", "validation-only tuning budget", "parameter-matched",
    "intervals that exclude zero", "does not support equivalence", "is descriptive",
    "best-depth view is descriptive", "natural next test", "specific to the operating point",
    "The result applies to", "Within those limits",
]

# Rhetorical "X, not Y" / "not X but Y" contrasts.
CONTRAST = [
    r"\bdescriptive, not\b", r"\bnot a causal\b", r"\bnot an? \w+, (?:it|but)\b",
    r"\brather than\b", r"\bnot \w+ but\b", r"\bis not \w+; it is\b",
    r"\bnot a verdict\b", r"\bnot a search\b", r"\bnot a claim\b", r"\bnot a significance\b",
    r"\bnot a 671-basin\b", r"\bnot plotting artifacts\b", r"\bnot supported\b",
    r"\bnot \w+ alone\b", r"\bnot stronger than\b", r"\bnot directly comparable\b",
    r"\bnot close\b", r"\bnot narrow monotonically\b", r"\bnot \w+, which\b",
]

# Triadic list rhythm: "A, B and C" / "A, B, and C" on any clause.
TRIAD = re.compile(r"\b\w+(?:\s\w+){0,3},\s\w+(?:\s\w+){0,3},\s(?:and\s)?\w+")


def strip_tex(text: str) -> str:
    text = re.sub(r"%[^\n]*", "", text)
    text = re.sub(r"\\(?:label|ref|eqref|citep|citet|cite)\{[^}]*\}", "", text)
    text = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?", " ", text)
    text = re.sub(r"[{}\$&%#_^~]", " ", text)
    return re.sub(r"\s+", " ", text)


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    # Scan the main manuscript as well as the section files.
    files = sorted(root.glob("*.tex")) + sorted((root.parent.glob("*.tex")))
    files = sorted(set(files))
    total_stock = total_contrast = total_triad = 0
    print("=== Voice marker audit ===\n")
    for p in files:
        raw = p.read_text(encoding="utf-8")
        text = strip_tex(raw)
        low = text.lower()
        hits: list[str] = []
        for phrase in STOCK:
            n = low.count(phrase.lower())
            if n:
                hits.append(f"  STOCK  {n:>2} x  {phrase}")
                total_stock += n
        for pat in CONTRAST:
            found = re.findall(pat, text, flags=re.I)
            if found:
                hits.append(f"  CONTR  {len(found):>2} x  {pat}")
                total_contrast += len(found)
        triads = TRIAD.findall(text)
        if triads:
            hits.append(f"  TRIAD  {len(triads):>2} x  {triads[:3]}")
            total_triad += len(triads)
        # Paragraph length uniformity in discussion.
        if p.name.startswith("05"):
            paras = [len(strip_tex(x)) for x in re.split(r"\n\s*\n", raw) if len(strip_tex(x)) > 120]
            if paras:
                spread = max(paras) - min(paras)
                hits.append(f"  PARA   {len(paras)} paras, lengths {min(paras)}-{max(paras)} (spread {spread})")
        if hits:
            print(f"--- {p.name} ---")
            for h in hits:
                print(h)
            print()
    print(f"TOTAL: stock={total_stock}  contrast={total_contrast}  triad={total_triad}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
