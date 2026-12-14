#!/usr/bin/env python3
"""
check_docs.py - keep the prose honest.

Checks that every result number quoted in the documents exists in the generated
tables (tables/ALL_TABLES.md), so the README, CONCLUSIONS.md and the technical
report cannot drift away from what scripts/make_all_tables.py computed.

What is checked in each document
  * every decimal number (e.g. 87.93, +2.75, 0.0062, 40.7%);
  * every count fraction (e.g. 33/45, 5/5) and every discordant-pair split
    written as a:b (e.g. 6:0, 48:50);
  * file hygiene: no carriage returns, no byte-order mark, and ASCII only
    unless the file is listed in NON_ASCII_OK.

What is deliberately not checked
  * integers (step counts, years, dataset sizes): too ambiguous to match;
  * numbers that are part of an identifier or version (Qwen3.5-4B, CC-BY-4.0,
    arXiv ids, numpy 2.2.6), numbers in code blocks and in URLs, and LaTeX
    layout lengths written without a space before the unit (2.6cm, 1.4em);
  * quoted earlier claims: the first column of a Markdown table whose header
    starts with "Earlier statement", and the argument of \\oldclaim{...} in
    LaTeX. Those cells quote superseded numbers on purpose;
  * the few static facts in ALLOW (thresholds, hyper-parameters, licences).

usage:
    python scripts/check_docs.py                      # the repository documents
    python scripts/check_docs.py path/to/main.tex ... # extra files (e.g. the report)
exit status 0 = all quoted numbers are in the tables.
"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DOCS = ["README.md", "README_zh.md", "CONCLUSIONS.md", "DIMENSION_KEY_SOP.md", "artifacts/README.md", "r3/README.md", "report/main.tex", "report/README.md"]
NON_ASCII_OK = {"README_zh.md"}

# static facts that are not results (and therefore not in the tables)
ALLOW = {
    "0.05", "0.025",                     # significance level and the 2-test Bonferroni line
    "0.80", "0.70", "0.85",              # gate criteria written in the run scripts
    "1.0",                               # protocol thresholds ("+1.0 pp", "-1.0 pp")
    "4.30",                              # |t| needed for p < 0.05 with 2 degrees of freedom
    "0.5", "0.58", "0.50",               # share of trainable LoRA parameters (%), from the training logs
    "1.5", "0.4",                        # learning-rate ratios mentioned in the how-to
    "3.23", "6.25",                      # OOS share of Stage-1 rows (50/1,550 and 100/1,600 or 50/800)
    "20.2", "17.7", "62.8", "61.6",      # unfair-row shares (also in tables/legal_stage1_mix)
    "11.39", "88.61", "2.05",            # UNFAIR-ToS class balance and duplicate share, dataset facts
    "0.20",                              # 20% subset fraction
    "24/7",
}
ALLOW_FRACTIONS = {"1/3", "2/3", "50/800", "50/1,550", "100/1,600", "50/100", "33/1,607", "24/7", "1/4"}

NUM = re.compile(r"(?<![A-Za-z0-9_./])[+-]?\d{1,3}(?:,\d{3})*\.\d+|(?<![A-Za-z0-9_./])[+-]?\d+\.\d+")
FRAC = re.compile(r"(?<![A-Za-z0-9_./:-])\d{1,3}(?:,\d{3})*/\d{1,3}(?:,\d{3})*(?![A-Za-z0-9/])")
SPLIT = re.compile(r"(?<![A-Za-z0-9_./:])\d{1,4}:\d{1,4}(?![A-Za-z0-9:])")


def norm(tok):
    return tok.lstrip("+-").replace(",", "")


def strip_noise(text, is_tex):
    """remove the parts of a document whose numbers are not results."""
    text = re.sub(r"```.*?```", lambda m: "\n" * m.group(0).count("\n"), text, flags=re.S)   # fenced code
    text = re.sub(r"`[^`\n]*`", " ", text)                                                    # inline code
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"\barXiv:\s*\d{4}\.\d{4,5}\b", " ", text)
    text = re.sub(r"\b\d{4}\.\d{4,5}\b", " ", text)                                           # bare arXiv ids
    text = re.sub(r"\b10\.\d{4,9}/\S+", " ", text)                                            # DOIs
    text = re.sub(r"\b\d+\.\d+\.\d+(?:\.\d+)*\b", " ", text)                                  # versions like 2.2.6
    text = re.sub(r"\b(?:CC[- ]BY(?:-[A-Z]+)*|Apache)[- ]\d\.\d\b", " ", text)                    # licence names
    text = re.sub(r"\b\d{1,2}:\d{2}(?::\d{2})?\s*(?:UTC|GMT)\b", " ", text)                   # clock times
    text = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", " ", text)                                        # ISO dates
    if is_tex:
        text = re.sub(r"(?<!\\)%.*", "", text)                                                # comments
        text = re.sub(r"\\oldclaim\{(?:[^{}]|\{[^{}]*\})*\}", " ", text)
        text = re.sub(r"\\(?:cite[tp]?|label|ref|input|url|bibitem|includegraphics|hypersetup|usepackage|documentclass|geometry)(?:\[[^\]]*\])?\{[^{}]*\}", " ", text)
        text = re.sub(r"\\href\{[^{}]*\}", " ", text)
        text = re.sub(r"\\texttt\{[^{}]*\}", " ", text)
        text = re.sub(r"(?<![A-Za-z0-9_.])\d+(?:\.\d+)?(?:cm|mm|em|ex|pt)\b", " ", text)       # layout lengths (2.6cm, 1.4em)
        text = text.replace("\\%", "%").replace("\\,", "").replace("$", "")
    return text


def drop_old_claim_cells(text):
    """blank the first column of Markdown tables whose header starts with 'Earlier statement'."""
    out, active = [], False
    for line in text.split("\n"):
        if line.startswith("|"):
            cells = line.split("|")
            if len(cells) > 2 and cells[1].strip().lower().startswith("earlier statement"):
                active = True
            elif active and len(cells) > 2:
                cells[1] = ""
                line = "|".join(cells)
        else:
            active = False
        out.append(line)
    return "\n".join(out)


def tokens(text):
    found = []
    for i, line in enumerate(text.split("\n"), 1):
        for m in FRAC.finditer(line):
            found.append((i, "fraction", m.group(0)))
        masked = FRAC.sub(lambda m: " " * len(m.group(0)), line)
        for m in SPLIT.finditer(masked):
            found.append((i, "split", m.group(0)))
        masked = SPLIT.sub(lambda m: " " * len(m.group(0)), masked)
        for m in NUM.finditer(masked):
            found.append((i, "number", m.group(0)))
    return found


def main():
    tables_path = os.path.join(ROOT, "tables", "ALL_TABLES.md")
    tab = open(tables_path, encoding="utf-8").read()
    known = {"number": set(), "fraction": set(), "split": set()}
    for _, kind, tok in tokens(tab):
        known[kind].add(norm(tok))
    # a/b and a:b are also legitimate when their two integers appear as a pair anywhere in the tables
    known["fraction"] |= {t.replace(" ", "") for t in re.findall(r"\d[\d,]*\s*/\s*\d[\d,]*", tab)}
    known["split"] |= {t.replace(" ", "") for t in re.findall(r"\d+\s*:\s*\d+", tab)}

    files = [os.path.join(ROOT, f) for f in DEFAULT_DOCS if os.path.exists(os.path.join(ROOT, f))] + [os.path.abspath(a) for a in sys.argv[1:]]
    problems, checked = [], 0
    for path in files:
        raw = open(path, "rb").read()
        rel = os.path.relpath(path, ROOT) if path.startswith(ROOT) else path
        if b"\r" in raw:
            problems.append(f"{rel}: contains carriage returns ({raw.count(bytes([13]))})")
        if raw.startswith(b"\xef\xbb\xbf"):
            problems.append(f"{rel}: starts with a byte-order mark")
        text = raw.decode("utf-8")
        if os.path.basename(path) not in NON_ASCII_OK:
            bad = sorted({ch for ch in text if ord(ch) > 127})
            if bad:
                problems.append(f"{rel}: non-ASCII characters {''.join(bad)[:40]!r}")
        is_tex = path.endswith(".tex")
        body = strip_noise(text if is_tex else drop_old_claim_cells(text), is_tex)
        for line_no, kind, tok in tokens(body):
            checked += 1
            n = norm(tok)
            if n in known[kind]:
                continue
            if kind == "number" and (n in ALLOW or n.rstrip("0").rstrip(".") in {a.rstrip("0").rstrip(".") for a in ALLOW}):
                continue
            if kind == "fraction" and n in ALLOW_FRACTIONS:
                continue
            problems.append(f"{rel}:{line_no}: {kind} {tok!r} is not in tables/ALL_TABLES.md")
    if problems:
        print("\n".join(problems))
        print(f"\nFAILED: {len(problems)} problem(s) in {len(files)} file(s); {checked} quoted values checked.")
        sys.exit(1)
    print(f"OK: {checked} quoted values in {len(files)} file(s) all occur in tables/ALL_TABLES.md; files are LF-only and BOM-free.")


if __name__ == "__main__":
    main()
