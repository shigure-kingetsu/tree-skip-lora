#!/usr/bin/env python3
"""
make_all_tables.py - the single source of truth for every number in this project.

It recomputes every table from the per-item prediction files shipped under
artifacts/ (no GPU, no dataset download, only numpy) and writes

    tables/<name>.md          Markdown tables (README / CONCLUSIONS quote these)
    tables/<name>.tex         the same tables as LaTeX tabulars (the report \\input's these)
    tables/<name>_notes.tex   the table notes as \\item lines; a reference to another table is
                              written \\tabref{name}, to be defined by the including document
    tables/ALL_TABLES.md      all Markdown tables in one file
    tables/numbers.json       every computed number, machine readable
    tables/INPUT_SHA256.txt   SHA-256 of every input file that was read

Nothing in the README, CONCLUSIONS.md or the technical report is typed by hand
from a log: if a number is not in tables/, it is not a result of this project.

What is computed for every comparison of two arms
-------------------------------------------------
* the difference on every individual run (subset or seed);
* a run-level two-sided paired t-test over those differences (n = number of
  runs), with the matching 95% t-interval. This is the primary inference: it
  treats the training run as the unit of replication;
* a 10,000-resample item-level paired bootstrap of the mean difference. Test
  items are resampled with replacement and the SAME resample is applied to
  every run and arm; the trained models are held fixed. It therefore measures
  test-set sampling uncertainty for the runs that were actually trained, and
  NOT run-to-run training variance. Macro PR-AUC uses the tie-safe step
  average precision in every resample; the matched-specificity recall is
  re-matched inside every resample;
* exact two-sided McNemar (binomial sign) tests on paired binary outcomes of
  individual runs where the protocol asks for them (legal 20%, CLINC150) and
  for the single-run comparisons (DebugBench 19-class, the Chinese case);
* the number of tests in the table and the Bonferroni line. A raw p-value
  below 0.05 is never called "significant" on its own.

Determinism
-----------
The bootstrap uses numpy.random.RandomState (frozen legacy stream) with an
explicit int64 dtype and integer-valued weights, so the output is identical
across platforms. `--check` recomputes everything and fails if any file under
tables/ would change.

usage:
    python scripts/make_all_tables.py            # write tables/
    python scripts/make_all_tables.py --check    # verify tables/ is up to date
"""
import argparse
import datetime
import gzip
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter, OrderedDict, defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ART = "artifacts"
N_BOOT = 10000
SEED = 20261212
CHUNK = 1000
ALPHA = 0.05
PROTOCOL_STAMP_UTC = "2026-12-11 17:03:36"     # DigiCert token of the Round-2 protocol in prereg/ (Sectigo: 17:03:38)

INPUTS = OrderedDict()      # relative path -> sha256 of every file read
NUM = OrderedDict()         # everything that ends up in numbers.json
XCHECK = {"files": 0, "fields": 0, "max_abs_diff": 0.0}


# =============================================================================
# I/O
# =============================================================================
def read_bytes(relpath):
    with open(os.path.join(ROOT, relpath.replace("/", os.sep)), "rb") as f:
        b = f.read()
    INPUTS[relpath] = hashlib.sha256(b).hexdigest()
    if relpath.endswith(".gz"):          # Round-3 node predictions are shipped gzip-compressed (mtime 0, reproducible)
        b = gzip.decompress(b)
    return b


def exists(relpath):
    return os.path.exists(os.path.join(ROOT, relpath.replace("/", os.sep)))


def load_jsonl(relpath):
    return [json.loads(l) for l in read_bytes(relpath).decode("utf-8").split("\n") if l.strip()]


def load_json(relpath):
    return json.loads(read_bytes(relpath).decode("utf-8"))


def load_lines(relpath):
    return read_bytes(relpath).decode("utf-8").split("\n")


# =============================================================================
# statistics (pure python, no scipy)
# =============================================================================
def _betacf(a, b, x):
    """continued fraction for the incomplete beta function (modified Lentz)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, 500):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < 1e-15:
            break
    return h


def betainc(a, b, x):
    """regularized incomplete beta I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    bt = math.exp(ln)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def t_two_sided_p(t, df):
    if not math.isfinite(t):
        return 0.0
    return betainc(df / 2.0, 0.5, df / (df + t * t))


def t_crit(df, alpha=ALPHA):
    lo, hi = 0.0, 1000.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if t_two_sided_p(mid, df) > alpha:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def paired_t(d):
    """run-level paired t-test on a list of per-run differences."""
    n = len(d)
    mean = math.fsum(d) / n
    out = {"n": n, "mean": mean, "diffs": list(d), "wins": sum(1 for x in d if x > 0),
           "losses": sum(1 for x in d if x < 0), "sd": None, "t": None, "df": None, "p": None,
           "ci_lo": None, "ci_hi": None}
    if n < 2:
        return out
    sd = math.sqrt(math.fsum((x - mean) ** 2 for x in d) / (n - 1))
    se = sd / math.sqrt(n)
    out["sd"], out["df"] = sd, n - 1
    if se == 0.0:
        out["t"] = float("inf") if mean > 0 else (float("-inf") if mean < 0 else 0.0)
        out["p"] = 0.0 if mean != 0 else 1.0
        out["ci_lo"] = out["ci_hi"] = mean
        return out
    t = mean / se
    tc = t_crit(n - 1)
    out["t"], out["p"] = t, t_two_sided_p(t, n - 1)
    out["ci_lo"], out["ci_hi"] = mean - tc * se, mean + tc * se
    return out


def mcnemar_exact(b, c):
    """exact two-sided binomial sign test on discordant pairs (b = first-only, c = second-only)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, 2 * tail / (2 ** n))


def boot_summary(d):
    a = np.sort(np.asarray(d, dtype=np.float64))
    B = len(a)
    lo = float(a[int(0.025 * B)])
    hi = float(a[min(B - 1, int(0.975 * B))])
    p = min(1.0, 2.0 * min(float((a <= 0).sum()) / B, float((a >= 0).sum()) / B))
    return {"ci_lo": lo, "ci_hi": hi, "p": p, "B": B}


def weight_chunks(n_items, n_boot, seed, chunk=CHUNK):
    """yield (b, n_items) float64 matrices of multinomial resampling counts."""
    rs = np.random.RandomState(seed)
    done = 0
    while done < n_boot:
        b = min(chunk, n_boot - done)
        idx = rs.randint(0, n_items, size=(b, n_items), dtype=np.int64)
        idx += (np.arange(b, dtype=np.int64) * n_items)[:, None]
        yield np.bincount(idx.ravel(), minlength=b * n_items).reshape(b, n_items).astype(np.float64)
        done += b


def seqsum(a):
    """strictly sequential (order-deterministic) sum along the last axis."""
    return np.cumsum(a, axis=-1)[..., -1]


def sdiv(num, den):
    num = np.asarray(num, dtype=np.float64)
    den = np.asarray(den, dtype=np.float64)
    return np.divide(num, den, out=np.zeros(np.broadcast(num, den).shape, dtype=np.float64), where=den > 0)


# =============================================================================
# formatting
# =============================================================================
def P(x, nd=2):
    return "n/a" if x is None else f"{x * 100:.{nd}f}"


def D(x, nd=2):
    return "n/a" if x is None else f"{x * 100:+.{nd}f}"


def PV(p):
    if p is None:
        return "n/a"
    if p < 0.0001:
        return "<0.0001"
    return f"{p:.4f}"


def PB(b):
    """bootstrap p-value from a boot_summary dict; the smallest reportable value is 2 / B."""
    if not b:
        return "n/a"
    if b["p"] <= 0.0:
        return f"<{2.0 / b['B']:.4f}"
    return f"{b['p']:.4f}"


def BC(b):
    """bootstrap percentile interval from a boot_summary dict."""
    return "n/a" if not b else CI(b["ci_lo"], b["ci_hi"])


def BCI(b):
    return "n/a" if not b else CI(b["ci_lo"], b["ci_hi"]) + ", p=" + PB(b)


def TS(t):
    if t is None:
        return "n/a"
    if not math.isfinite(t):
        return "inf" if t > 0 else "-inf"
    return f"{t:+.2f}"


def CI(lo, hi):
    return "n/a" if lo is None else f"[{lo * 100:+.2f}, {hi * 100:+.2f}]"


def frac(k, n):
    return f"{k}/{n}"


def tex(s):
    """escape plain text for LaTeX; signed numbers get math-mode signs, comparison signs become symbols."""
    s = str(s)
    assert "\\" not in s and "$" not in s, s
    s = s.replace("{", "@@LB@@").replace("}", "@@RB@@")
    for a, b in (("&", r"\&"), ("%", r"\%"), ("#", r"\#"), ("_", r"\_"), ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}")):
        s = s.replace(a, b)
    s = s.replace("@@LB@@", r"\{").replace("@@RB@@", r"\}")
    s = s.replace("->", "@@ARROW@@").replace(">=", "@@GE@@").replace("<=", "@@LE@@")
    s = s.replace("--", "-{}-")              # two hyphens stay two hyphens: no en-dash ligature in the PDF
    s = re.sub(r"(?<![A-Za-z0-9.])([+-])(?=\d)", lambda m: "$" + m.group(1) + "$", s)
    s = s.replace("<", "$<$").replace(">", "$>$")
    s = s.replace("@@ARROW@@", r"$\rightarrow$").replace("@@GE@@", r"$\geq$").replace("@@LE@@", r"$\leq$")
    return s


NOTE_REF = re.compile(r"\[\[([a-z0-9_]+)\]\]")      # [[table_name]] inside a note


class Table:
    """rows are lists of cells; ('__group__', text) is a spanning label row; ('__sep__',) a rule."""

    def __init__(self, name, title, header, rows, notes=None, tex_out=True, tex_spec=None):
        self.name, self.title, self.header, self.rows = name, title, header, rows
        self.notes = notes or []
        self.tex_out = tex_out
        self.tex_spec = tex_spec        # LaTeX column spec; P{width} is a ragged-right paragraph column defined by the report
        for r in rows:
            if r[0] not in ("__group__", "__sep__"):
                assert len(r) == len(header), (name, len(r), len(header), r)
                assert all("|" not in str(c) for c in r), (name, r)

    def to_md(self):
        out = ["### " + self.title, "", "| " + " | ".join(self.header) + " |",
               "|" + "|".join([":---"] + ["---:"] * (len(self.header) - 1)) + "|"]
        for r in self.rows:
            if r[0] == "__sep__":
                continue
            if r[0] == "__group__":
                out.append("| **" + r[1] + "** |" + " |" * (len(self.header) - 1))
            else:
                out.append("| " + " | ".join(str(c) for c in r) + " |")
        if self.notes:
            out.append("")
            out.extend("- " + NOTE_REF.sub(r"table \1", n) for n in self.notes)
        return "\n".join(out) + "\n"

    def to_tex(self):
        n = len(self.header)
        spec = self.tex_spec or ("l" + "r" * (n - 1))
        kinds = [k[0] for k in re.findall(r"P\{[^}]*\}|[lrc]", spec)]
        assert len(kinds) == n, (self.name, spec, n)

        def head(text, kind):
            if kind == "P" or len(text) <= 8 or " " not in text or text.startswith((">=", "<=")):
                return tex(text)
            lines_wanted = 2 if len(text) <= 26 else 3
            width = max(8, -(-len(text) // lines_wanted) + 1)
            lines, cur = [], ""
            for word in text.split(" "):
                if cur and len(cur) + 1 + len(word) > width:
                    lines.append(cur)
                    cur = word
                else:
                    cur = (cur + " " + word) if cur else word
            lines.append(cur)
            return r"\shortstack[" + ("l" if kind == "l" else "r") + "]{" + r"\\".join(tex(x) for x in lines) + "}"

        out = ["% generated by scripts/make_all_tables.py - do not edit by hand",
               r"\begin{tabular}{" + spec + "}", r"\toprule",
               " & ".join(head(h, k) for h, k in zip(self.header, kinds)) + r" \\", r"\midrule"]
        for r in self.rows:
            if r[0] == "__sep__":
                out.append(r"\midrule")
            elif r[0] == "__group__":
                out.append(r"\multicolumn{" + str(n) + r"}{l}{\textit{" + tex(r[1]) + r"}} \\")
            else:
                out.append(" & ".join(tex(c) for c in r) + r" \\")
        out += [r"\bottomrule", r"\end{tabular}"]
        return "\n".join(out) + "\n"

    def to_tex_notes(self):
        """the table notes as LaTeX \\item lines (the report wraps them in a list).

        A note refers to another table as [[name]]. In LaTeX that becomes \\tabref{name}, which the
        including document defines (the report uses Table~\\ref{tab:name}); tables that exist only as
        Markdown are cited by file name.
        """
        known = {t.name: t.tex_out for t in TABLES}
        out, uses_ref = ["% generated by scripts/make_all_tables.py - do not edit by hand"], False
        for n in self.notes:
            parts = NOTE_REF.split(n)
            line = ""
            for i, part in enumerate(parts):
                if i % 2 == 0:
                    line += tex(part)
                    continue
                assert part in known, (self.name, part)
                if known[part]:
                    line += r"\tabref{" + part + "}"
                    uses_ref = True
                else:
                    line += r"the repository file \texttt{tables/" + tex(part) + ".md}"
            out.append(r"\item " + line)
        if uses_ref:
            out.insert(1, r"% \tabref{name} is defined by the including document, e.g. \newcommand{\tabref}[1]{Table~\ref{tab:#1}}")
        return "\n".join(out) + "\n"


TABLES = []


def add_table(*a, **k):
    t = Table(*a, **k)
    TABLES.append(t)
    return t


def xcheck(label, mine, theirs, tol=1e-9):
    """compare a recomputed value with the value stored in a per-run result JSON."""
    if isinstance(theirs, dict):
        for k, v in theirs.items():
            if k == "val_path":
                continue
            if k not in mine:
                raise SystemExit(f"cross-check: {label}.{k} is in the result JSON but was not recomputed")
            xcheck(f"{label}.{k}", mine[k], v, tol)
        return
    if isinstance(theirs, list):
        assert len(mine) == len(theirs), label
        for i, (a, b) in enumerate(zip(mine, theirs)):
            xcheck(f"{label}[{i}]", a, b, tol)
        return
    if isinstance(theirs, bool) or theirs is None or isinstance(theirs, str):
        if mine != theirs:
            raise SystemExit(f"cross-check FAILED: {label}: recomputed {mine!r} != stored {theirs!r}")
        XCHECK["fields"] += 1
        return
    diff = abs(float(mine) - float(theirs))
    XCHECK["fields"] += 1
    XCHECK["max_abs_diff"] = max(XCHECK["max_abs_diff"], diff)
    if diff > tol:
        raise SystemExit(f"cross-check FAILED: {label}: recomputed {mine!r} != stored {theirs!r}")


# =============================================================================
# generic comparison machinery
# =============================================================================
def compare(units, get_point, get_rep, metrics, B):
    """
    units      : list of unit labels (runs)
    get_point  : f(unit, metric) -> (value_a, value_b) point estimates on the real test set
    get_rep    : f(unit, metric) -> (rep_a, rep_b) bootstrap replicate vectors, or None
    returns    : {metric: {run-level t-test fields, bootstrap fields, a_mean, b_mean}}
    """
    out = OrderedDict()
    for m in metrics:
        a = [get_point(u, m)[0] for u in units]
        b = [get_point(u, m)[1] for u in units]
        r = paired_t([x - y for x, y in zip(a, b)])
        r["a"], r["b"] = a, b
        r["a_mean"], r["b_mean"] = math.fsum(a) / len(a), math.fsum(b) / len(b)
        reps = [get_rep(u, m) for u in units] if B else [None]
        if all(x is not None for x in reps) and B:
            acc = np.zeros(B)
            for ra, rb in reps:
                acc += ra - rb
            r["boot"] = boot_summary(acc / len(units))
        else:
            r["boot"] = None
        out[m] = r
    return out


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        f = float(o)
        if not math.isfinite(f):
            return str(f)
        return float(f"{f:.12g}")
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    return o


# =============================================================================
# 1. LEGAL: LexGLUE UNFAIR-ToS (Saul-7B)
# =============================================================================
LET9 = "ABCDEFGHI"
LEGAL_METRICS = ["mac_pr_auc", "rec_at_flat_spec", "glob_unfair_rec", "glob_clean_spec", "glob_mic8", "glob_mac8",
                 "pc_mic8", "pc_mac8", "lex9_mic", "lex9_mac", "arg_mic8", "arg_mac8", "test_top1", "val_top1",
                 "bin_auc", "rec_at_flat_spec_maxprob"]
LEGAL_NAMES = OrderedDict([
    ("mac_pr_auc", "Macro PR-AUC (8 unfair classes, tie-safe)"),
    ("rec_at_flat_spec", "UnfairRec at Flat's clean specificity"),
    ("glob_unfair_rec", "UnfairRec (Global Val-T operating point)"),
    ("glob_clean_spec", "CleanSpec (Global Val-T operating point)"),
    ("glob_mic8", "Global Val-T 8-class Micro-F1"),
    ("glob_mac8", "Global Val-T 8-class Macro-F1"),
    ("pc_mic8", "Per-class Val-T 8-class Micro-F1"),
    ("pc_mac8", "Per-class Val-T 8-class Macro-F1"),
    ("lex9_mic", "Official 9-class Micro-F1 (per-class Val-T)"),
    ("lex9_mac", "Official 9-class Macro-F1 (per-class Val-T)"),
    ("arg_mic8", "Argmax 8-class Micro-F1"),
    ("arg_mac8", "Argmax 8-class Macro-F1"),
    ("test_top1", "Test Top-1 (any gold label)"),
    ("val_top1", "Validation Top-1 (any gold label)"),
    ("bin_auc", "Unfair-vs-fair ROC-AUC (score 1 - p(Fair))"),
    ("rec_at_flat_spec_maxprob", "UnfairRec at Flat's clean specificity (score = max class prob)"),
])
LEGAL_PRIMARY_20 = ["mac_pr_auc", "rec_at_flat_spec"]
LEGAL_PRIMARY_100 = ["mac_pr_auc", "glob_mic8"]
NO_BOOT = {"val_top1", "bin_auc"}


def legal_set_counts(G, S):
    tp = [int((G[:, c] & S[:, c]).sum()) for c in range(8)]
    fp = [int((~G[:, c] & S[:, c]).sum()) for c in range(8)]
    fn = [int((G[:, c] & ~S[:, c]).sum()) for c in range(8)]
    return tp, fp, fn


def legal_set_metrics(G, S):
    """same arithmetic, in the same order, as recipes/unfair_tos_saul7b/score_lexglue.py::compute_metrics."""
    tp, fp, fn = legal_set_counts(G, S)
    f1s = [(2 * tp[c] / (2 * tp[c] + fp[c] + fn[c])) if (2 * tp[c] + fp[c] + fn[c]) else 0.0 for c in range(8)]
    tp8, fp8, fn8 = sum(tp), sum(fp), sum(fn)
    mic8 = 2 * tp8 / (2 * tp8 + fp8 + fn8) if (2 * tp8 + fp8 + fn8) else 0.0
    mac8 = sum(f1s) / 8.0
    gf = ~G.any(1)
    sf = ~S.any(1)
    tp_f, fp_f, fn_f = int((gf & sf).sum()), int((~gf & sf).sum()), int((gf & ~sf).sum())
    f1_f = 2 * tp_f / (2 * tp_f + fp_f + fn_f) if (2 * tp_f + fp_f + fn_f) else 0.0
    tp9, fp9, fn9 = tp8 + tp_f, fp8 + fp_f, fn8 + fn_f
    mic9 = 2 * tp9 / (2 * tp9 + fp9 + fn9) if (2 * tp9 + fp9 + fn9) else 0.0
    mac9 = (sum(f1s) + f1_f) / 9.0
    fair_tot, unfair_tot = int(gf.sum()), int((~gf).sum())
    det = int((~gf & ~sf).sum())
    return {"mic8": mic8, "mac8": mac8, "mic9": mic9, "mac9": mac9,
            "clean_spec": tp_f / fair_tot if fair_tot else 0.0,
            "unfair_rec": det / unfair_tot if unfair_tot else 0.0}


def ap_tiesafe(y, s):
    """tie-safe step average precision: items with equal scores enter together."""
    order = np.argsort(-s, kind="stable")
    ys = y[order].astype(np.float64)
    ss = s[order]
    ends = np.r_[np.nonzero(np.diff(ss) != 0)[0], len(ss) - 1]
    ctp = np.cumsum(ys)[ends]
    tot = ctp[-1]
    if tot == 0:
        return 0.0
    posb = np.diff(np.r_[0.0, ctp])
    return float(seqsum(posb / tot * ctp / (ends + 1.0)))


def roc_auc(y, s):
    """Mann-Whitney AUC with mid-ranks for ties."""
    order = np.argsort(s, kind="stable")
    ss = s[order]
    ranks = np.empty(len(s))
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    npos, nneg = int(y.sum()), int((~y).sum())
    return float((ranks[y].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))


def rec_at_tn(score, fair, tn_required):
    """most permissive threshold that leaves at least tn_required fair clauses at or below it."""
    neg = np.sort(score[fair])
    thr = -np.inf if tn_required <= 0 else neg[min(len(neg), tn_required) - 1]
    det = score > thr
    return float(det[~fair].mean()), float((score[fair] <= thr).mean()), det


class LegalRun:
    def __init__(self, d, name):
        self.dir, self.name = d, name
        vrows = load_jsonl(f"{ART}/{d}/preds/{name}-val.jsonl")
        trows = load_jsonl(f"{ART}/{d}/preds/{name}-test.jsonl")
        self.ids_t = [r["id"] for r in trows]
        self.ids_v = [r["id"] for r in vrows]

        def mats(rows):
            n = len(rows)
            G = np.zeros((n, 8), dtype=bool)
            for i, r in enumerate(rows):
                for c in r["labels"]:
                    G[i, c] = True
            Pm = np.array([r["probs"] for r in rows], dtype=np.float64)
            pred = np.array([LET9.index(r["pred"]) for r in rows])
            top1 = np.array([r["pred"] in (r.get("valid_answers") or [r["answer"]]) for r in rows])
            return G, Pm, pred, top1

        self.Gv, self.Pv, self.predv, self.top1v = mats(vrows)
        self.G, self.Pt, self.pred, self.top1 = mats(trows)
        self.fair = ~self.G.any(1)
        # ---- thresholds tuned on validation only (same grid and tie-breaking as the recipe scorer)
        best_tau, best_score = 0.5, -1.0
        for ti in range(10, 85, 5):
            tau = ti / 100.0
            m = legal_set_metrics(self.Gv, self.Pv[:, 1:] >= tau)
            sc = 0.5 * (m["mic8"] + m["mac8"])
            if sc > best_score:
                best_score, best_tau = sc, tau
        per = []
        for c in range(8):
            bt, bf = 0.3, -1.0
            g = self.Gv[:, c]
            for ti in range(5, 90, 5):
                t = ti / 100.0
                s = self.Pv[:, c + 1] >= t
                tp, fp, fn = int((g & s).sum()), int((~g & s).sum()), int((g & ~s).sum())
                f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
                if f1 > bf:
                    bf, bt = f1, t
            per.append(bt)
        self.tau, self.per = best_tau, per
        self.S_arg = np.zeros_like(self.G)
        for i, p in enumerate(self.pred):
            if p > 0:
                self.S_arg[i, p - 1] = True
        self.S_glob = self.Pt[:, 1:] >= self.tau
        self.S_per = self.Pt[:, 1:] >= np.array(self.per)[None, :]
        self.aps = [ap_tiesafe(self.G[:, c], self.Pt[:, c + 1]) for c in range(8)]
        self.m_arg = legal_set_metrics(self.G, self.S_arg)
        self.m_glob = legal_set_metrics(self.G, self.S_glob)
        self.m_per = legal_set_metrics(self.G, self.S_per)
        self.score = 1.0 - self.Pt[:, 0]                 # pre-registered detection score: 1 - p(Fair)
        self.score_max = self.Pt[:, 1:].max(1)           # sensitivity variant: max unfair-class probability
        self.tn_glob = int((self.fair & ~self.S_glob.any(1)).sum())
        self.val = {
            "val_top1": float(self.top1v.sum()) / len(vrows), "test_top1": float(self.top1.sum()) / len(trows),
            "mac_pr_auc": sum(self.aps) / 8.0,
            "glob_unfair_rec": self.m_glob["unfair_rec"], "glob_clean_spec": self.m_glob["clean_spec"],
            "glob_mic8": self.m_glob["mic8"], "glob_mac8": self.m_glob["mac8"],
            "pc_mic8": self.m_per["mic8"], "pc_mac8": self.m_per["mac8"],
            "lex9_mic": self.m_per["mic9"], "lex9_mac": self.m_per["mac9"],
            "arg_mic8": self.m_arg["mic8"], "arg_mac8": self.m_arg["mac8"],
            "bin_auc": roc_auc(~self.fair, self.score),
            "bin_ap": ap_tiesafe(~self.fair, self.score),
        }
        self.counts = {"n_val": len(vrows), "n_test": len(trows), "val_top1": int(self.top1v.sum()),
                       "test_top1": int(self.top1.sum()), "unfair_det": int((~self.fair & self.S_glob.any(1)).sum()),
                       "unfair_tot": int((~self.fair).sum()), "fair_ok": self.tn_glob, "fair_tot": int(self.fair.sum())}
        self.rep = {}
        # ---- re-derive the per-run result JSON written on the training machine
        rj = f"{ART}/{d}/results/{name}.json"
        if exists(rj):
            XCHECK["files"] += 1
            mine = {"val_top1": self.val["val_top1"], "test_top1": self.val["test_top1"], "mac_pr_auc": self.val["mac_pr_auc"],
                    "glob_tau": self.tau, "per_cls_thrs": self.per, "argmax": self.m_arg, "glob_val_t": self.m_glob,
                    "per_cls_val_t": self.m_per}
            xcheck(f"{d}/{name}", mine, load_json(rj))

    def set_partner(self, flat):
        """matched-specificity metrics are defined relative to the Flat arm of the same run."""
        self.flat = flat
        self.val["rec_at_flat_spec"], self.spec_matched, self.det_matched = rec_at_tn(self.score, self.fair, flat.tn_glob)
        self.val["rec_at_flat_spec_maxprob"], _, _ = rec_at_tn(self.score_max, self.fair, flat.tn_glob)
        self.curve = {}
        nf = int(self.fair.sum())
        for spec in (0.99, 0.98, 0.97, 0.96, 0.95):
            self.curve[spec] = rec_at_tn(self.score, self.fair, int(math.ceil(spec * nf - 1e-9)))[0]

    # ---- bootstrap -----------------------------------------------------------
    def boot_prepare(self):
        G = self.G
        gf = self.fair
        self._pre = {}
        for nm, S in (("arg", self.S_arg), ("glob", self.S_glob), ("pc", self.S_per)):
            sf = ~S.any(1)
            self._pre[nm] = {"TP": (G & S).astype(np.float64), "FP": (~G & S).astype(np.float64),
                             "FN": (G & ~S).astype(np.float64), "tpf": (gf & sf).astype(np.float64),
                             "fpf": (~gf & sf).astype(np.float64), "fnf": (gf & ~sf).astype(np.float64),
                             "det": (~gf & ~sf).astype(np.float64)}
        self._gf = gf.astype(np.float64)
        self._gu = (~gf).astype(np.float64)
        self._top1 = self.top1.astype(np.float64)
        self._ap = []
        for c in range(8):
            s = self.Pt[:, c + 1]
            order = np.argsort(-s, kind="stable")
            ss = s[order]
            ends = np.r_[np.nonzero(np.diff(ss) != 0)[0], len(ss) - 1]
            self._ap.append((order, ends, self.G[order, c].astype(np.float64)))
        self._neg = {}
        self._pos = {}
        for nm, sc in (("rec_at_flat_spec", self.score), ("rec_at_flat_spec_maxprob", self.score_max)):
            ni = np.nonzero(self.fair)[0]
            o = np.argsort(sc[ni], kind="stable")
            self._neg[nm] = (ni[o], sc[ni][o])
            pi = np.nonzero(~self.fair)[0]
            self._pos[nm] = (pi, sc[pi])
        self._flat_tn = (self.flat.fair & ~self.flat.S_glob.any(1)).astype(np.float64)
        self._acc = defaultdict(list)

    def boot_chunk(self, W):
        def setm(nm):
            d = self._pre[nm]
            TP, FP, FN = W @ d["TP"], W @ d["FP"], W @ d["FN"]
            f1 = sdiv(2 * TP, 2 * TP + FP + FN)
            tp8, fp8, fn8 = seqsum(TP), seqsum(FP), seqsum(FN)
            tpf, fpf, fnf = W @ d["tpf"], W @ d["fpf"], W @ d["fnf"]
            f1f = sdiv(2 * tpf, 2 * tpf + fpf + fnf)
            return {"mic8": sdiv(2 * tp8, 2 * tp8 + fp8 + fn8), "mac8": seqsum(f1) / 8.0,
                    "mic9": sdiv(2 * (tp8 + tpf), 2 * (tp8 + tpf) + fp8 + fpf + fn8 + fnf),
                    "mac9": (seqsum(f1) + f1f) / 9.0,
                    "clean_spec": sdiv(tpf, W @ self._gf), "unfair_rec": sdiv(W @ d["det"], W @ self._gu)}

        a, g, p = setm("arg"), setm("glob"), setm("pc")
        A = self._acc
        A["test_top1"].append((W @ self._top1) / W.shape[1])
        A["arg_mic8"].append(a["mic8"]); A["arg_mac8"].append(a["mac8"])
        A["glob_mic8"].append(g["mic8"]); A["glob_mac8"].append(g["mac8"])
        A["glob_unfair_rec"].append(g["unfair_rec"]); A["glob_clean_spec"].append(g["clean_spec"])
        A["pc_mic8"].append(p["mic8"]); A["pc_mac8"].append(p["mac8"])
        A["lex9_mic"].append(p["mic9"]); A["lex9_mac"].append(p["mac9"])
        # tie-safe macro average precision
        ap_sum = np.zeros(W.shape[0])
        for order, ends, ys in self._ap:
            w = W[:, order]
            cw = np.cumsum(w, axis=1)[:, ends]
            cwp = np.cumsum(w * ys[None, :], axis=1)[:, ends]
            posb = np.diff(np.concatenate([np.zeros((w.shape[0], 1)), cwp], axis=1), axis=1)
            tot = cwp[:, -1:]
            with np.errstate(divide="ignore", invalid="ignore"):
                term = np.where(posb > 0, posb / tot * cwp / cw, 0.0)
            ap = seqsum(term)
            ap[tot[:, 0] == 0] = 0.0
            ap_sum += ap
        A["mac_pr_auc"].append(ap_sum / 8.0)
        # recall at the Flat arm's clean specificity, re-matched in every resample
        tn_req = W @ self._flat_tn
        for nm in ("rec_at_flat_spec", "rec_at_flat_spec_maxprob"):
            ni, sneg = self._neg[nm]
            pi, spos = self._pos[nm]
            cw = np.cumsum(W[:, ni], axis=1)
            j = np.argmax(cw >= (tn_req[:, None] - 0.5), axis=1)
            thr = sneg[j]
            thr = np.where(tn_req <= 0.5, -np.inf, thr)
            wp = W[:, pi]
            det = (spos[None, :] > thr[:, None]).astype(np.float64)
            A[nm].append(sdiv(seqsum(wp * det), seqsum(wp)))

    def boot_finish(self):
        self.rep = {k: np.concatenate(v) for k, v in self._acc.items()}
        del self._acc, self._pre, self._ap, self._neg, self._pos


def legal_gate(d, tree_name, json_name, n_gates=3):
    rows = load_jsonl(f"{ART}/{d}/preds/{tree_name}-val.jsonl")
    by = defaultdict(list)
    for r in rows:
        by[r["task"]].append(r)
    rep = {"min_rec": 0.80, "min_f1": 0.70, "nodes": OrderedDict(), "passed": True}
    for task in sorted(by):
        trs = by[task]
        if task.startswith("L1_"):
            tp = sum(1 for r in trs if r["answer"] == "A" and r["pred"] == "A")
            fp = sum(1 for r in trs if r["answer"] == "B" and r["pred"] == "A")
            fn = sum(1 for r in trs if r["answer"] == "A" and r["pred"] == "B")
            tn = sum(1 for r in trs if r["answer"] == "B" and r["pred"] == "B")
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            rec = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
            y = np.array([r["answer"] == "A" for r in trs])
            sc = np.array([r["probs"][0] for r in trs], dtype=np.float64)
            ok = (rec >= 0.80) and (f1 >= 0.70)
            if not ok:
                rep["passed"] = False
            rep["nodes"][task] = {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": prec, "recall": rec, "f1": f1,
                                  "pr_auc": ap_tiesafe(y, sc), "acc": (tp + tn) / len(trs),
                                  "always_no_acc": (tn + fp) / len(trs), "always_no_f1": 0.0, "passed": ok}
        else:
            okc = sum(1 for r in trs if r["pred"] in (r.get("valid_answers") or [r["answer"]]))
            rep["nodes"][task] = {"correct": okc, "total": len(trs), "multi_label_acc": okc / len(trs)}
    rj = f"{ART}/{d}/results/{json_name}.json"
    XCHECK["files"] += 1
    xcheck(f"{d}/{json_name}", rep, load_json(rj))
    return rep


def build_legal(B, seed):
    V4, R2 = "legal_rework", "rework_r2/legal"
    cells = OrderedDict()
    for s, sd in (("s0", 42), ("s1", 43), ("s2", 44)):
        cells["20_" + s] = {"flat": (V4, f"flat20_{s}"), "rebal": (R2, f"rebal20_{s}"), "tree": (V4, f"skip20_{s}"),
                            "gate": (V4, f"tree20_{s}", f"gate_20_{s}"), "seed": sd, "subset": s}
    cells["20_s0"]["tree4"] = (V4, "skip4_20_s0")
    cells["20_s0"]["gate4"] = (V4, "tree4_20_s0", "gate_tree4_20_s0")
    for s, sd in (("s3", 45), ("s4", 46)):
        cells["20_" + s] = {"flat": (R2, f"flat20_{s}"), "rebal": (R2, f"rebal20_{s}"), "tree": (R2, f"skip20_{s}"),
                            "gate": (R2, f"tree20_{s}", f"gate_20_{s}"), "seed": sd, "subset": s}
    for sd in (142, 242):
        cells[f"20_s0_sd{sd}"] = {"flat": (R2, f"flat20_s0_sd{sd}"), "rebal": (R2, f"rebal20_s0_sd{sd}"),
                                  "tree": (R2, f"skip20_s0_sd{sd}"),
                                  "gate": (R2, f"tree20_s0_sd{sd}", f"gate_20_s0_sd{sd}"), "seed": sd, "subset": "s0"}
    cells["100_seed42"] = {"flat": (V4, "flat100_seed42"), "tree": (V4, "skip100_seed42"), "rebal": (R2, "rebal100_seed42"),
                           "tree4": (V4, "skip4_100_seed42"), "gate": (V4, "tree100_seed42", "gate_100_seed42"),
                           "gate4": (V4, "tree4_100_seed42", "gate_tree4_100_seed42"), "seed": 42, "subset": "100%"}
    for sd in (43, 44):
        cells[f"100_seed{sd}"] = {"flat": (R2, f"flat100_seed{sd}"), "tree": (R2, f"skip100_seed{sd}"),
                                  "gate": (R2, f"tree100_seed{sd}", f"gate_100_seed{sd}"), "seed": sd, "subset": "100%"}
    runs = OrderedDict()
    for cname, c in cells.items():
        for arm in ("flat", "rebal", "tree", "tree4"):
            if arm in c:
                runs[(cname, arm)] = LegalRun(*c[arm])
    zs = LegalRun(V4, "zeroshot")
    ref = runs[("20_s0", "flat")]
    for k, r in list(runs.items()) + [(("zeroshot", "zs"), zs)]:
        assert r.ids_t == ref.ids_t and (r.G == ref.G).all() and r.ids_v == ref.ids_v and (r.Gv == ref.Gv).all(), k
    for (cname, arm), r in runs.items():
        r.set_partner(runs[(cname, "flat")])
    zs.set_partner(zs)
    # ---- bootstrap
    if B:
        for r in runs.values():
            r.boot_prepare()
        for W in weight_chunks(len(ref.ids_t), B, seed):
            for r in runs.values():
                r.boot_chunk(W)
        for r in runs.values():
            r.boot_finish()

    def cmp_block(units, a, b, metrics=LEGAL_METRICS):
        def gp(u, m):
            return runs[(u, a)].val[m], runs[(u, b)].val[m]

        def gr(u, m):
            if m in NO_BOOT:
                return None
            return runs[(u, a)].rep[m], runs[(u, b)].rep[m]
        return compare(units, gp, gr, metrics, B)

    U20 = ["20_s0", "20_s1", "20_s2", "20_s3", "20_s4"]
    USD = ["20_s0", "20_s0_sd142", "20_s0_sd242"]
    U100 = ["100_seed42", "100_seed43", "100_seed44"]
    PAIRS = [("tree", "flat"), ("tree", "rebal"), ("rebal", "flat")]
    ARMN = {"flat": "Flat->Flat", "rebal": "RebalFlat->Flat", "tree": "Tree->Skip", "tree4": "Tree4->Skip"}
    cmp20 = {f"{a}-{b}": cmp_block(U20, a, b) for a, b in PAIRS}
    cmpsd = {f"{a}-{b}": cmp_block(USD, a, b) for a, b in PAIRS}
    cmp100 = {"tree-flat": cmp_block(U100, "tree", "flat")}
    cmp_v4 = {"tree-flat": cmp_block(["20_s0", "20_s1", "20_s2"], "tree", "flat")}
    single = OrderedDict()
    for label, u, a, b in (("100_seed42: RebalFlat - Flat", "100_seed42", "rebal", "flat"),
                           ("100_seed42: Tree3 - RebalFlat", "100_seed42", "tree", "rebal"),
                           ("100_seed42: Tree3 - Flat", "100_seed42", "tree", "flat"),
                           ("100_seed42: Tree4 - Flat", "100_seed42", "tree4", "flat"),
                           ("100_seed42: Tree4 - Tree3", "100_seed42", "tree4", "tree"),
                           ("20_s0: Tree4 - Flat", "20_s0", "tree4", "flat"),
                           ("20_s0: Tree4 - Tree3", "20_s0", "tree4", "tree")):
        single[label] = cmp_block([u], a, b)
    gates = OrderedDict()
    for cname, c in cells.items():
        gates[cname] = legal_gate(*c["gate"])
        if "gate4" in c:
            gates[cname + "_tree4"] = legal_gate(*c["gate4"])

    # ---- numbers.json
    L = NUM["legal"] = OrderedDict()
    L["runs"] = OrderedDict((f"{c}/{a}", {"dir": r.dir, "file": r.name, "glob_tau": r.tau, "per_cls_thrs": r.per,
                                           "metrics": r.val, "counts": r.counts, "spec_curve": {str(k): v for k, v in r.curve.items()}})
                            for (c, a), r in runs.items())
    L["zeroshot"] = {"metrics": zs.val, "counts": zs.counts}
    L["cmp_20pct_5subsets"], L["cmp_20pct_s0_3seeds"], L["cmp_100pct_3seeds"] = cmp20, cmpsd, cmp100
    L["cmp_20pct_v4_s0s2"], L["cmp_single_run"], L["gates"] = cmp_v4, single, gates

    def v(u, a, m):
        return runs[(u, a)].val[m]

    def mean(us, a, m):
        return math.fsum(v(u, a, m) for u in us) / len(us)

    def sd_of(us, a, m):
        xs = [v(u, a, m) for u in us]
        mu = math.fsum(xs) / len(xs)
        return math.sqrt(math.fsum((x - mu) ** 2 for x in xs) / (len(xs) - 1))

    # ---------------------------------------------------------------- T: 20% primary
    rows = []
    for m in LEGAL_PRIMARY_20:
        rows.append(("__group__", LEGAL_NAMES[m] + " (%), pre-registered primary metric"))
        for a in ("flat", "rebal", "tree"):
            rows.append([ARMN[a]] + [P(v(u, a, m)) for u in U20] + [P(mean(U20, a, m))])
    rows.append(("__group__", "Matching target: Flat's clean specificity under Global Val-T (%)"))
    rows.append([ARMN["flat"]] + [P(v(u, "flat", "glob_clean_spec")) for u in U20] + [P(mean(U20, "flat", "glob_clean_spec"))])
    add_table("legal20_primary", "Legal UNFAIR-ToS 20% (Saul-7B): pre-registered primary metrics on 5 fixed subsets",
              ["Arm", "s0", "s1", "s2", "s3", "s4", "mean"], rows,
              ["Test n = 1,607 clauses (1,435 fair, 172 unfair); every arm: 72 + 76 = 148 optimizer steps, final checkpoint only.",
               "Subsets s0-s2 (Flat, Tree) were trained before the Round-2 protocol was stamped; RebalFlat on s0-s2 and all three arms on s3-s4 were trained after it. Training seeds: s0 42, s1 43, s2 44, s3 45, s4 46.",
               "UnfairRec at Flat's clean specificity: each arm's score 1 - p(Fair) is thresholded so that at least as many fair test clauses are cleared as the Flat arm of the same run clears under its Global Val-T threshold; recall is measured on the 172 unfair clauses."])

    # ---------------------------------------------------------------- T: 20% tests
    SHORT = {"mac_pr_auc": "Macro PR-AUC", "rec_at_flat_spec": "UnfairRec@FlatSpec"}

    def tests_rows(cmpd, units, metrics, labels):
        rows = []
        for key, lab in labels:
            rows.append(("__group__", lab + " (pp)"))
            for m in metrics:
                r = cmpd[key][m]
                rows.append([SHORT.get(m, LEGAL_NAMES[m].split(" (")[0])] + [D(x) for x in r["diffs"]] +
                            [D(r["mean"]), frac(r["wins"], r["n"]), TS(r["t"]), PV(r["p"]), CI(r["ci_lo"], r["ci_hi"]),
                             BC(r["boot"]),
                             PB(r["boot"])])
        return rows

    LAB = [("tree-flat", "Tree - Flat"), ("tree-rebal", "Tree - RebalFlat"), ("rebal-flat", "RebalFlat - Flat")]
    UNEW = ["20_s3", "20_s4", "20_s0_sd142", "20_s0_sd242"]      # every arm of these runs was trained after the protocol was stamped
    new_only = OrderedDict()
    for a, b in PAIRS:
        for m in LEGAL_PRIMARY_20:
            d = [v(u, a, m) - v(u, b, m) for u in UNEW]
            new_only[f"{a}-{b}/{m}"] = {"units": UNEW, "diffs": d, "wins": sum(1 for x in d if x > 0), "mean": math.fsum(d) / len(d)}
    L["new_runs_only_20pct"] = new_only
    no_tf, no_tr = new_only["tree-flat/mac_pr_auc"], new_only["tree-rebal/mac_pr_auc"]
    ns_tf, ns_tr = new_only["tree-flat/rec_at_flat_spec"], new_only["tree-rebal/rec_at_flat_spec"]
    add_table("legal20_tests", "Legal 20%: differences in percentage points on the two primary metrics (5 subsets)",
              ["Metric", "s0", "s1", "s2", "s3", "s4", "mean diff", "wins", "t(4)", "run-level p",
               "run-level 95% CI", "bootstrap 95% CI", "bootstrap p"],
              tests_rows(cmp20, U20, LEGAL_PRIMARY_20, LAB),
              ["UnfairRec@FlatSpec = unfair-clause recall at the Flat arm's clean specificity (defined under [[legal20_primary]]).",
               "Run-level: two-sided paired t-test over the 5 per-subset differences (the pre-registered inference).",
               f"Item bootstrap: {B:,} paired resamples of the 1,607 test clauses with the trained models held fixed; it quantifies test-set sampling error only.",
               "Six tests in this table: Bonferroni line 0.05 / 6 = 0.0083. The pre-registered verdict uses Tree - RebalFlat on the two primary metrics (2 tests, Bonferroni line 0.025).",
               "The five subsets overlap (see [[legal_stage1_mix]]) and each subset has its own training seed, so subset and seed effects are not separated here; see [[legal20_seeds]] for the seed-only block.",
               "Runs in which every arm was trained after the protocol was stamped (subsets s3, s4 and seeds 142, 242 on s0). Macro PR-AUC: Tree - Flat "
               + ", ".join(D(x) for x in no_tf["diffs"]) + f" pp ({no_tf['wins']}/4 positive); Tree - RebalFlat " + ", ".join(D(x) for x in no_tr["diffs"]) + f" pp ({no_tr['wins']}/4 positive). "
               "UnfairRec@FlatSpec: Tree - Flat " + ", ".join(D(x) for x in ns_tf["diffs"]) + f" pp ({ns_tf['wins']}/4 positive); Tree - RebalFlat "
               + ", ".join(D(x) for x in ns_tr["diffs"]) + f" pp ({ns_tr['wins']}/4 positive). Descriptive only."])

    HV4 = ["mac_pr_auc", "glob_unfair_rec", "glob_clean_spec", "rec_at_flat_spec", "rec_at_flat_spec_maxprob", "glob_mic8", "test_top1"]
    rows = []
    for m in HV4:
        r = cmp_v4["tree-flat"][m]
        rows.append([LEGAL_NAMES[m]] + [D(x) for x in r["diffs"]] + [D(r["mean"]), frac(r["wins"], r["n"]), TS(r["t"]), PV(r["p"]), BC(r["boot"]), PB(r["boot"])])
    add_table("legal20_v4_3subsets", "Legal 20%, the earlier three-subset analysis (v4 runs only, s0-s2): Tree - Flat in percentage points",
              ["Metric", "s0", "s1", "s2", "mean diff", "wins", "t(2)", "run-level p", "bootstrap 95% CI", "bootstrap p"], rows,
              ["These three pairs of runs are a subset of the five-subset analysis above and are shown only to connect with the numbers published before Round 2.",
               "With the three subsets as replicates no run-level p-value is below the Bonferroni line for 7 tests (0.0071); the very small item-bootstrap p-values reflect test-set sampling error for these particular runs only."])

    # ---------------------------------------------------------------- T: 20% secondary
    rows = []
    for m in LEGAL_METRICS:
        if m in LEGAL_PRIMARY_20:
            continue
        row = [LEGAL_NAMES[m]] + [P(mean(U20, a, m)) for a in ("flat", "rebal", "tree")]
        for key, _ in LAB:
            r = cmp20[key][m]
            row += [D(r["mean"]), frac(r["wins"], r["n"]), PV(r["p"]), PB(r["boot"])]
        rows.append(row)
    add_table("legal20_secondary", "Legal 20%: secondary metrics, 5-subset means (%) and mean differences (pp)",
              ["Metric", "Flat", "RebalFlat", "Tree", "Tree-Flat", "wins", "p (t)", "p (boot)",
               "Tree-Rebal", "wins", "p (t)", "p (boot)", "Rebal-Flat", "wins", "p (t)", "p (boot)"], rows,
              [f"{len(rows)} secondary metrics x 3 comparisons = {len(rows) * 3} run-level tests: Bonferroni line 0.05 / {len(rows) * 3} = {0.05 / (len(rows) * 3):.4f}. These are descriptive; none is a pre-registered primary test.",
               "Thresholds (Global Val-T, per-class Val-T) are tuned on the validation split only. Argmax uses no threshold."])

    # ---------------------------------------------------------------- T: 20% seeds on s0
    rows = []
    for m in LEGAL_PRIMARY_20 + ["glob_mic8", "glob_unfair_rec"]:
        rows.append(("__group__", LEGAL_NAMES[m] + " (%)"))
        for a in ("flat", "rebal", "tree"):
            rows.append([ARMN[a]] + [P(v(u, a, m)) for u in USD] + [P(mean(USD, a, m)), f"{sd_of(USD, a, m) * 100:.2f}", "", "", ""])
        for key, lab in LAB:
            r = cmpsd[key][m]
            rows.append([lab + " (pp)"] + [D(x) for x in r["diffs"]] + [D(r["mean"]), f"{r['sd'] * 100:.2f}", TS(r["t"]), PV(r["p"]),
                        PB(r["boot"])])
    add_table("legal20_seeds", "Legal 20%: seed-variance block on the fixed subset s0 (3 training seeds)",
              ["Arm / comparison", "seed 42", "seed 142", "seed 242", "mean", "SD", "t(2)", "run-level p", "bootstrap p"], rows,
              ["Same 1,108 training clauses in every column; only the training seed changes (Stage 1 seed s, Stage 2 seed s + 1000).",
               "Seed 42: Flat and Tree are the v4 runs, RebalFlat is a Round-2 run. Seeds 142 and 242 are Round-2 runs for all arms.",
               "With n = 3 a paired t-test has 2 degrees of freedom; p-values here are reported for completeness and were not part of a pre-registered verdict rule."])

    # ---------------------------------------------------------------- T: variance decomposition
    rows = []
    for m in ("mac_pr_auc", "rec_at_flat_spec", "glob_mic8"):
        for a in ("flat", "rebal", "tree"):
            rows.append([LEGAL_NAMES[m].split(" (")[0], ARMN[a], f"{sd_of(USD, a, m) * 100:.2f}", f"{sd_of(U20, a, m) * 100:.2f}"])
    add_table("legal20_variance", "Legal 20%: run-to-run standard deviation (pp) by source",
              ["Metric", "Arm", "SD over 3 seeds (subset s0 fixed)", "SD over 5 subsets (subset and seed both change)"], rows,
              ["Sample standard deviations (n - 1 in the denominator) of the per-run metric values."])

    # ---------------------------------------------------------------- T: McNemar
    rows = []
    mc = OrderedDict()
    for u in U20 + USD[1:]:
        for a, b in (("tree", "flat"), ("tree", "rebal"), ("rebal", "flat")):
            ra, rb = runs[(u, a)], runs[(u, b)]
            gu = ~ra.fair
            da, db = ra.S_glob.any(1), rb.S_glob.any(1)
            b1, c1 = int((gu & da & ~db).sum()), int((gu & db & ~da).sum())
            ma, mb = ra.det_matched, rb.det_matched
            b2, c2 = int((gu & ma & ~mb).sum()), int((gu & mb & ~ma).sum())
            fa_a, fa_b = int((~gu & da).sum()), int((~gu & db).sum())
            b3, c3 = int((~gu & da & ~db).sum()), int((~gu & db & ~da).sum())
            rec = {"own_det_a": int((gu & da).sum()), "own_det_b": int((gu & db).sum()), "own_b": b1, "own_c": c1,
                   "own_p": mcnemar_exact(b1, c1), "matched_det_a": int((gu & ma).sum()), "matched_det_b": int((gu & mb).sum()),
                   "matched_b": b2, "matched_c": c2, "matched_p": mcnemar_exact(b2, c2),
                   "false_alarms_a": fa_a, "false_alarms_b": fa_b, "fa_b": b3, "fa_c": c3, "fa_p": mcnemar_exact(b3, c3),
                   "n_unfair": int(gu.sum()), "n_fair": int((~gu).sum())}
            mc[f"{u}: {a}-{b}"] = rec
            rows.append([u.replace("20_", "").replace("_sd", " seed "), f"{ARMN[a].split('->')[0]} vs {ARMN[b].split('->')[0]}",
                         f"{rec['own_det_a']} / {rec['own_det_b']}", f"{b1}:{c1}", PV(rec["own_p"]),
                         f"{rec['matched_det_a']} / {rec['matched_det_b']}", f"{b2}:{c2}", PV(rec["matched_p"]),
                         f"{fa_a} / {fa_b}", f"{b3}:{c3}", PV(rec["fa_p"])])
        rows.append(("__sep__",))
    rows.pop()
    L["mcnemar_20pct"] = mc
    add_table("legal20_mcnemar", "Legal 20%: exact McNemar tests per run on unfair-clause detection (172 unfair, 1,435 fair test clauses)",
              ["Run", "A vs B", "detected A / B (own Val-T point)", "A-only : B-only", "exact p",
               "detected A / B (Flat's specificity)", "A-only : B-only", "exact p",
               "false alarms A / B (own point)", "A-only : B-only", "exact p"], rows,
              ["Own Val-T point: a clause is flagged when any unfair class reaches that arm's validation-tuned global threshold.",
               "Flat's specificity: both arms thresholded on 1 - p(Fair) at the clean specificity of that run's Flat arm (so the Flat arm is compared at its own specificity).",
               f"{len(mc)} runs x comparisons, 3 exact tests each: these per-run tests are descriptive and are not corrected for multiplicity; the run-level t-test in [[legal20_tests]] is the primary inference."])

    # ---------------------------------------------------------------- T: specificity curve
    rows = []
    for spec in (0.99, 0.98, 0.97, 0.96, 0.95):
        vals = {a: [runs[(u, a)].curve[spec] for u in U20] for a in ("flat", "rebal", "tree")}
        mu = {a: math.fsum(x) / 5 for a, x in vals.items()}
        d_tf = paired_t([x - y for x, y in zip(vals["tree"], vals["flat"])])
        d_tr = paired_t([x - y for x, y in zip(vals["tree"], vals["rebal"])])
        rows.append([f">= {spec * 100:.0f}%", P(mu["flat"]), P(mu["rebal"]), P(mu["tree"]),
                     D(d_tf["mean"]), frac(d_tf["wins"], 5), PV(d_tf["p"]), D(d_tr["mean"]), frac(d_tr["wins"], 5), PV(d_tr["p"])])
        L.setdefault("spec_curve_20pct", OrderedDict())[str(spec)] = {"mean": mu, "tree-flat": d_tf, "tree-rebal": d_tr}
    add_table("legal20_spec_curve", "Legal 20%: unfair-clause recall (%) at fixed clean specificity, 5-subset means",
              ["Clean specificity", "Flat", "RebalFlat", "Tree", "Tree-Flat (pp)", "wins", "p (t)", "Tree-Rebal (pp)", "wins", "p (t)"], rows,
              ["Score 1 - p(Fair); the threshold is the most permissive one that keeps the stated share of the 1,435 fair test clauses below it.",
               "The whole curve is reported so that no single operating point is selected after the fact; the pre-registered point is Flat's own specificity ([[legal20_primary]])."])

    # ---------------------------------------------------------------- T: 100%
    rows = []
    for m in LEGAL_PRIMARY_100:
        rows.append(("__group__", LEGAL_NAMES[m] + " (%), pre-registered primary metric"))
        for a, lab in (("flat", "Flat->Flat"), ("tree", "Tree3->Skip")):
            rows.append([lab] + [P(v(u, a, m)) for u in U100] + [P(mean(U100, a, m)), "", "", "", ""])
        r = cmp100["tree-flat"][m]
        rows.append(["Tree3 - Flat (pp)"] + [D(x) for x in r["diffs"]] + [D(r["mean"]), frac(r["wins"], 3), TS(r["t"]), PV(r["p"]),
                    BCI(r["boot"])])
    add_table("legal100_primary", "Legal UNFAIR-ToS 100% (5,532 training clauses): Flat vs Tree3 on 3 training seeds",
              ["Arm / comparison", "seed 42", "seed 43", "seed 44", "mean", "wins", "t(2)", "run-level p", "bootstrap 95% CI, p"], rows,
              ["Every arm: 280 + 370 = 650 optimizer steps, final checkpoint only. Seed 42 runs are v4; seeds 43 and 44 are Round-2 runs.",
               "Two primary tests: Bonferroni line 0.025. Pre-registered rule: Tree3 beats Flat only if 3/3 seeds are positive and run-level p < 0.05."])

    rows = []
    for m in LEGAL_METRICS:
        r = cmp100["tree-flat"][m]
        rows.append([LEGAL_NAMES[m], P(mean(U100, "flat", m)), P(mean(U100, "tree", m))] + [D(x) for x in r["diffs"]] +
                    [D(r["mean"]), PV(r["p"]), PB(r["boot"])])
    add_table("legal100_secondary", "Legal 100%: all metrics, 3-seed means (%) and Tree3 - Flat differences (pp)",
              ["Metric", "Flat mean", "Tree3 mean", "seed 42", "seed 43", "seed 44", "mean diff", "run-level p", "bootstrap p"], rows,
              [f"{len(rows)} tests: Bonferroni line 0.05 / {len(rows)} = {0.05 / len(rows):.4f}."])

    rows = []
    DM = ["mac_pr_auc", "glob_mic8", "glob_mac8", "pc_mic8", "pc_mac8", "lex9_mic", "lex9_mac", "arg_mic8", "arg_mac8",
          "glob_unfair_rec", "glob_clean_spec", "rec_at_flat_spec", "test_top1"]
    for m in DM:
        row = [LEGAL_NAMES[m].split(" (")[0]] + [P(v("100_seed42", a, m)) for a in ("flat", "rebal", "tree", "tree4")]
        for lab in ("100_seed42: RebalFlat - Flat", "100_seed42: Tree3 - RebalFlat", "100_seed42: Tree4 - Flat", "100_seed42: Tree4 - Tree3"):
            r = single[lab][m]
            row += [D(r["mean"]) + " (" + PB(r["boot"]) + ")"]
        rows.append(row)
    add_table("legal100_seed42_diag", "Legal 100%, seed 42 only: RebalFlat and Tree4 single-run diagnostics (%; differences in pp with item-bootstrap p)",
              ["Metric", "Flat", "RebalFlat", "Tree3", "Tree4", "Rebal-Flat (p)", "Tree3-Rebal (p)", "Tree4-Flat (p)", "Tree4-Tree3 (p)"], rows,
              ["Single training run per arm: there is no run-level replication, so the bootstrap p-values describe test-set sampling error for these particular models only.",
               f"{len(rows)} metrics x 4 comparisons = {len(rows) * 4} tests: Bonferroni line 0.05 / {len(rows) * 4} = {0.05 / (len(rows) * 4):.5f}.",
               "Tree4 (the K3 gate split into K3_liability and K4_bind) was run on one seed only and is a diagnostic observation, not a replicated result."])

    rows = []
    for m in DM:
        row = [LEGAL_NAMES[m].split(" (")[0]] + [P(v("20_s0", a, m)) for a in ("flat", "tree", "tree4")]
        for lab in ("20_s0: Tree4 - Flat", "20_s0: Tree4 - Tree3"):
            r = single[lab][m]
            row += [D(r["mean"]) + " (" + PB(r["boot"]) + ")"]
        rows.append(row)
    add_table("legal20_tree4_diag", "Legal 20%, subset s0 seed 42 only: Tree4 single-run diagnostic (%; differences in pp with item-bootstrap p)",
              ["Metric", "Flat", "Tree3", "Tree4", "Tree4-Flat (p)", "Tree4-Tree3 (p)"], rows,
              ["Single training run per arm; see the note under [[legal100_seed42_diag]]."])

    # ---------------------------------------------------------------- T: gates
    def gate_row(label, g):
        nodes = g["nodes"]
        cellsr = []
        fails, below = [], []
        for k in ("L1_K1_dispute", "L1_K2_unilateral", "L1_K3_liability_bind", "L1_K3_liability", "L1_K4_bind"):
            if k in nodes:
                n = nodes[k]
                short = k.replace("L1_", "").split("_")[0] + ("b" if k == "L1_K3_liability" else "")
                cellsr.append(f"{n['recall'] * 100:.1f} / {n['precision'] * 100:.1f} / {n['f1'] * 100:.1f}")
                if not n["passed"]:
                    fails.append(k.replace("L1_", ""))
                if n["acc"] < n["always_no_acc"]:
                    below.append(k.replace("L1_", ""))
            else:
                cellsr.append("")
        k3 = cellsr[2] or cellsr[3]
        l2 = [f"{nodes[k]['multi_label_acc'] * 100:.1f}" for k in sorted(nodes) if k.startswith("L2_")]
        return [label, cellsr[0], cellsr[1], k3, cellsr[4], " / ".join(l2), ", ".join(fails) if fails else "none",
                ", ".join(below) if below else "none", "PASSED" if g["passed"] else "FAILED"]

    rows = []
    glabels = OrderedDict([("20_s0", "20% s0 (seed 42)"), ("20_s1", "20% s1 (seed 43)"), ("20_s2", "20% s2 (seed 44)"),
                           ("20_s3", "20% s3 (seed 45)"), ("20_s4", "20% s4 (seed 46)"), ("20_s0_sd142", "20% s0 (seed 142)"),
                           ("20_s0_sd242", "20% s0 (seed 242)"), ("100_seed42", "100% (seed 42)"), ("100_seed43", "100% (seed 43)"),
                           ("100_seed44", "100% (seed 44)"), ("20_s0_tree4", "Tree4 20% s0 (seed 42)"), ("100_seed42_tree4", "Tree4 100% (seed 42)")])
    n_l1 = n_l1_fail = 0
    for k, lab in glabels.items():
        rows.append(gate_row(lab, gates[k]))
        for nk, nv in gates[k]["nodes"].items():
            if nk.startswith("L1_") and "tree4" not in k and k.startswith("20_"):
                n_l1 += 1
                n_l1_fail += 0 if nv["passed"] else 1
    L["gate_summary"] = {"l1_nodes_20pct_tree3_runs": n_l1, "l1_nodes_failed_20pct_tree3_runs": n_l1_fail,
                         "runs_passed": sum(1 for k in glabels if gates[k]["passed"]), "runs_total": len(glabels)}
    add_table("legal_gates", "Legal: Stage-1 validation gate of every Tree run (L1 binary gates: Recall / Precision / F1 in %; L2 nodes: multi-label accuracy in %)",
              ["Tree run", "K1 dispute", "K2 unilateral", "K3 (liability+bind, or liability)", "K4 bind", "L2 acc (K1 / K2 / K3)",
               "L1 nodes failing", "L1 nodes below always-no accuracy", "gate"], rows,
              ["Criterion written in the run script before training: every L1 node needs validation Recall >= 80% and F1 >= 70%. The check is reported and training continues either way (use --strict_abort to stop).",
               f"Across the seven Tree3 20% runs, {n_l1_fail} of {n_l1} L1 nodes fail the criterion and 0 of 7 runs pass; no legal Tree run of any size passes.",
               "Tree4 has four L1 gates (K3 is liability only, K4 is bind) and two L2 nodes."])

    # ---------------------------------------------------------------- T: stage-1 mix
    man = load_json(f"{ART}/rework_r2/legal/data/r2_data_manifest.json")
    man_v4 = load_json(f"{ART}/legal_rework/data/data_manifest.json")
    man_t4 = load_json(f"{ART}/legal_rework/data/tree4_manifest.json")
    sha_r2 = {f["path"]: f["sha256"] for f in man["files"]}
    sha_v4 = {f["path"]: f["sha256"] for f in man_v4["files"]}
    common = sorted(set(sha_r2) & set(sha_v4))
    same = [k for k in common if sha_r2[k] == sha_v4[k]]
    L["data_identity_v4_vs_r2"] = {"common_files": len(common), "identical_sha256": len(same), "tree4_files": len(man_t4["files"])}
    rows = []
    for key, lab in (("20pct_s0", "20% s0"), ("20pct_s1", "20% s1"), ("20pct_s2", "20% s2"), ("20pct_s3", "20% s3"),
                     ("20pct_s4", "20% s4"), ("100pct", "100%")):
        sh = man["unfair_row_shares"][key]
        if key == "100pct":
            fr = [f for f in man["files"] if f["path"] in ("flat100-train.jsonl", "tree100-train.jsonl", "rebalflat100-train.jsonl")]
            nrows = {f["path"].split("100")[0]: f["rows"] for f in fr}
            tot, fair, unfair = 5532, "", ""
        else:
            s = man["subsets"][key.split("_")[1]]
            nrows = {"flat": s["flat_rows"], "tree": s["tree_rows"], "rebalflat": s["rebalflat_rows"]}
            tot, fair, unfair = s["total"], s["fair"], s["unfair"]
        rows.append([lab, tot, fair, unfair, nrows["flat"], f"{sh['flat'] * 100:.1f}", nrows["tree"], f"{sh['tree'] * 100:.1f}",
                     nrows["rebalflat"], f"{sh['rebalflat'] * 100:.1f}"])
    L["stage1_mix"] = man["unfair_row_shares"]
    subs = OrderedDict()
    for s, f in (("s0", "unfair_tos_20pct_s0_orig1108"), ("s1", "unfair_tos_20pct_s1_seed101"), ("s2", "unfair_tos_20pct_s2_seed202"),
                 ("s3", "unfair_tos_20pct_s3_seed303"), ("s4", "unfair_tos_20pct_s4_seed404")):
        subs[s] = set(load_json(f"subsets/{f}.json"))
    ov = OrderedDict()
    keys = list(subs)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            ov[f"{a}&{b}"] = len(subs[a] & subs[b])
    L["subset_overlap_clauses"] = ov
    L["subset_sizes"] = {k: len(x) for k, x in subs.items()}
    add_table("legal_stage1_mix", "Legal: Stage-1 training rows and share of rows built from unfair clauses (%)",
              ["Setting", "clauses", "fair", "unfair", "Flat rows", "Flat unfair share", "Tree rows", "Tree unfair share",
               "RebalFlat rows", "RebalFlat unfair share"], rows,
              ["Row counts and shares are read from artifacts/rework_r2/legal/data/r2_data_manifest.json, written by the dataset builder.",
               "RebalFlat Stage 1 re-expresses every Tree Stage-1 row as a flat 9-way row for the same clause, so clause multiplicity and unfair share are identical to Tree by construction. Stage 2 is the same flat file for all three arms.",
               "Pairwise overlap of the five 20% subsets, in clauses: " + ", ".join(f"{k} {n}" for k, n in ov.items()) + ".",
               f"The Round-2 dataset build reproduced the v4 data files: {len(same)} of the {len(common)} files listed in both data manifests have identical SHA-256."])

    # ---------------------------------------------------------------- T: full per-run table
    FULL = ["mac_pr_auc", "rec_at_flat_spec", "glob_unfair_rec", "glob_clean_spec", "glob_mic8", "glob_mac8", "pc_mic8",
            "pc_mac8", "lex9_mic", "lex9_mac", "arg_mic8", "arg_mac8", "val_top1", "test_top1"]
    HDR = ["Run", "steps", "Mac PR-AUC", "Rec@FlatSpec", "UnfairRec", "CleanSpec", "GlobT Mic8", "GlobT Mac8", "PerCls Mic8",
           "PerCls Mac8", "Lex9 Mic", "Lex9 Mac", "Argmax Mic8", "Argmax Mac8", "Val T1", "Test T1", "tau"]
    rows = [["Zero-shot Saul-7B", 0] + [P(zs.val[m]) for m in FULL] + [f"{zs.tau:.2f}"], ("__sep__",)]
    for a in ("flat", "rebal", "tree"):
        for u in U20:
            rows.append([f"{ARMN[a]} 20% {u[3:]}", 148] + [P(v(u, a, m)) for m in FULL] + [f"{runs[(u, a)].tau:.2f}"])
        rows.append([f"{ARMN[a]} 20% mean s0-s4", 148] + [P(mean(U20, a, m)) for m in FULL] + [""])
        if a != "rebal":
            rows.append([f"{ARMN[a]} 20% mean s0-s2 (v4 runs)", 148] + [P(mean(U20[:3], a, m)) for m in FULL] + [""])
        rows.append(("__sep__",))
    for a in ("flat", "rebal", "tree"):
        for u in USD[1:]:
            rows.append([f"{ARMN[a]} 20% s0 seed {u.split('sd')[1]}", 148] + [P(v(u, a, m)) for m in FULL] + [f"{runs[(u, a)].tau:.2f}"])
    rows.append([f"{ARMN['tree4']} 20% s0 (single run)", 148] + [P(v("20_s0", "tree4", m)) for m in FULL] + [f"{runs[('20_s0', 'tree4')].tau:.2f}"])
    rows.append(("__sep__",))
    for a, lab in (("flat", "Flat->Flat"), ("tree", "Tree3->Skip")):
        for u in U100:
            rows.append([f"{lab} 100% {u[4:]}", 650] + [P(v(u, a, m)) for m in FULL] + [f"{runs[(u, a)].tau:.2f}"])
        rows.append([f"{lab} 100% mean", 650] + [P(mean(U100, a, m)) for m in FULL] + [""])
    rows.append(["RebalFlat->Flat 100% seed42 (single run)", 650] + [P(v("100_seed42", "rebal", m)) for m in FULL] + [f"{runs[('100_seed42', 'rebal')].tau:.2f}"])
    rows.append(["Tree4->Skip 100% seed42 (single run)", 650] + [P(v("100_seed42", "tree4", m)) for m in FULL] + [f"{runs[('100_seed42', 'tree4')].tau:.2f}"])
    add_table("legal_runs_full", "Legal UNFAIR-ToS: every run, every metric (%)", HDR, rows,
              ["tau is the validation-tuned global threshold. UnfairRec and CleanSpec are measured at that threshold.",
               "Lex9 = official LexGLUE 9-class F1 (8 unfair classes plus an implicit Fair class) with per-class validation thresholds."])
    return runs, cmp20, cmpsd, cmp100, gates


# =============================================================================
# 2. CLINC150 (Qwen3.5-4B)
# =============================================================================
CLINC_KEYS = ["all_acc", "oos_f1", "in_acc", "in_mac_f1", "oos_rec", "oos_prec", "xdom"]
CLINC_NAMES = OrderedDict([("all_acc", "All accuracy (n=5,500)"), ("oos_f1", "OOS F1"), ("in_acc", "In-scope accuracy (n=4,500)"),
                           ("in_mac_f1", "In-scope Macro-F1 (150 intents)"), ("oos_rec", "OOS recall (n=1,000)"),
                           ("oos_prec", "OOS precision"), ("xdom", "Cross-domain error rate")])


class ClincRun:
    def __init__(self, relpath, i2d, it2i, result_json=None):
        rows = load_jsonl(relpath)
        self.n = len(rows)
        self.ids = [r["id"] for r in rows]
        self.answers = [r["answer"] for r in rows]
        self.raw_pred = [r["pred"] for r in rows]
        self.gold = np.array([it2i.get(r["answer"], -1) for r in rows])
        self.pred = np.array([it2i[r["pred"]] if r["pred"] in it2i else (-1 if r["pred"] == "oos" else -2) for r in rows])
        self.ok = np.array([r["pred"] == r["answer"] for r in rows])
        self.is_in = self.gold >= 0
        gd = np.array([r["domain"] for r in rows])
        pdm = np.array([i2d.get(r["pred"], "?") for r in rows])
        self.xd = self.is_in & ~self.ok & (self.pred >= 0) & (pdm != gd)
        self.same = self.is_in & ~self.ok & (self.pred >= 0) & (pdm == gd)
        self.pred_oos = self.pred == -1
        self.invalid = self.pred == -2
        assert all(bool(r.get("correct")) == (r["pred"] == r["answer"]) for r in rows), relpath
        g, p = self.gold, self.pred
        f1 = []
        for c in range(150):
            tp = int(((g == c) & (p == c)).sum())
            fn = int(((g == c) & (p != c)).sum())
            fp = int(((p == c) & (g != c)).sum())
            f1.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
        tp = int((~self.is_in & self.pred_oos).sum())
        fp = int((self.is_in & self.pred_oos).sum())
        fn = int((~self.is_in & ~self.pred_oos).sum())
        rec = tp / (tp + fn) if tp + fn else 0.0
        prec = tp / (tp + fp) if tp + fp else 0.0
        n_in = int(self.is_in.sum())
        self.val = {"all_acc": int(self.ok.sum()) / self.n, "in_acc": int(self.ok[self.is_in].sum()) / n_in,
                    "in_mac_f1": sum(f1) / 150, "oos_rec": rec, "oos_prec": prec,
                    "oos_f1": (2 * prec * rec / (prec + rec) if prec + rec else 0.0), "xdom": int(self.xd.sum()) / n_in}
        self.cnt = {"n": self.n, "correct": int(self.ok.sum()), "xdom_err": int(self.xd.sum()), "same_dom_err": int(self.same.sum()),
                    "false_oos": fp, "invalid": int(self.invalid.sum()), "invalid_on_in_scope": int((self.is_in & self.invalid).sum()),
                    "invalid_on_oos": int((~self.is_in & self.invalid).sum()), "oos_to_in_scope_intent": int((~self.is_in & (self.pred >= 0)).sum()),
                    "oos_correct": tp}
        # counterfactual reading: any out-of-vocabulary string is treated as an "oos" prediction
        ok2 = self.ok | (self.invalid & ~self.is_in)
        tp2 = int((~self.is_in & (self.pred_oos | self.invalid)).sum())
        self.proj = {"all_acc": int(ok2.sum()) / self.n, "oos_rec": tp2 / int((~self.is_in).sum())}
        if result_json and exists(result_json):
            XCHECK["files"] += 1
            mine = {"n": self.n, "all_acc": self.val["all_acc"], "in_acc": self.val["in_acc"], "in_mac_f1": self.val["in_mac_f1"],
                    "oos_rec": rec, "oos_prec": prec, "oos_f1": self.val["oos_f1"], "xdom_rate_all_in": self.val["xdom"],
                    "xdom_err_cnt": self.cnt["xdom_err"], "same_dom_err_cnt": self.cnt["same_dom_err"],
                    "false_oos_cnt": fp, "invalid_cnt": self.cnt["invalid"]}
            xcheck(result_json, mine, load_json(result_json))
        self.rep = {}

    def boot_prepare(self):
        self._ok = self.ok.astype(np.float64)
        self._in = self.is_in.astype(np.float64)
        self._okin = (self.ok & self.is_in).astype(np.float64)
        self._xd = self.xd.astype(np.float64)
        self._otp = (~self.is_in & self.pred_oos).astype(np.float64)
        self._ofp = (self.is_in & self.pred_oos).astype(np.float64)
        hit = (self.gold >= 0) & (self.pred == self.gold)
        miss = (self.gold >= 0) & ~hit
        fpm = (self.pred >= 0) & ~hit
        self._grp = []
        for mask, cls in ((hit, self.gold), (miss, self.gold), (fpm, self.pred)):
            idx = np.nonzero(mask)[0]
            o = np.argsort(cls[idx], kind="stable")
            idx = idx[o]
            bounds = np.searchsorted(cls[idx], np.arange(151))
            self._grp.append((idx, bounds))
        self._acc = defaultdict(list)

    def boot_chunk(self, W):
        n = W.shape[1]
        n_in = W @ self._in
        n_oos = n - n_in
        A = self._acc
        A["all_acc"].append((W @ self._ok) / n)
        A["in_acc"].append(sdiv(W @ self._okin, n_in))
        A["xdom"].append(sdiv(W @ self._xd, n_in))
        tp, fp = W @ self._otp, W @ self._ofp
        fn = n_oos - tp
        A["oos_rec"].append(sdiv(tp, n_oos))
        A["oos_prec"].append(sdiv(tp, tp + fp))
        A["oos_f1"].append(sdiv(2 * tp, 2 * tp + fp + fn))
        cnts = []
        for idx, bounds in self._grp:
            cs = np.concatenate([np.zeros((W.shape[0], 1)), np.cumsum(W[:, idx], axis=1)], axis=1)
            cnts.append(cs[:, bounds[1:]] - cs[:, bounds[:-1]])
        TP, FN, FP = cnts
        A["in_mac_f1"].append(seqsum(sdiv(2 * TP, 2 * TP + FP + FN)) / 150.0)

    def boot_finish(self):
        self.rep = {k: np.concatenate(v) for k, v in self._acc.items()}
        del self._acc, self._grp


def clinc_gate(relpath, result_json):
    rows = load_jsonl(relpath)
    l1 = [r for r in rows if r["task"] == "L1_domain"]
    l2 = [r for r in rows if r["task"].startswith("L2_")]
    l1_acc = sum(1 for r in l1 if r["pred"] == r["answer"]) / len(l1)
    l2_acc = sum(1 for r in l2 if r["pred"] == r["answer"]) / len(l2)
    tp = sum(1 for r in l1 if r["answer"] == "K" and r["pred"] == "K")
    fp = sum(1 for r in l1 if r["answer"] != "K" and r["pred"] == "K")
    fn = sum(1 for r in l1 if r["answer"] == "K" and r["pred"] != "K")
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    rep = {"l1_acc": l1_acc, "l1_oos_rec": rec, "l1_oos_prec": prec, "l1_oos_f1": f1, "l2_acc": l2_acc,
           "passed": (l1_acc >= 0.85 and l2_acc >= 0.85)}
    XCHECK["files"] += 1
    xcheck(result_json, rep, load_json(result_json))
    rep["n_l1"], rep["n_l2"], rep["n_l1_oos"] = len(l1), len(l2), tp + fn
    return rep


def build_clinc(B, seed):
    dom = load_json("recipes/clinc150_qwen4b/domains.json")
    i2d = {it: d for d, its in dom.items() for it in its}
    intents = sorted(i2d)
    assert len(intents) == 150
    it2i = {k: i for i, k in enumerate(intents)}
    S = ["s0", "s1", "s2"]
    OPEN, CV4, CR2 = "clinc_rework", "clinc_closed", "rework_r2/clinc"
    runs = OrderedDict()
    for s in S:
        runs[("open", s, "flat")] = ClincRun(f"{ART}/{OPEN}/preds/flat5_{s}-test.jsonl", i2d, it2i, f"{ART}/{OPEN}/results/flat5_{s}.json")
        runs[("open", s, "tree")] = ClincRun(f"{ART}/{OPEN}/preds/skip5_{s}-test.jsonl", i2d, it2i, f"{ART}/{OPEN}/results/skip5_{s}.json")
        runs[("cv4", s, "flat")] = ClincRun(f"{ART}/{CV4}/preds/flat5_{s}-test.jsonl", i2d, it2i, f"{ART}/{CV4}/results/flat5_{s}.json")
        runs[("cv4", s, "tree")] = ClincRun(f"{ART}/{CV4}/preds/skip5_{s}-test.jsonl", i2d, it2i, f"{ART}/{CV4}/results/skip5_{s}.json")
        runs[("cr2", s, "flat")] = ClincRun(f"{ART}/{CR2}/preds/flat5_{s}-test.jsonl", i2d, it2i, f"{ART}/{CR2}/results/flat5_{s}.json")
        runs[("cr2", s, "tree")] = ClincRun(f"{ART}/{CR2}/preds/skip5_{s}-test.jsonl", i2d, it2i, f"{ART}/{CR2}/results/skip5_{s}.json")
        runs[("cr2", s, "tree625")] = ClincRun(f"{ART}/{CR2}/preds/skip5_oos625_{s}-test.jsonl", i2d, it2i, f"{ART}/{CR2}/results/skip5_oos625_{s}.json")
    zs = ClincRun(f"{ART}/{OPEN}/preds/zeroshot-test.jsonl", i2d, it2i, f"{ART}/{OPEN}/results/zeroshot.json")
    ref = runs[("open", "s0", "flat")]
    for k, r in runs.items():
        assert r.ids == ref.ids and r.answers == ref.answers, k
    vals = OrderedDict()   # final Stage-2 models on the validation split
    for s in S:
        vals[("open", s, "flat")] = ClincRun(f"{ART}/{OPEN}/preds/flat5_{s}-val.jsonl", i2d, it2i)
        vals[("open", s, "tree")] = ClincRun(f"{ART}/{OPEN}/preds/skip5_{s}-val.jsonl", i2d, it2i)
        vals[("cr2", s, "flat")] = ClincRun(f"{ART}/{CR2}/preds/flat5_{s}-val.jsonl", i2d, it2i)
        vals[("cr2", s, "tree")] = ClincRun(f"{ART}/{CR2}/preds/skip5_{s}-val.jsonl", i2d, it2i)
        vals[("cr2", s, "tree625")] = ClincRun(f"{ART}/{CR2}/preds/skip5_oos625_{s}-val.jsonl", i2d, it2i)
    gates = OrderedDict()
    for s in S:
        gates[("open", s, "tree")] = clinc_gate(f"{ART}/{OPEN}/preds/tree5_{s}-val.jsonl", f"{ART}/{OPEN}/results/gate_{s}.json")
        gates[("cr2", s, "tree")] = clinc_gate(f"{ART}/{CR2}/preds/skip5_{s}_tree-val.jsonl", f"{ART}/{CR2}/results/gate_skip5_{s}.json")
        gates[("cr2", s, "tree625")] = clinc_gate(f"{ART}/{CR2}/preds/skip5_oos625_{s}_tree-val.jsonl", f"{ART}/{CR2}/results/gate_skip5_oos625_{s}.json")
    sub = {s: set(load_json(f"subsets/clinc150_5shot_{s}.json")) for s in S}
    ov = OrderedDict((f"{a}&{b}", len(sub[a] & sub[b])) for a, b in (("s0", "s1"), ("s0", "s2"), ("s1", "s2")))
    ov["s0&s1&s2"] = len(sub["s0"] & sub["s1"] & sub["s2"])
    sub_info = {"sizes": {s: len(x) for s, x in sub.items()}, "shared_rows": ov}
    sha4 = {f["path"]: f["sha256"] for f in load_json(f"{ART}/{CV4}/data/data_manifest.json")["files"]}
    sha2 = {f["path"]: f["sha256"] for f in load_json(f"{ART}/{CR2}/data/data_manifest.json")["files"]}
    shao = {f["path"]: f["sha256"] for f in load_json(f"{ART}/{OPEN}/data/data_manifest.json")["files"]}
    common = sorted(set(sha4) & set(sha2))
    same = [k for k in common if sha4[k] == sha2[k]]
    ident = {"common_files": len(common), "identical_sha256": len(same), "r2_only_files": sorted(set(sha2) - set(sha4)),
             "open_vs_closed_identical": sorted(k for k in set(shao) & set(sha2) if shao[k] == sha2[k])}
    if B:
        for r in runs.values():
            r.boot_prepare()
        for W in weight_chunks(ref.n, B, seed + 1):
            for r in runs.values():
                r.boot_chunk(W)
        for r in runs.values():
            r.boot_finish()

    def cmp_block(setting, a, b):
        def gp(u, m):
            return runs[(setting, u, a)].val[m], runs[(setting, u, b)].val[m]

        def gr(u, m):
            return runs[(setting, u, a)].rep[m], runs[(setting, u, b)].rep[m]
        return compare(S, gp, gr, CLINC_KEYS, B)

    cmp = OrderedDict()
    cmp["closed_r2: tree-flat"] = cmp_block("cr2", "tree", "flat")
    cmp["closed_r2: tree625-flat"] = cmp_block("cr2", "tree625", "flat")
    cmp["closed_r2: tree625-tree"] = cmp_block("cr2", "tree625", "tree")
    cmp["closed_v4: tree-flat"] = cmp_block("cv4", "tree", "flat")
    cmp["open_v4: tree-flat"] = cmp_block("open", "tree", "flat")

    C = NUM["clinc"] = OrderedDict()
    C["runs"] = OrderedDict((f"{k[0]}/{k[1]}/{k[2]}", {"metrics": r.val, "counts": r.cnt, "invalid_as_oos_projection": r.proj}) for k, r in runs.items())
    C["zeroshot_open"] = {"metrics": zs.val, "counts": zs.cnt}
    C["val_final_models"] = OrderedDict((f"{k[0]}/{k[1]}/{k[2]}", {"metrics": r.val, "counts": r.cnt}) for k, r in vals.items())
    C["gates"] = OrderedDict((f"{k[0]}/{k[1]}/{k[2]}", g) for k, g in gates.items())
    C["cmp"] = cmp
    C["closed_data_identity_v4_vs_r2"] = ident
    C["subsets_5shot"] = sub_info
    ARMN = {"flat": "Flat->Flat", "tree": "Tree->Skip (3.23% OOS in Stage 1)", "tree625": "TreeOOS625->Skip (6.25% OOS in Stage 1)"}

    def mean(setting, a, m):
        return math.fsum(runs[(setting, s, a)].val[m] for s in S) / 3

    def runs_table(name, title, setting, arms, notes, armn):
        rows = []
        for a in arms:
            for s in S:
                r = runs[(setting, s, a)]
                rows.append([armn[a], s] + [P(r.val[m]) for m in CLINC_KEYS] + [r.cnt["invalid"]])
            rows.append([armn[a], "mean"] + [P(mean(setting, a, m)) for m in CLINC_KEYS] +
                        [f"{sum(runs[(setting, s, a)].cnt['invalid'] for s in S) / 3:.1f}"])
            rows.append(("__sep__",))
        rows.pop()
        add_table(name, title, ["Arm", "Subset", "All acc", "OOS F1", "In-scope acc", "In-scope Macro-F1", "OOS recall",
                                "OOS precision", "Cross-domain err", "Invalid outputs"], rows, notes)

    runs_table("clinc_closed_runs", "CLINC150 5-shot, closed-set prompt (Round-2 runs with the published run_closed.sh): every run (%)",
               "cr2", ["flat", "tree", "tree625"],
               ["Test n = 5,500 (4,500 in-scope + 1,000 out-of-scope). Every arm: 120 + 120 = 240 optimizer steps, final checkpoint only. Seeds: s0 42, s1 43, s2 44.",
                "Pre-registered primary metrics: All accuracy and OOS F1.",
                "The three 5-shot subsets (800 training rows each) share no in-scope training utterance, but their 50 OOS training rows are drawn independently from the same 100-row pool: "
                + ", ".join(f"{k} share {n} rows" for k, n in ov.items()) + ".",
                "Invalid outputs = generated strings that are not one of the 151 labels (count over all 5,500 test rows)."], ARMN)

    def tests_table(name, title, keys_labels, metrics, notes):
        rows = []
        for key, lab in keys_labels:
            rows.append(("__group__", lab + " (pp)"))
            for m in metrics:
                r = cmp[key][m]
                rows.append([CLINC_NAMES[m].split(" (")[0]] + [D(x) for x in r["diffs"]] +
                            [D(r["mean"]), frac(r["wins"], r["n"]), TS(r["t"]), PV(r["p"]), CI(r["ci_lo"], r["ci_hi"]),
                             BC(r["boot"]), PB(r["boot"])])
        add_table(name, title, ["Metric", "s0", "s1", "s2", "mean diff", "wins", "t(2)", "run-level p",
                                "run-level 95% CI", "bootstrap 95% CI", "bootstrap p"], rows, notes)

    tests_table("clinc_closed_tests", "CLINC150 closed-set (Round 2): differences in percentage points",
                [("closed_r2: tree-flat", "Tree - Flat"), ("closed_r2: tree625-flat", "TreeOOS625 - Flat"), ("closed_r2: tree625-tree", "TreeOOS625 - Tree")],
                ["all_acc", "oos_f1", "in_acc", "oos_rec", "xdom"],
                ["Run-level: paired t-test over 3 subsets (2 degrees of freedom); with n = 3, p < 0.05 requires |t| > 4.30.",
                 f"Item bootstrap: {B:,} paired resamples of the 5,500 test utterances, trained models held fixed.",
                 "Pre-registered primary tests: 2 metrics (All accuracy, OOS F1) x 2 comparisons against Flat = 4 tests, Bonferroni line 0.0125. The table shows 15 tests in total (Bonferroni line 0.0033)."])

    # per-run McNemar + boundary counts
    rows = []
    mc = OrderedDict()
    for setting, lab_set in (("cr2", "closed R2"), ("cv4", "closed v4 (archived)"), ("open", "open v4")):
        arms = [("tree", "flat")] + ([("tree625", "flat")] if setting == "cr2" else [])
        for a, b in arms:
            for s in S:
                ra, rb = runs[(setting, s, a)], runs[(setting, s, b)]
                x, y = int((ra.ok & ~rb.ok).sum()), int((rb.ok & ~ra.ok).sum())
                xi, yi = int((ra.ok & ~rb.ok & ra.is_in).sum()), int((rb.ok & ~ra.ok & ra.is_in).sum())
                xo, yo = int((ra.ok & ~rb.ok & ~ra.is_in).sum()), int((rb.ok & ~ra.ok & ~ra.is_in).sum())
                rec = {"all": [x, y, mcnemar_exact(x, y)], "in_scope": [xi, yi, mcnemar_exact(xi, yi)], "oos": [xo, yo, mcnemar_exact(xo, yo)],
                       "false_oos_a": ra.cnt["false_oos"], "false_oos_b": rb.cnt["false_oos"],
                       "oos_to_in_a": ra.cnt["oos_to_in_scope_intent"], "oos_to_in_b": rb.cnt["oos_to_in_scope_intent"]}
                mc[f"{setting}/{s}: {a}-{b}"] = rec
                rows.append([lab_set, ("TreeOOS625" if a == "tree625" else "Tree") + " vs Flat", s, f"{x}:{y}", PV(rec["all"][2]),
                             f"{xi}:{yi}", PV(rec["in_scope"][2]), f"{xo}:{yo}", PV(rec["oos"][2]),
                             f"{rec['false_oos_a']} / {rec['false_oos_b']}", f"{rec['oos_to_in_a']} / {rec['oos_to_in_b']}"])
            rows.append(("__sep__",))
    rows.pop()
    C["mcnemar"] = mc
    add_table("clinc_mcnemar", "CLINC150: exact McNemar tests per run (correct-only counts A-only : B-only) and decision-boundary counts",
              ["Setting", "A vs B", "Subset", "all rows", "exact p", "in-scope rows", "exact p", "OOS rows", "exact p",
               "in-scope sent to OOS, A / B", "OOS sent to an intent, A / B"], rows,
              ["A-only : B-only = test utterances that only arm A / only arm B classifies correctly.",
               "The last two columns show where the in-scope/OOS decision boundary sits: a boundary shift moves the two counts in opposite directions.",
               "Per-run tests are descriptive and uncorrected."])

    # rerun table: closed v4 (archived) vs closed R2, same data, seeds and hyperparameters
    rows = []
    rr = OrderedDict()
    for a, lab in (("flat", "Flat->Flat"), ("tree", "Tree->Skip")):
        for m in ("all_acc", "in_acc", "oos_rec", "oos_f1"):
            v4 = [runs[("cv4", s, a)].val[m] for s in S]
            r2 = [runs[("cr2", s, a)].val[m] for s in S]
            rr[f"{a}/{m}"] = {"v4": v4, "r2": r2, "diff": [y - x for x, y in zip(v4, r2)]}
            rows.append([lab, CLINC_NAMES[m].split(" (")[0]] + [f"{P(x)} -> {P(y)} ({D(y - x)})" for x, y in zip(v4, r2)] +
                        [f"{P(math.fsum(v4) / 3)} -> {P(math.fsum(r2) / 3)} ({D(math.fsum(r2) / 3 - math.fsum(v4) / 3)})"])
        inv4 = [runs[("cv4", s, a)].cnt["invalid"] for s in S]
        inv2 = [runs[("cr2", s, a)].cnt["invalid"] for s in S]
        rr[f"{a}/invalid_outputs"] = {"v4": inv4, "r2": inv2}
        rows.append([lab, "invalid outputs (count of 5,500)"] + [f"{x} -> {y}" for x, y in zip(inv4, inv2)] + [f"{sum(inv4) / 3:.1f} -> {sum(inv2) / 3:.1f}"])
        dis = [int(sum(1 for p, q in zip(runs[("cv4", s, a)].raw_pred, runs[("cr2", s, a)].raw_pred) if p != q)) for s in S]
        rr[f"{a}/items_with_different_prediction"] = dis
        rows.append([lab, "test items predicted differently by the two runs"] + [str(x) for x in dis] + [f"{sum(dis) / 3:.1f}"])
        rows.append(("__sep__",))
    for m in ("all_acc", "in_acc", "oos_rec", "oos_f1"):
        d4 = cmp["closed_v4: tree-flat"][m]
        d2 = cmp["closed_r2: tree-flat"][m]
        rows.append(["Tree - Flat (pp)", CLINC_NAMES[m].split(" (")[0]] + [f"{D(x)} -> {D(y)}" for x, y in zip(d4["diffs"], d2["diffs"])] +
                    [f"{D(d4['mean'])} -> {D(d2['mean'])}"])
    C["closed_rerun_v4_vs_r2"] = rr
    pooled = OrderedDict()
    for m in CLINC_KEYS:
        d = [0.5 * (x + y) for x, y in zip(cmp["closed_v4: tree-flat"][m]["diffs"], cmp["closed_r2: tree-flat"][m]["diffs"])]
        pooled[m] = paired_t(d)
    C["closed_pooled_v4_r2_tree-flat"] = pooled
    add_table("clinc_closed_rerun", "CLINC150 closed-set: the archived v4 runs and the Round-2 reruns of the same configuration (v4 -> R2, %)",
              ["Arm", "Metric", "s0", "s1", "s2", "mean"], rows,
              [f"Both rounds use byte-identical Flat and Tree training files and validation/test files ({ident['identical_sha256']} of the {ident['common_files']} files listed in both data manifests have identical SHA-256) and the same seeds. "
               "The Round-2 logs print MICRO=4, ACCUM=8, MAX_LEN=768; the v4 logs do not print these three settings. They were reconstructed for Round 2; the mean token counts and Stage-1 times of the two rounds agree ([[timing]]). "
               "The differences in the upper rows are therefore rerun-to-rerun variation of what is, as far as the logs can show, one configuration.",
               "Round 2 supersedes v4 for the closed-set comparison by the pre-registered reproduction rule (see [[prereg_verdicts]]); v4 is kept here for disclosure.",
               "Exploratory, not pre-registered: averaging the Tree - Flat difference of the two rounds within each subset gives All accuracy "
               + D(pooled["all_acc"]["mean"]) + " pp (per subset " + ", ".join(D(x) for x in pooled["all_acc"]["diffs"]) + "; t(2) = " + TS(pooled["all_acc"]["t"]) + ", p = " + PV(pooled["all_acc"]["p"]) + ")."])

    runs_table("clinc_open_runs", "CLINC150 5-shot, open-set prompt (labels not listed in the prompt; v4 runs): every run (%)",
               "open", ["flat", "tree"],
               ["Zero-shot Qwen3.5-4B with the same open prompt: All accuracy " + P(zs.val["all_acc"]) + ", in-scope accuracy " + P(zs.val["in_acc"]) +
                ", OOS recall " + P(zs.val["oos_rec"]) + ", OOS precision " + P(zs.val["oos_prec"]) + ", OOS F1 " + P(zs.val["oos_f1"]) + ".",
                "Invalid outputs on the 1,000 OOS rows only: Flat " + " / ".join(str(runs[("open", s, "flat")].cnt["invalid_on_oos"]) for s in S) +
                ", Tree " + " / ".join(str(runs[("open", s, "tree")].cnt["invalid_on_oos"]) for s in S) + " (s0 / s1 / s2).",
                "Reading every invalid string as an OOS prediction (same model outputs, different scoring): All accuracy Flat " +
                P(math.fsum(runs[("open", s, "flat")].proj["all_acc"] for s in S) / 3) + " vs Tree " + P(math.fsum(runs[("open", s, "tree")].proj["all_acc"] for s in S) / 3) +
                "; OOS recall Flat " + P(math.fsum(runs[("open", s, "flat")].proj["oos_rec"] for s in S) / 3) + " vs Tree " +
                P(math.fsum(runs[("open", s, "tree")].proj["oos_rec"] for s in S) / 3) + " (3-subset means)."],
               {"flat": "Flat->Flat", "tree": "Tree->Skip"})
    C["open_projection_means"] = {a: {k: math.fsum(runs[("open", s, a)].proj[k] for s in S) / 3 for k in ("all_acc", "oos_rec")} for a in ("flat", "tree")}
    tests_table("clinc_open_tests", "CLINC150 open-set (v4): Tree - Flat differences in percentage points",
                [("open_v4: tree-flat", "Tree - Flat")], ["all_acc", "oos_f1", "in_acc", "in_mac_f1", "oos_rec", "xdom"],
                ["Six tests: Bonferroni line 0.0083. These runs predate the Round-2 protocol."])
    tests_table("clinc_closed_v4_tests", "CLINC150 closed-set, archived v4 runs (superseded by Round 2): Tree - Flat differences in percentage points",
                [("closed_v4: tree-flat", "Tree - Flat")], ["all_acc", "oos_f1", "in_acc", "in_mac_f1", "oos_rec", "xdom"],
                ["Kept for disclosure only. The closed-set setting was added after the open-set result was known (see [[timeline]])."])

    rows = []
    for setting, a, lab in (("open", "tree", "open v4, Tree"), ("cr2", "tree", "closed R2, Tree (3.23% OOS)"), ("cr2", "tree625", "closed R2, TreeOOS625 (6.25% OOS)")):
        for s in S:
            g = gates[(setting, s, a)]
            fv = vals[(setting, s, "flat")].val
            rows.append([lab, s, P(g["l1_acc"]), P(g["l1_oos_rec"]), P(g["l1_oos_prec"]), P(g["l1_oos_f1"]), P(g["l2_acc"]),
                         "PASSED" if g["passed"] else "FAILED", P(fv["oos_f1"]), P(vals[(setting, s, a)].val["oos_f1"])])
        rows.append(("__sep__",))
    rows.pop()
    add_table("clinc_gates", "CLINC150: Stage-1 validation gate of every Tree run (%), with the validation OOS F1 of the final Stage-2 models for a like-for-like comparison",
              ["Tree run", "Subset", "L1 11-way acc", "L1 OOS recall", "L1 OOS precision", "L1 OOS F1", "L2 15-way acc", "gate (>= 85% both)",
               "final Flat model: val OOS F1", "final Tree model: val OOS F1"], rows,
              ["Gate rows are measured on the tree validation file (3,100 L1 rows incl. 100 OOS; 3,000 L2 rows given the gold domain).",
               "The two right-hand columns are the Stage-2 final models on the flat validation file (3,000 in-scope + 100 OOS): this, not a test-set number, is the fair comparison for the L1 OOS F1 of the Stage-1 tree.",
               "The archived v4 closed-set runs did not run a gate check; the Round-2 reruns do."])
    return runs, cmp, gates, zs


# =============================================================================
# 3. DebugBench (Qwen2.5-Coder-7B Static-12 / Clean-16 probe; Qwen3.5-4B 19-class)
# =============================================================================
class DebugRun:
    def __init__(self, relpath, k, cat, result_json=None, keymap=None):
        rows = load_jsonl(relpath)
        self.rows = rows
        self.k, self.cat = k, np.array(cat)
        self.ids = [r["id"] for r in rows]
        self.slugs = [r["slug"] for r in rows]
        g = self.g = np.array([ord(r["answer"]) - 65 for r in rows])
        p = self.p = np.array([ord(r["pred"]) - 65 for r in rows])
        self.Pm = np.array([r["probs"] for r in rows], dtype=np.float64)
        n = len(rows)
        cg, cp = self.cat[g], self.cat[p]
        X = {"one": np.ones(n), "ok": g == p, "cat": cg == cp, "bug": g >= 1, "det": (g >= 1) & (p >= 1), "cln": g == 0,
             "clnok": (g == 0) & (p == 0), "xc": (g >= 1) & (p >= 1) & (cg != cp)}
        for c in range(k):
            X[f"tp{c}"] = (g == c) & (p == c)
            X[f"fp{c}"] = (g != c) & (p == c)
            X[f"fn{c}"] = (g == c) & (p != c)
        self.X = {kk: v.astype(np.float64) for kk, v in X.items()}
        self.ok = (g == p)
        # scalar metrics with the same arithmetic as the recipe scorers
        f1s = []
        tpb = fpb = fnb = 0
        for c in range(k):
            tp, fp, fn = int(X[f"tp{c}"].sum()), int(X[f"fp{c}"].sum()), int(X[f"fn{c}"].sum())
            f1s.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
            if c >= 1:
                tpb += tp; fpb += fp; fnb += fn
        bug_tot, cln_tot = int(X["bug"].sum()), int(X["cln"].sum())
        aps = [ap_tiesafe(g == c, self.Pm[:, c]) for c in range(k)]
        self.val = {"top1": int(X["ok"].sum()) / n, "cat_acc": int(X["cat"].sum()) / n, "mac_all": sum(f1s) / float(k),
                    "mic_bug": 2 * tpb / (2 * tpb + fpb + fnb) if (2 * tpb + fpb + fnb) else 0.0,
                    "mac_bug": sum(f1s[1:]) / float(k - 1), "mac_pr_auc": sum(aps) / float(k),
                    "bug_rec": int(X["det"].sum()) / max(1, bug_tot), "clean_spec": int(X["clnok"].sum()) / max(1, cln_tot),
                    "xcat": int(X["xc"].sum()) / max(1, bug_tot)}
        self.n = n
        self.score = 1.0 - self.Pm[:, 0]
        self.clean = g == 0
        self.tn = int(X["clnok"].sum())
        if result_json and exists(result_json):
            XCHECK["files"] += 1
            mine = {keymap.get(kk, kk): vv for kk, vv in self.val.items()}
            mine["n"] = n
            xcheck(result_json, mine, load_json(result_json))
        self.rep = {}

    def set_partner(self, flat):
        self.flat = flat
        self.val["bug_rec_at_flat_spec"] = rec_at_tn(self.score, self.clean, flat.tn)[0]

    def boot_metrics(self, W):
        S = {kk: W @ v for kk, v in self.X.items()}
        k = self.k
        f1 = [sdiv(2 * S[f"tp{c}"], 2 * S[f"tp{c}"] + S[f"fp{c}"] + S[f"fn{c}"]) for c in range(k)]
        tpb = sum(S[f"tp{c}"] for c in range(1, k))
        fpb = sum(S[f"fp{c}"] for c in range(1, k))
        fnb = sum(S[f"fn{c}"] for c in range(1, k))
        out = {"top1": S["ok"] / S["one"], "cat_acc": S["cat"] / S["one"], "mac_all": sum(f1) / float(k),
               "mic_bug": sdiv(2 * tpb, 2 * tpb + fpb + fnb), "mac_bug": sum(f1[1:]) / float(k - 1),
               "bug_rec": sdiv(S["det"], S["bug"]), "clean_spec": sdiv(S["clnok"], S["cln"]), "xcat": sdiv(S["xc"], S["bug"])}
        ap_sum = np.zeros(W.shape[0])
        for c in range(k):
            s = self.Pm[:, c]
            order = np.argsort(-s, kind="stable")
            ss = s[order]
            ends = np.r_[np.nonzero(np.diff(ss) != 0)[0], len(ss) - 1]
            ys = (self.g[order] == c).astype(np.float64)
            w = W[:, order]
            cw = np.cumsum(w, axis=1)[:, ends]
            cwp = np.cumsum(w * ys[None, :], axis=1)[:, ends]
            posb = np.diff(np.concatenate([np.zeros((w.shape[0], 1)), cwp], axis=1), axis=1)
            tot = cwp[:, -1:]
            with np.errstate(divide="ignore", invalid="ignore"):
                term = np.where((posb > 0) & (cw > 0), posb / tot * cwp / cw, 0.0)
            ap = seqsum(term)
            ap[tot[:, 0] == 0] = 0.0
            ap_sum += ap
        out["mac_pr_auc"] = ap_sum / float(k)
        return out


def debug_gate(relpath, result_json, with_pass):
    rows = load_jsonl(relpath)
    by = defaultdict(list)
    for r in rows:
        by[r["task"]].append(r)
    rep = {"tasks": OrderedDict()}
    if with_pass:
        rep["passed"] = True
    for t in sorted(by):
        rs = by[t]
        ok = sum(1 for r in rs if r["pred"] == r["answer"])
        acc = ok / len(rs)
        rep["tasks"][t] = {"correct": ok, "total": len(rs), "acc": acc}
        if with_pass:
            rep["tasks"][t]["passed"] = acc >= 0.85
            if acc < 0.85:
                rep["passed"] = False
    XCHECK["files"] += 1
    xcheck(result_json, rep, load_json(result_json))
    return rep, by


def build_debug(B, seed):
    D12, D16, D19 = "debug_static12", "debug_clean16", "debug_rework_v1"
    CAT12 = [0] + [1] * 7 + [2] * 4
    CAT19 = [0] + [1] * 7 + [2] * 4 + [3] * 4 + [4] * 3
    KM12 = {"cat_acc": "cat3_acc", "mac_all": "mac12", "mic_bug": "mic11", "mac_bug": "mac11", "xcat": "xcat_bug_rate"}
    KM19 = {"mac_all": "mac19", "mic_bug": "mic18", "mac_bug": "mac18", "xcat": "xcat_bug_rate"}
    SD = ["42", "43", "44"]
    runs = OrderedDict()
    for sd in SD:
        runs[(sd, "flat")] = DebugRun(f"{ART}/{D12}/preds/flat12_seed{sd}-test.jsonl", 12, CAT12, f"{ART}/{D12}/results/flat12_seed{sd}.json", KM12)
        runs[(sd, "tree")] = DebugRun(f"{ART}/{D12}/preds/skip12_seed{sd}-test.jsonl", 12, CAT12, f"{ART}/{D12}/results/skip12_seed{sd}.json", KM12)
    zs12 = DebugRun(f"{ART}/{D12}/preds/zeroshot-test.jsonl", 12, CAT12, f"{ART}/{D12}/results/zeroshot.json", KM12)
    ref = runs[("42", "flat")]
    for k, r in runs.items():
        assert r.ids == ref.ids and (r.g == ref.g).all(), k
        r.set_partner(runs[(k[0], "flat")])
    KEYS = ["top1", "cat_acc", "mac_all", "mic_bug", "mac_bug", "mac_pr_auc", "bug_rec", "clean_spec", "xcat"]
    NAMES = OrderedDict([("top1", "Top-1 (12 classes)"), ("cat_acc", "3-category accuracy"), ("mac_all", "Macro-F1 (12 classes)"),
                         ("mic_bug", "Bug-only Micro-F1 (11)"), ("mac_bug", "Bug-only Macro-F1 (11)"), ("mac_pr_auc", "Macro PR-AUC (12, tie-safe)"),
                         ("bug_rec", "Bug recall"), ("clean_spec", "Clean specificity"), ("xcat", "Cross-category bug error rate"),
                         ("bug_rec_at_flat_spec", "Bug recall at Flat's clean specificity")])
    # item-level and slug-clustered bootstraps
    slug_ids = {s: i for i, s in enumerate(sorted(set(ref.slugs)))}
    gidx = np.array([slug_ids[s] for s in ref.slugs])
    rep_item = {k: defaultdict(list) for k in runs}
    rep_slug = {k: defaultdict(list) for k in runs}
    if B:
        for W in weight_chunks(ref.n, B, seed + 2):
            for k, r in runs.items():
                for m, vv in r.boot_metrics(W).items():
                    rep_item[k][m].append(vv)
        for Wg in weight_chunks(len(slug_ids), B, seed + 3):
            W = Wg[:, gidx]
            for k, r in runs.items():
                for m, vv in r.boot_metrics(W).items():
                    rep_slug[k][m].append(vv)
        for k in runs:
            rep_item[k] = {m: np.concatenate(v) for m, v in rep_item[k].items()}
            rep_slug[k] = {m: np.concatenate(v) for m, v in rep_slug[k].items()}

    def gp(u, m):
        return runs[(u, "tree")].val[m], runs[(u, "flat")].val[m]

    cmp_item = compare(SD, gp, lambda u, m: (rep_item[(u, "tree")][m], rep_item[(u, "flat")][m]) if m in rep_item[(u, "tree")] else None,
                       KEYS + ["bug_rec_at_flat_spec"], B)
    cmp_slug = compare(SD, gp, lambda u, m: (rep_slug[(u, "tree")][m], rep_slug[(u, "flat")][m]) if m in rep_slug[(u, "tree")] else None, KEYS, B)
    gates12 = OrderedDict((sd, debug_gate(f"{ART}/{D12}/preds/tree12_seed{sd}-val.jsonl", f"{ART}/{D12}/results/gate_seed{sd}.json", True)[0]) for sd in SD)

    DB = NUM["debugbench"] = OrderedDict()
    DB["static12_runs"] = OrderedDict((f"seed{k[0]}/{k[1]}", r.val) for k, r in runs.items())
    DB["static12_zeroshot"] = zs12.val
    DB["static12_cmp_item_bootstrap"], DB["static12_cmp_slug_bootstrap"], DB["static12_gates"] = cmp_item, cmp_slug, gates12
    DB["static12_n_test"], DB["static12_n_slugs"] = ref.n, len(slug_ids)

    rows, rows_boot = [], []
    for m in KEYS + ["bug_rec_at_flat_spec"]:
        r = cmp_item[m]
        rs = cmp_slug.get(m)
        rows.append([NAMES[m], P(zs12.val.get(m)) if m in zs12.val else "n/a", P(r["b_mean"]), P(r["a_mean"])] + [D(x) for x in r["diffs"]] +
                    [D(r["mean"]), f"{r['losses']}/3", TS(r["t"]), PV(r["p"])])
        if r["boot"] or (rs and rs["boot"]):
            rows_boot.append([NAMES[m], D(r["mean"]), BC(r["boot"]), PB(r["boot"]), BC(rs["boot"] if rs else None), PB(rs["boot"] if rs else None)])
    add_table("static12", "DebugBench Static-12 (Qwen2.5-Coder-7B, 3 training seeds): 3-seed means (%) and Tree - Flat differences (pp)",
              ["Metric", "zero-shot", "Flat mean", "Tree mean", "seed 42", "seed 43", "seed 44", "mean diff", "negative seeds", "t(2)", "run-level p"], rows,
              [f"Test n = {ref.n} programs from {len(slug_ids)} held-out problems; every arm: 120 + 120 = 240 optimizer steps, final checkpoint only; same training data for all three seeds.",
               "Run-level: two-sided paired t-test over the 3 per-seed differences (2 degrees of freedom); with n = 3, p < 0.05 requires |t| > 4.30.",
               f"{len(rows)} metrics: Bonferroni line 0.05 / {len(rows)} = {0.05 / len(rows):.4f}. These runs predate the Round-2 protocol; nothing here was pre-registered.",
               "Bootstrap intervals for the same differences are in [[static12_boot]]."])
    add_table("static12_boot", "DebugBench Static-12: bootstrap of the 3-seed mean Tree - Flat difference (pp)",
              ["Metric", "mean diff", "item bootstrap 95% CI", "item bootstrap p", "problem-clustered bootstrap 95% CI", "problem-clustered bootstrap p"], rows_boot,
              [f"Item bootstrap: {B:,} paired resamples of the {ref.n} test programs. Problem-clustered bootstrap: {B:,} paired resamples of the {len(slug_ids)} problems (several buggy variants of one problem are not independent).",
               "Both hold the three pairs of trained models fixed, so they describe test-set sampling error for these runs and not run-to-run training variance; the run-level test in [[static12]] is the primary inference.",
               f"{len(rows) - len(rows_boot)} of the {len(rows)} metrics of [[static12]] has no bootstrap here (the matched-specificity bug recall)."])
    assert len(rows) - len(rows_boot) == 1, (len(rows), len(rows_boot))

    man12 = load_json(f"{ART}/{D12}/data/data_manifest.json")
    val12 = OrderedDict()
    for sd in SD:
        for a, nm in (("flat", "flat12"), ("tree", "skip12")):
            vr = load_jsonl(f"{ART}/{D12}/preds/{nm}_seed{sd}-val.jsonl")
            val12[(sd, a)] = sum(1 for r in vr if r["pred"] == r["answer"]) / len(vr)
    DB["static12_val_top1"] = OrderedDict((f"seed{k[0]}/{k[1]}", x) for k, x in val12.items())
    DB["static12_data_counts"] = man12["counts"]
    rows = []
    for sd in SD:
        for a, lab in (("flat", "Flat->Flat"), ("tree", "Tree->Skip")):
            rows.append([lab, "seed " + sd, P(val12[(sd, a)])] + [P(runs[(sd, a)].val[m]) for m in KEYS])
    add_table("static12_runs", "DebugBench Static-12: every run (%)",
              ["Arm", "Seed", "Val Top-1", "Top-1", "3-cat acc", "Macro-F1 (12)", "Bug Micro-F1", "Bug Macro-F1", "Macro PR-AUC", "Bug recall", "Clean spec", "Cross-cat err"], rows,
              [f"Programs: {man12['counts']['train']:,} train, {man12['counts']['val']} validation, {man12['counts']['test']} test (clean + 7 syntax + 4 reference classes)."])

    # ---- 19-class, single subset s0 (Qwen3.5-4B)
    f19 = DebugRun(f"{ART}/{D19}/preds/flat25_s0-test.jsonl", 19, CAT19, f"{ART}/{D19}/results/flat25_s0.json", KM19)
    t19 = DebugRun(f"{ART}/{D19}/preds/skip25_s0-test.jsonl", 19, CAT19, f"{ART}/{D19}/results/skip25_s0.json", KM19)
    z19 = DebugRun(f"{ART}/{D19}/preds/zeroshot-test.jsonl", 19, CAT19, f"{ART}/{D19}/results/zeroshot.json", KM19)
    assert f19.ids == t19.ids == z19.ids
    rf, rt = defaultdict(list), defaultdict(list)
    if B:
        for W in weight_chunks(f19.n, B, seed + 4):
            for m, vv in f19.boot_metrics(W).items():
                rf[m].append(vv)
            for m, vv in t19.boot_metrics(W).items():
                rt[m].append(vv)
        rf = {m: np.concatenate(v) for m, v in rf.items()}
        rt = {m: np.concatenate(v) for m, v in rt.items()}
    cmp19 = compare(["s0"], lambda u, m: (t19.val[m], f19.val[m]), lambda u, m: (rt[m], rf[m]), KEYS, B)
    v19 = {}
    for a, nm in (("flat", "flat25_s0"), ("tree", "skip25_s0")):
        vr = load_jsonl(f"{ART}/{D19}/preds/{nm}-val.jsonl")
        v19[a] = sum(1 for r in vr if r["pred"] == r["answer"]) / len(vr)
    b19, c19 = int((t19.ok & ~f19.ok).sum()), int((f19.ok & ~t19.ok).sum())
    gate19, _ = debug_gate(f"{ART}/{D19}/preds/tree25_s0-val.jsonl", f"{ART}/{D19}/results/gate_25_s0.json", False)
    gate16, by16 = debug_gate(f"{ART}/{D16}/preds/tree16_100_seed42-val.jsonl", f"{ART}/{D16}/results/gate_tree16_100_seed42.json", False)
    DB["cls19_s0"] = {"flat": f19.val, "tree": t19.val, "zeroshot": z19.val, "cmp": cmp19, "n_test": f19.n, "val_top1": v19,
                      "mcnemar_top1": [b19, c19, mcnemar_exact(b19, c19)], "gate": gate19}
    N19 = dict(NAMES)
    N19.update({"top1": "Top-1 (19 classes)", "cat_acc": "5-category accuracy", "mac_all": "Macro-F1 (19 classes)",
                "mic_bug": "Bug-only Micro-F1 (18)", "mac_bug": "Bug-only Macro-F1 (18)", "mac_pr_auc": "Macro PR-AUC (19, tie-safe)"})
    rows = []
    for m in KEYS:
        r = cmp19[m]
        rows.append([N19[m], P(z19.val[m]), P(f19.val[m]), P(t19.val[m]), D(r["mean"]),
                     BCI(r["boot"])])
    add_table("debug19", "DebugBench 19-class with bug counting (Qwen3.5-4B, 25% subset s0, one training run per arm; %)",
              ["Metric", "zero-shot", "Flat", "Tree", "Tree - Flat (pp)", "item bootstrap 95% CI, p"], rows,
              [f"Test n = {f19.n}; every arm: 60 + 60 = 120 optimizer steps. One run per arm: no run-level replication. Validation Top-1: Flat {P(v19['flat'])}, Tree {P(v19['tree'])}.",
               f"Top-1 exact McNemar: Tree-only correct {b19}, Flat-only correct {c19}, p = {PV(mcnemar_exact(b19, c19))}.",
               "Subsets s1 and s2 were planned; s1 was stopped during the Flat arm's Stage 2 and s2 was never started (see [[runs_incomplete]])."])

    # ---- gates of all three DebugBench settings + Clean-16 detail
    l1 = by16["L1_category"]
    let2cat = {r["answer"]: r["category"] for r in l1}
    conf = Counter((r["category"], let2cat.get(r["pred"], "?")) for r in l1)
    errs = sum(n for (a, b), n in conf.items() if a != b)
    lc = conf[("logic error", "clean")] + conf[("clean", "logic error")]
    nl = [r for r in l1 if r["category"] != "logic error"]
    nl_ok = sum(1 for r in nl if r["pred"] == r["answer"])
    nl2 = [r for r in nl if let2cat.get(r["pred"]) != "logic error"]
    nl2_ok = sum(1 for r in nl2 if r["pred"] == r["answer"])
    z16 = DebugRun(f"{ART}/{D16}/preds/zeroshot-test.jsonl", 16, [0] + [1] * 7 + [2] * 4 + [3] * 4)
    XCHECK["files"] += 1
    xcheck(f"{D16}/zeroshot", {"n": z16.n, "top1": z16.val["top1"], "cat4_acc": z16.val["cat_acc"], "mac16": z16.val["mac_all"],
                               "mic15": z16.val["mic_bug"], "mac15": z16.val["mac_bug"], "mac_pr_auc": z16.val["mac_pr_auc"],
                               "bug_rec": z16.val["bug_rec"], "clean_spec": z16.val["clean_spec"]}, load_json(f"{ART}/{D16}/results/zeroshot.json"))
    man16 = load_json(f"{ART}/{D16}/data/data_manifest.json")
    DB["clean16"] = {"data_counts": man16["counts"], "gate": gate16, "l1_errors": errs, "l1_logic_clean_confusions": lc, "l1_rows": len(l1),
                     "static_gold_rows": len(nl), "static_gold_correct": nl_ok, "static_gold_and_pred_rows": len(nl2),
                     "static_gold_and_pred_correct": nl2_ok, "zeroshot_test_top1": z16.val["top1"], "zeroshot_n": z16.n}
    rows = []

    def grow(label, g, order):
        return [label] + [(f"{g['tasks'][t]['correct']}/{g['tasks'][t]['total']} = {g['tasks'][t]['acc'] * 100:.1f}" if t in g["tasks"] else "") for t in order]

    order = ["L1_category", "L2_syntax_error", "L2_reference_error", "L2_logic_error", "L2_multiple_error"]
    rows.append(grow("19-class, 25% s0 (Qwen3.5-4B, 5-way L1)", gate19, order))
    rows.append(grow("Clean-16 probe, Stage 1 only (Coder-7B, 4-way L1)", gate16, order))
    for sd in SD:
        rows.append(grow(f"Static-12 seed {sd} (Coder-7B, 3-way L1)", gates12[sd], order))
    add_table("debug_gates", "DebugBench: Stage-1 validation accuracy of every tree node (correct/total = %)",
              ["Tree run", "L1 category", "L2 syntax", "L2 reference", "L2 logic", "L2 multiple"], rows,
              ["The DebugBench recipes check accuracy >= 85% per node; by that rule every DebugBench tree run has at least one failing node (Static-12: L2 syntax in all three seeds).",
               f"Clean-16 L1: {errs} errors on {len(l1)} validation rows, of which {lc} are logic/clean confusions.",
               f"Clean-16 L1 restricted to rows whose gold category is clean, syntax or reference: {nl_ok}/{len(nl)} = {nl_ok / len(nl) * 100:.1f}% correct. "
               f"(Dropping the rows that were mispredicted as logic gives {nl2_ok}/{len(nl2)} = {nl2_ok / len(nl2) * 100:.1f}%; that denominator removes errors and is not an accuracy.)",
               "Clean-16 is a Stage-1 gate probe only: no Stage 2 and no Flat arm were trained for it."])
    return cmp_item, cmp_slug, gates12


# =============================================================================
# 4. training logs: wall-clock time, run ledger, timeline
# =============================================================================
RE_TRAIN = re.compile(r"^\[train\] (\S+) \| n=(\d+)(?: trunc(?:ated)?=(\d+))? mean_len=([\d.]+) \| MAX_STEPS=(\d+) (?:MICRO=(\d+) ACCUM=(\d+) MAX_LEN=(\d+) )?LR=(\S+) SEED=(\d+)")
RE_INIT = re.compile(r"^\[train\] Continuing from INIT(?: adapter)?: (\S+)")
RE_STEP = re.compile(r"^step\s+(\d+)/(\d+) \|")
RE_SAVED = re.compile(r"^Saved (\S+) in ([\d.]+)s")
RE_EVAL = re.compile(r"^\[eval\] (\d+) rows in ([\d.]+)s \|.*-> (\S+)")
RE_MARK = re.compile(r"^(START_\w+|END_\w+): (.+ UTC \d{4})$")
RE_AUTO = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d UTC)\] (.+)$")

LOG_FILES = [
    ("legal_rework/logs/modA.log", "v4"), ("legal_rework/logs/modB.log", "v4"), ("legal_rework/logs/ablations_tree4_only.log", "v4"),
    ("clinc_rework/logs/clinc.log", "v4"), ("debug_rework_v1/logs/debug25.log", "v4"), ("debug_clean16/logs/probes.log", "v4"),
    ("clinc_closed/logs/closed_s1s2.log", "v4"), ("debug_static12/logs/static12.log", "v4"),
    ("rework_r2/clinc/logs/r2_clinc.log", "R2"), ("rework_r2/legal/logs/r2_legal.log", "R2"),
]


def parse_log(relpath):
    stages, evals, marks = [], [], []
    cur = None
    header = ""
    for line in load_lines(f"{ART}/{relpath}"):
        if line.startswith("==="):
            header = line.strip("= ").strip()
        m = RE_MARK.match(line)
        if m:
            marks.append((m.group(1), m.group(2)))
        m = RE_TRAIN.match(line)
        if m:
            cur = {"log": relpath, "header": header, "data": m.group(1).split("/")[-1], "n": int(m.group(2)),
                   "truncated": None if m.group(3) is None else int(m.group(3)), "mean_len": float(m.group(4)),
                   "max_steps": int(m.group(5)), "micro": m.group(6), "accum": m.group(7), "max_len": m.group(8),
                   "lr": m.group(9), "seed": int(m.group(10)), "init": None, "run_dir": None, "seconds": None, "last_step": 0}
            stages.append(cur)
            continue
        m = RE_INIT.match(line)
        if m and cur is not None:
            cur["init"] = m.group(1).rstrip("/").split("/")[-2]
            continue
        m = RE_STEP.match(line)
        if m and cur is not None and cur["seconds"] is None:
            cur["last_step"] = int(m.group(1))
            continue
        m = RE_SAVED.match(line)
        if m and cur is not None:
            cur["run_dir"] = m.group(1).rstrip("/").split("/")[-2]
            cur["seconds"] = float(m.group(2))
            continue
        m = RE_EVAL.match(line)
        if m:
            evals.append({"log": relpath, "rows": int(m.group(1)), "seconds": float(m.group(2)), "out": m.group(3).split("/")[-1]})
    return stages, evals, marks


def arm_of(name):
    """arm from a Stage-1 data file name or from the Stage-1 run directory used as INIT."""
    n = name
    if "oos625" in n:
        return "TreeOOS625"
    if n.startswith("tree4") or n.startswith("skip4"):
        return "Tree4"
    if n.startswith("rebal"):
        return "RebalFlat"
    if n.startswith("tree") or n.startswith("skip"):
        return "Tree"
    if n.startswith("flat"):
        return "Flat"
    raise ValueError(name)


def build_logs():
    all_stages, all_evals, all_marks = [], [], []
    for rel, rnd in LOG_FILES:
        st, ev, mk = parse_log(rel)
        for s in st:
            s["round"] = rnd
        all_stages += st
        all_evals += [dict(e, round=rnd) for e in ev]
        all_marks += [(rel, a, b) for a, b in mk]
    auto = []
    for line in load_lines(f"{ART}/rework_r2/autochain.log"):
        m = RE_AUTO.match(line)
        if m:
            auto.append((m.group(1), m.group(2)))
    prov = load_json(f"{ART}/LOGS_PROVENANCE.json")

    def bench_of(s):
        log, d = s["log"], s["data"]
        if log.startswith("legal_rework") or log.startswith("rework_r2/legal"):
            if "tree4" in d or (s["init"] and "tree4" in s["init"]):
                return "Legal Tree4 20% s0 (Saul-7B)" if ("20" in d.split("-")[0] and "100" not in d) else "Legal Tree4 100% (Saul-7B)"
            return "Legal 100% (Saul-7B)" if "100" in d.split("-")[0] else "Legal 20% (Saul-7B)"
        if log.startswith("clinc_rework"):
            return "CLINC150 open-set, v4 (Qwen3.5-4B)"
        if log.startswith("clinc_closed"):
            return "CLINC150 closed-set, v4 archived (Qwen3.5-4B)"
        if log.startswith("rework_r2/clinc"):
            return "CLINC150 closed-set, R2 (Qwen3.5-4B)"
        if log.startswith("debug_rework_v1"):
            return "DebugBench 19-class 25% (Qwen3.5-4B)"
        if log.startswith("debug_static12"):
            return "DebugBench Static-12 (Coder-7B)"
        if log.startswith("debug_clean16"):
            if d.startswith("flat5") or d.startswith("tree5"):
                return "CLINC150 closed-set, v4 archived (Qwen3.5-4B)"
            return "DebugBench Clean-16 probe (Coder-7B)"
        raise ValueError(log)

    for s in all_stages:
        s["bench"] = bench_of(s)
        s["stage"] = 2 if s["init"] else 1
        s["arm"] = arm_of(s["init"] if s["init"] else s["data"])
        s["completed"] = s["seconds"] is not None
    # Tree4 Stage 2 of the 20% s0 run trains on flat20_s0: fix its bench label via INIT
    for s in all_stages:
        if s["arm"] == "Tree4":
            s["bench"] = "Legal Tree4 100% (Saul-7B)" if "100" in (s["init"] or s["data"]) else "Legal Tree4 20% s0 (Saul-7B)"
    T = NUM["logs"] = OrderedDict()
    T["stages"] = all_stages
    T["evals"] = all_evals
    T["markers"] = all_marks
    T["autochain"] = auto

    # ---- when was the first Round-2 process launched? Its launch time was not logged; bound it from the log.
    first = list(load_lines(f"{ART}/rework_r2/clinc/logs/r2_clinc.log"))
    stop = next(i for i, l in enumerate(first) if "CLINC_CLOSED_RUN_DONE (RUN_MODE=r2_repro_oos)" in l)
    segs = []                                   # (kind, seconds) of every logged training stage and evaluation pass, in log order
    for l in first[:stop]:
        m = re.match(r"^Saved .* in ([0-9.]+)s", l)
        if m:
            segs.append(("train", float(m.group(1))))
        m = re.match(r"^\[eval\] \d+ rows in ([0-9.]+)s", l)
        if m:
            segs.append(("eval", float(m.group(1))))
    logged = math.fsum(x for _, x in segs)
    until_first_eval = math.fsum(x for _, x in segs[:[k for k, _ in segs].index("eval") + 1])
    end = datetime.datetime.strptime(next(a for a, b in auto if b.startswith("PID 46061 finished")), "%Y-%m-%d %H:%M:%S UTC")
    stamp = datetime.datetime.strptime(PROTOCOL_STAMP_UTC, "%Y-%m-%d %H:%M:%S")
    latest = end - datetime.timedelta(seconds=round(logged))
    FR = T["first_r2_process"] = OrderedDict([
        ("protocol_timestamp_utc", PROTOCOL_STAMP_UTC), ("process_end_utc", end.strftime("%Y-%m-%d %H:%M:%S")),
        ("training_stages", sum(1 for k, _ in segs if k == "train")), ("evaluation_passes", sum(1 for k, _ in segs if k == "eval")),
        ("logged_seconds", logged), ("latest_possible_launch_utc", latest.strftime("%Y-%m-%d %H:%M:%S")),
        ("seconds_from_timestamp_to_latest_possible_launch", (latest - stamp).total_seconds()),
        ("logged_seconds_until_first_evaluation", until_first_eval),
        ("unlogged_minutes_needed_for_a_result_before_the_timestamp", ((end - stamp).total_seconds() + until_first_eval - logged) / 60.0)])
    assert FR["training_stages"] == 10 and FR["evaluation_passes"] == 14, FR
    T["provenance"] = prov

    # ---- timing table
    agg = OrderedDict()
    tok1 = {}                   # (benchmark, arm) -> mean prompt+target tokens per Stage-1 training row, one value per run
    finished_s2_inits = {(s["log"], s["init"]) for s in all_stages if s["stage"] == 2 and s["completed"]}
    for s in all_stages:
        if not s["completed"]:
            continue
        if s["stage"] == 1 and "Clean-16" not in s["bench"] and (s["log"], s["run_dir"]) not in finished_s2_inits:
            continue            # Stage 1 of a run whose Stage 2 never finished: not a complete run
        agg.setdefault(s["bench"], OrderedDict()).setdefault(s["arm"], {1: [], 2: []})[s["stage"]].append(s["seconds"])
        if s["stage"] == 1:
            tok1.setdefault((s["bench"], s["arm"]), []).append(s["mean_len"])
    gate_secs = defaultdict(list)
    for e in all_evals:
        if "tree" in e["out"] and e["out"].endswith("-val.jsonl"):
            key = None
            if e["log"].startswith("legal_rework") or e["log"].startswith("rework_r2/legal"):
                key = ("Legal Tree4 " if "tree4" in e["out"] else "Legal ") + ("100% (Saul-7B)" if "100" in e["out"] else ("20% s0 (Saul-7B)" if "tree4" in e["out"] else "20% (Saul-7B)"))
            elif e["log"].startswith("rework_r2/clinc"):
                key = "CLINC150 closed-set, R2 (Qwen3.5-4B)"
            elif e["log"].startswith("clinc_rework"):
                key = "CLINC150 open-set, v4 (Qwen3.5-4B)"
            elif e["log"].startswith("debug_static12"):
                key = "DebugBench Static-12 (Coder-7B)"
            elif e["log"].startswith("debug_rework_v1"):
                key = "DebugBench 19-class 25% (Qwen3.5-4B)"
            elif e["log"].startswith("debug_clean16") and "tree16" in e["out"]:
                key = "DebugBench Clean-16 probe (Coder-7B)"
            if key:
                arm = "TreeOOS625" if "oos625" in e["out"] else ("Tree4" if "tree4" in e["out"] else "Tree")
                gate_secs[(key, arm)].append(e["seconds"])
    rows = []
    timing = OrderedDict()
    order = ["Legal 20% (Saul-7B)", "Legal 100% (Saul-7B)", "CLINC150 closed-set, R2 (Qwen3.5-4B)", "CLINC150 closed-set, v4 archived (Qwen3.5-4B)",
             "CLINC150 open-set, v4 (Qwen3.5-4B)", "DebugBench Static-12 (Coder-7B)", "DebugBench 19-class 25% (Qwen3.5-4B)",
             "Legal Tree4 20% s0 (Saul-7B)", "Legal Tree4 100% (Saul-7B)", "DebugBench Clean-16 probe (Coder-7B)"]
    for bench in order:
        if bench not in agg:
            continue
        rows.append(("__group__", bench))
        flat = agg[bench].get("Flat")
        base = bench.replace("Tree4 ", "").replace(" s0", "") if "Tree4" in bench else bench
        if flat is None and base in agg:
            flat = agg[base].get("Flat")
        f1 = math.fsum(flat[1]) / len(flat[1]) if flat and flat[1] else None
        f2 = math.fsum(flat[2]) / len(flat[2]) if flat and flat[2] else None
        for arm in ("Flat", "RebalFlat", "Tree", "TreeOOS625", "Tree4"):
            if arm not in agg[bench]:
                continue
            a = agg[bench][arm]
            s1 = math.fsum(a[1]) / len(a[1]) if a[1] else None
            s2 = math.fsum(a[2]) / len(a[2]) if a[2] else None
            tot = (s1 + s2) if (s1 is not None and s2 is not None) else None
            gs = gate_secs.get((bench, arm))
            g = math.fsum(gs) / len(gs) if gs else None
            ftot = (f1 + f2) if (f1 is not None and f2 is not None) else None
            rec = {"n_stage1": len(a[1]), "n_stage2": len(a[2]), "stage1_s": s1, "stage2_s": s2, "total_s": tot, "gate_eval_s": g,
                   "stage1_vs_flat": (s1 / f1 - 1.0) if (s1 is not None and f1) else None,
                   "total_vs_flat": (tot / ftot - 1.0) if (tot is not None and ftot) else None,
                   "total_incl_gate_vs_flat": ((tot + (g or 0.0)) / ftot - 1.0) if (tot is not None and ftot) else None,
                   "stage1_min": min(a[1]) if a[1] else None, "stage1_max": max(a[1]) if a[1] else None}
            tk = tok1.get((bench, arm))
            rec["stage1_mean_tokens"] = (math.fsum(tk) / len(tk)) if tk else None
            timing[f"{bench} / {arm}"] = rec
            rows.append([arm, len(a[1]), f"{rec['stage1_mean_tokens']:.1f}" if tk else "n/a", f"{s1:.0f}" if s1 is not None else "n/a",
                         f"{rec['stage1_min']:.0f}-{rec['stage1_max']:.0f}" if a[1] else "n/a",
                         f"{s2:.0f}" if s2 is not None else "n/a", f"{tot:.0f}" if tot is not None else "n/a",
                         f"{g:.0f}" if g is not None else ("0" if arm in ("Flat", "RebalFlat") else "n/a"),
                         (f"{rec['stage1_vs_flat'] * 100:+.1f}%" if rec["stage1_vs_flat"] is not None and arm != "Flat" else ("ref" if arm == "Flat" else "n/a")),
                         (f"{rec['total_vs_flat'] * 100:+.1f}%" if rec["total_vs_flat"] is not None and arm != "Flat" else ("ref" if arm == "Flat" else "n/a")),
                         (f"{rec['total_incl_gate_vs_flat'] * 100:+.1f}%" if rec["total_incl_gate_vs_flat"] is not None and arm != "Flat" else ("ref" if arm == "Flat" else "n/a"))])
    T["timing"] = timing
    add_table("timing", "Training wall-clock time on one RTX 3090, from the training logs (seconds; means over completed runs)",
              ["Arm", "runs", "Stage 1 mean tokens", "Stage 1 (s)", "Stage 1 range (s)", "Stage 2 (s)", "Stage 1 + 2 (s)", "gate eval (s)",
               "Stage 1 vs Flat", "Stage 1 + 2 vs Flat", "Stage 1 + 2 + gate vs Flat"], rows,
              ["Seconds are the 'Saved ... in N s' figures of the training script (training only; model loading and test-set evaluation are identical for all arms and excluded).",
               "Gate eval = the optional Stage-1 validation pass that only tree arms run.",
               "Both arms always run the same number of optimizer steps with the same batch size; the time difference comes from prompt length, not from fewer steps. 'Stage 1 mean tokens' is the mean number of tokens per Stage-1 training row, as printed in the '[train]' log lines.",
               "Tree4 rows use the Flat arm of the same benchmark as reference. The Clean-16 probe has no Flat arm.",
               "Only runs whose two stages both finished are averaged (the Clean-16 probe is Stage 1 only by design); the archived v4 closed-set runs ran no gate pass."])

    # ---- incomplete runs
    rows = []
    inc = []
    for s in all_stages:
        if not s["completed"]:
            inc.append(s)
            rows.append([s["log"], s["header"], s["data"], s["seed"], f"stopped after step {s['last_step']} of {s['max_steps']}"])
    T["incomplete_stages"] = inc
    add_table("runs_incomplete", "Training stages that were started but did not finish (all logs)",
              ["Log", "Stage header in the log", "Training file", "Seed", "Status"], rows, tex_spec="P{5.6cm}P{6.2cm}lrP{3.4cm}", notes=
              [f"{len(all_stages)} training stages appear in the shipped logs; {len(all_stages) - len(inc)} finished and {len(inc)} did not.",
               "The stopped 100% seed-43 Flat run (v4) was later run to completion from scratch in Round 2 (rework_r2/legal). The 19-class subsets s1 and s2 were never completed: the 19-class result is a single run."])

    # ---- timeline
    rows = [[rel.split("/logs/")[0], a, b] for rel, a, b in all_marks] + [["rework_r2 (autochain)", b[:110], a] for a, b in auto if "Fetching" not in b]
    add_table("timeline", "Start and end markers written by the run scripts (UTC)", ["Run group", "Marker", "Time (UTC)"], rows,
              ["The closed-set CLINC150 setting starts as 'PROBE 1' in debug_clean16/logs/probes.log, after the open-set run group had ended: it is a post-hoc setting.",
               f"The Round-2 protocol is timestamped {FR['protocol_timestamp_utc']} UTC (DigiCert; the Sectigo token is two seconds later).",
               "The launch time of the first Round-2 process (CLINC150 R2-3: Flat and Tree on s0, then TreeOOS625 on s0-s2; 'PID 46061' above) was not logged. "
               f"It ended at {FR['process_end_utc']} UTC and its log holds {FR['training_stages']} training stages and {FR['evaluation_passes']} evaluation passes with "
               f"{FR['logged_seconds']:,.0f} s of logged time, so it was launched no later than {FR['latest_possible_launch_utc']} UTC, "
               f"{FR['seconds_from_timestamp_to_latest_possible_launch']:.0f} s after the timestamp. The time needed to load the model before each training and evaluation "
               "process is not part of the logged time, so the launch may have preceded the timestamp by a few minutes: the logs cannot show which came first.",
               f"The first evaluation pass of that process ended at least {FR['logged_seconds_until_first_evaluation']:,.0f} s after its launch. For any Round-2 result to have "
               f"existed at the time of the timestamp, that process would need more than {FR['unlogged_minutes_needed_for_a_result_before_the_timestamp']:.0f} minutes of unlogged time.",
               "Every other Round-2 process was launched after that one had ended (rows above): the remaining CLINC150 subsets on 2026-12-11 at 21:50 UTC and the legal runs on 2026-12-12 at 01:57 UTC."],
              tex_out=False)

    # ---- full ledger (Markdown only)
    rows = []
    for s in all_stages:
        rows.append([s["round"], s["bench"], s["arm"], s["stage"], s["data"], s["n"], "" if s["truncated"] is None else s["truncated"],
                     f"{s['mean_len']:.1f}", s["max_steps"], s["lr"], s["seed"], f"{s['seconds']:.1f}" if s["completed"] else f"STOPPED at step {s['last_step']}"])
    add_table("run_ledger", "Ledger of every training stage found in the logs",
              ["Round", "Benchmark", "Arm", "Stage", "Training file", "rows", "truncated rows", "mean tokens", "steps", "LR", "seed", "seconds"], rows,
              ["'truncated rows' is blank where the training script of that run did not print a truncation count (the v4 CLINC150 runs).",
               "Arm of a Stage-2 row is the arm whose Stage-1 adapter it continues from."], tex_out=False)
    return timing


# =============================================================================
# 5. Chinese case study (aggregate counts only; item-level files are not public)
# =============================================================================
def build_zh():
    rel = f"{ART}/zh_case/zh_case_summary.json"
    if not exists(rel):
        return None
    Z = load_json(rel)
    NUM["zh_case"] = Z
    A = Z["arms"]
    n_real, n_rand = Z["test"]["n_real_err"], Z["test"]["n_rand_clean"]
    rows = []
    for key, lab in (("flat", "Flat->Flat control"), ("tree", "Tree->Skip")):
        a = A[key]
        rows.append([lab, frac(a["strict"], Z["test"]["n"]), frac(a["real_det"], n_real), frac(a["real_loc"], n_real),
                     frac(a["syn_loc"], Z["test"]["n_syn_err"]), frac(a["hard_clean_ok"], Z["test"]["n_hard_clean"]),
                     frac(a["rand_clean_ok"], n_rand), f"{a['prauc_rand'] * 100:.2f} / {a['prauc_all'] * 100:.2f}"])
    M = Z["mcnemar"]
    rows.append(["Tree-only : Flat-only (exact p)", f"{M['strict'][0]}:{M['strict'][1]} ({PV(M['strict'][2])})",
                 f"{M['real_det'][0]}:{M['real_det'][1]} ({PV(M['real_det'][2])})", f"{M['real_loc'][0]}:{M['real_loc'][1]} ({PV(M['real_loc'][2])})",
                 "", "", f"{M['rand_clean'][0]}:{M['rand_clean'][1]} ({PV(M['rand_clean'][2])})", ""])
    mm = Z["matched_at_flat_spec"]
    add_table("zh_case", "Chinese case study (non-public data): final checkpoints, counts on the 1,005-item test set",
              ["Arm", "strict correct", "real errors detected", "real errors localized", "synthetic errors localized",
               "hard-clean kept clean", "random-clean kept clean", "real-error PR-AUC vs random / all clean (%)"], rows,
              ["Aggregate counts only: the test items and per-item predictions contain source text and are not released, so this table cannot be recomputed from the public repository.",
               f"With the Tree arm thresholded to the Flat arm's random-clean specificity: Tree {mm['tree_det']}/{n_real} vs Flat {mm['flat_det']}/{n_real} real errors detected; "
               f"Tree-only {mm['b']}, Flat-only {mm['c']}, exact p = {PV(mm['p'])}.",
               "PR-AUC uses the same tie-safe average precision as the legal benchmark.",
               f"With a k:0 split of discordant pairs an item-level percentile bootstrap returns p = 2 x (1 - k/n)^n whatever the data: {PV(Z['bootstrap']['real_det_p_closed_form'])} for the "
               f"{M['real_det'][0]}:{M['real_det'][1]} detection split and {PV(Z['bootstrap']['real_loc_p_closed_form'])} for the {M['real_loc'][0]}:{M['real_loc'][1]} localization split "
               f"(Monte-Carlo estimates with {Z['bootstrap']['B']:,} resamples: {PV(Z['bootstrap']['real_det_p'])} and {PV(Z['bootstrap']['real_loc_p'])}). "
               "These are several times smaller than the exact tests above, which are the appropriate ones for counts this small."])
    rows = [["Flat"] + [str(x) for x in Z["spec_sweep"]["flat"]], ["Tree"] + [str(x) for x in Z["spec_sweep"]["tree"]],
            ["Tree - Flat"] + [f"{t - f:+d}" for t, f in zip(Z["spec_sweep"]["tree"], Z["spec_sweep"]["flat"])]]
    add_table("zh_spec_curve", f"Chinese case study: real errors detected (of {n_real}) at matched random-clean specificity",
              ["Arm"] + [f">= {s}%" for s in Z["spec_sweep"]["spec_pct"]], rows,
              [f"Negatives: the {n_rand} random-clean test sentences; score 1 - p(no-defect option).",
               f"Both arms are thresholded on that score here. At Flat's own specificity ({mm['flat_rand_clean_spec'] * 100:.2f}%) the thresholded Flat arm detects "
               f"{Z['flat_matched_det_at_9575']}, while Flat's actual decisions, which define that specificity, detect {A['flat']['real_det']} ([[zh_case]]); "
               f"the paired test in [[zh_case]] uses the actual Flat decisions."])
    rows = []
    for c in Z["tree_checkpoints"]:
        rows.append([c["step"], frac(c["strict"], Z["test"]["n"]), frac(c["real_det"], n_real), frac(c["real_loc"], n_real),
                     frac(c["rand_clean_ok"], n_rand), frac(c["matched_det"], n_real)])
    rows.append(("__sep__",))
    f = A["flat"]
    rows.append(["Flat control (final step only)", frac(f["strict"], Z["test"]["n"]), frac(f["real_det"], n_real), frac(f["real_loc"], n_real),
                 frac(f["rand_clean_ok"], n_rand), frac(Z["flat_matched_det_at_9575"], n_real)])
    det = [c["real_det"] for c in Z["tree_checkpoints"]]
    hc = Z["huan_checkpoints"]
    assert len({c["n_real"] for c in hc}) == 1 and len({c["n"] for c in hc}) == 1
    add_table("zh_checkpoints", "Chinese case study: the six Tree checkpoints that were scored on the test set",
              ["Tree checkpoint (step)", "strict correct", "real errors detected", "real errors localized", "random-clean kept clean",
               "real errors detected at >= 95.75% specificity"], rows,
              ["The Flat control was trained once and scored only at its final step; the Tree configuration was scored at six checkpoints.",
               f"Across the six checkpoints of the one Tree run, real-error detection ranges from {min(det)} to {max(det)} of {n_real}; "
               f"the final-step comparison is {A['tree']['real_det']} against {A['flat']['real_det']}.",
               f"A separate single-class model (huan; its own test set of {hc[0]['n']} items, {hc[0]['n_real']} of them real errors; no Flat control) was scored at "
               f"{len(hc)} checkpoints (steps {hc[0]['step']} to {hc[-1]['step']}): " + ", ".join(str(c["real_det"]) for c in hc) + f" of {hc[0]['n_real']} real errors detected.",
               f"The {n_real} real test errors were scored by {Z['test_reuse']['eval_files_total']} evaluation files during development (per development directory: "
               + ", ".join(f"{k} {v}" for k, v in Z["test_reuse"]["by_directory"].items()) + "; these are directory names, not dates)."])
    c2 = Z["stage2_composition"]
    rows = [["flat localization rows (*_skip_loc; the test format)", c2["skip_loc"]], ["dimension-judgement rows (*_skip_dim)", c2["skip_dim"]],
            ["tree-node rows (L1 / L2 / L3)", f"{c2['tree_nodes']} ({c2['L1']} / {c2['L2']} / {c2['L3']})"],
            ["rows tagged kind = tree_replay", c2["replay"]], ["total Stage-2 rows (both arms)", c2["total"]], ("__sep__",),
            ["Flat control Stage 1: rows sampled from the Stage-2 file", Z["flat_stage1_rows"]],
            ["Tree Stage 1: tree warm-up rows (L1 / L2 / L3)", f"{Z['tree_stage1']['total']} ({Z['tree_stage1']['L1']} / {Z['tree_stage1']['L2']} / {Z['tree_stage1']['L3']})"],
            ("__sep__",),
            ["training rows drawn from the real-error pool (Stage-2 file / warm-up file)", f"{Z['real_pool']['total']} ({Z['real_pool']['skip_file']} / {Z['real_pool']['warmup_file']})"],
            ["source documents of the real test errors that also occur in training", f"{Z['real_pool']['test_docs_in_train']} of {Z['real_pool']['test_docs']}"],
            ["hard-clean test sentences that occur verbatim in training", Z["verbatim_hard_clean_overlap"]]]
    add_table("zh_composition", "Chinese case study: what the two stages were trained on", ["Item", "Rows"], rows, tex_spec="P{11.5cm}r", notes=
              ["Both arms share the Stage-2 file, which itself contains tree-node rows and replay rows; the Flat control's Stage 1 is a sample of that file. The comparison is therefore not a single-factor tree-vs-flat contrast and Stage 2 is not replay-free.",
               "Real training errors and real test errors come from the same three source works, so the real-error test rows are not out-of-distribution."])
    return Z


# =============================================================================
# 6. pre-registered verdicts and multiplicity
# =============================================================================
def build_verdicts(legal, clinc):
    runs_l, cmp20, cmpsd, cmp100, gates_l = legal
    runs_c, cmp_c, gates_c, zs_c = clinc
    V = NUM["prereg"] = OrderedDict()
    S = ["s0", "s1", "s2"]
    rows = []
    # ---- R2-3 reproduction
    band = OrderedDict()
    ok_all = True
    for a, lab in (("flat", "Flat"), ("tree", "Tree")):
        for m, mlab in (("all_acc", "All acc"), ("in_acc", "In-scope acc")):
            v4 = [runs_c[("cv4", s, a)].val[m] for s in S]
            lo, hi = min(v4), max(v4)
            new = runs_c[("cr2", "s0", a)].val[m]
            inside = lo <= new <= hi
            ok_all = ok_all and inside
            band[f"{a}/{m}"] = {"v4_min": lo, "v4_max": hi, "r2_s0": new, "inside": inside}
    V["r2_3_repro"] = {"bands": band, "passed": ok_all}
    b = band
    rows.append(["R2-3 reproduction", "Fresh s0 Flat and Tree: All acc and In-scope acc inside the v4 3-subset range; otherwise rerun all 3 subsets with the published script and supersede v4",
                 "Flat All acc " + P(b["flat/all_acc"]["r2_s0"]) + " in [" + P(b["flat/all_acc"]["v4_min"]) + ", " + P(b["flat/all_acc"]["v4_max"]) + "]: " + ("yes" if b["flat/all_acc"]["inside"] else "NO") +
                 "; Flat In-scope " + P(b["flat/in_acc"]["r2_s0"]) + " in [" + P(b["flat/in_acc"]["v4_min"]) + ", " + P(b["flat/in_acc"]["v4_max"]) + "]: " + ("yes" if b["flat/in_acc"]["inside"] else "NO") +
                 "; Tree All acc " + P(b["tree/all_acc"]["r2_s0"]) + " in [" + P(b["tree/all_acc"]["v4_min"]) + ", " + P(b["tree/all_acc"]["v4_max"]) + "]: " + ("yes" if b["tree/all_acc"]["inside"] else "NO") +
                 "; Tree In-scope " + P(b["tree/in_acc"]["r2_s0"]) + " in [" + P(b["tree/in_acc"]["v4_min"]) + ", " + P(b["tree/in_acc"]["v4_max"]) + "]: " + ("yes" if b["tree/in_acc"]["inside"] else "NO"),
                 ("Reproduction passed" if ok_all else "Reproduction NOT passed (one value outside the range): all 3 subsets rerun, Round 2 supersedes v4 for the closed-set comparison")])
    # ---- R2-3 OOS attribution
    r_rec = cmp_c["closed_r2: tree625-flat"]["oos_rec"]
    r_all = cmp_c["closed_r2: tree625-flat"]["all_acc"]
    c1 = all(d >= -0.01 for d in r_rec["diffs"])
    c2 = r_all["wins"] == 3
    c3 = r_all["p"] is not None and r_all["p"] < 0.05
    v_oos = c1 and c2 and c3
    V["r2_3_oos_ratio"] = {"oos_rec_gap_within_minus1pp_on_3of3": c1, "all_acc_positive_on_3of3": c2, "run_level_p_below_0.05": c3, "supported": v_oos,
                           "tree625_minus_flat_oos_rec": r_rec["diffs"], "tree625_minus_flat_all_acc": r_all["diffs"], "p_all_acc": r_all["p"]}
    t_all = cmp_c["closed_r2: tree-flat"]["all_acc"]
    t_f1 = cmp_c["closed_r2: tree-flat"]["oos_f1"]
    rows.append(["R2-3 OOS-ratio attribution", "TreeOOS625 - Flat: OOS recall gap >= -1.0 pp on 3/3 subsets AND All acc difference positive on 3/3 subsets with run-level p < 0.05; otherwise report that Tree-Skip does not outperform equal-budget Flat on overall CLINC150 accuracy",
                 "OOS recall diff " + " / ".join(D(x) for x in r_rec["diffs"]) + " pp (>= -1.0 on " + str(sum(1 for d in r_rec["diffs"] if d >= -0.01)) + "/3); All acc diff " +
                 " / ".join(D(x) for x in r_all["diffs"]) + " pp (positive on " + frac(r_all["wins"], 3) + "), t(2) = " + TS(r_all["t"]) + ", p = " + PV(r_all["p"]),
                 ("Criterion met" if v_oos else "Criterion NOT met: by the pre-registered rule, Tree-Skip is not shown to outperform equal-budget Flat on overall CLINC150 accuracy") +
                 ". For reference, natural-ratio Tree - Flat All acc: " + " / ".join(D(x) for x in t_all["diffs"]) + " pp, mean " + D(t_all["mean"]) + ", t(2) = " + TS(t_all["t"]) + ", p = " + PV(t_all["p"]) +
                 "; OOS F1 mean " + D(t_f1["mean"]) + ", p = " + PV(t_f1["p"])])
    # ---- R2-1
    tr = cmp20["tree-rebal"]
    tf = cmp20["tree-flat"]
    rf = cmp20["rebal-flat"]

    def met(c, m):
        return c[m]["wins"] >= 4 and c[m]["p"] is not None and c[m]["p"] < 0.05

    gain_ok = tr["mac_pr_auc"]["mean"] >= 0.01
    per_metric = {m: met(tr, m) for m in LEGAL_PRIMARY_20}
    supports_tree = any(per_metric.values()) and gain_ok
    rebal_only = all(any(met(c, m) for m in LEGAL_PRIMARY_20) for c in (tf, rf)) and not supports_tree
    null = not any(met(tf, m) for m in LEGAL_PRIMARY_20) and not any(met(rf, m) for m in LEGAL_PRIMARY_20)
    V["r2_1"] = {"tree_vs_rebal_per_primary_metric_meets_4of5_and_p<0.05": per_metric, "pr_auc_gain_at_least_1pp": gain_ok,
                 "supports_tree_structure": supports_tree, "supports_rebalancing_only": rebal_only, "null": null,
                 "tree_vs_flat_meets": {m: met(tf, m) for m in LEGAL_PRIMARY_20}, "rebal_vs_flat_meets": {m: met(rf, m) for m in LEGAL_PRIMARY_20}}

    def desc(c, m):
        r = c[m]
        return f"{D(r['mean'])} pp, {frac(r['wins'], r['n'])} subsets, t(4) = {TS(r['t'])}, p = {PV(r['p'])}"

    rows.append(["R2-1 legal 20%, Tree vs RebalFlat", "Supports tree structure: Tree beats RebalFlat on >= 4/5 subsets AND run-level p < 0.05 on at least one primary metric, with Macro PR-AUC mean gain >= +1.0 pp",
                 "Macro PR-AUC: " + desc(tr, "mac_pr_auc") + "; UnfairRec at Flat's specificity: " + desc(tr, "rec_at_flat_spec"),
                 ("Criterion met" if supports_tree else "Criterion NOT met") + " (" + ", ".join(f"{LEGAL_NAMES[m].split(' (')[0]}: {'met' if ok else 'not met'}" for m, ok in per_metric.items()) +
                 "; raw p vs Bonferroni 0.025 for the two primary tests: " + ", ".join(("below" if tr[m]["p"] < 0.025 else "above") for m in LEGAL_PRIMARY_20) + ")"])
    rows.append(["R2-1 legal 20%, rebalancing alone", "Supports class rebalancing only: Tree and RebalFlat both beat Flat on >= 4/5 subsets with run-level p < 0.05, while Tree vs RebalFlat is not significant or below 1.0 pp",
                 "RebalFlat - Flat Macro PR-AUC: " + desc(rf, "mac_pr_auc") + "; UnfairRec at Flat's specificity: " + desc(rf, "rec_at_flat_spec") +
                 ". Tree - Flat Macro PR-AUC: " + desc(tf, "mac_pr_auc") + "; UnfairRec at Flat's specificity: " + desc(tf, "rec_at_flat_spec"),
                 "Applies" if rebal_only else "Does not apply: RebalFlat does not reliably beat Flat"])
    rows.append(["R2-1 legal 20%, null", "Null / noise: neither Tree nor RebalFlat reliably beats Flat across 5 subsets (run-level p >= 0.05)", "see the two rows above",
                 "Applies" if null else "Does not apply: Tree beats Flat on the pre-registered criterion for " +
                 ", ".join(LEGAL_NAMES[m].split(" (")[0] for m in LEGAL_PRIMARY_20 if met(tf, m))])
    # ---- R2-2
    r100 = cmp100["tree-flat"]
    ok100 = {m: (r100[m]["wins"] == 3 and r100[m]["p"] is not None and r100[m]["p"] < 0.05) for m in LEGAL_PRIMARY_100}
    V["r2_2"] = {"tree3_beats_flat_per_primary_metric": ok100, "tree3_beats_flat": any(ok100.values())}
    rows.append(["R2-2 legal 100%", "Tree3 beats Flat only if 3/3 seeds are positive and run-level p < 0.05; otherwise report null or negative",
                 "; ".join(f"{LEGAL_NAMES[m].split(' (')[0]}: " + " / ".join(D(x) for x in r100[m]["diffs"]) + f" pp, mean {D(r100[m]['mean'])}, {frac(r100[m]['wins'], 3)} positive, t(2) = {TS(r100[m]['t'])}, p = {PV(r100[m]['p'])}" for m in LEGAL_PRIMARY_100),
                 "Tree3 beats Flat" if any(ok100.values()) else "Null: Tree3 does not beat Flat on 100% data"])
    add_table("prereg_verdicts", "Round-2 pre-registered decision rules (prereg/PROTOCOL_R2_redacted.md) next to the results",
              ["Experiment", "Rule fixed in advance", "Observed", "Verdict"], rows, tex_spec="P{2.4cm}P{6.0cm}P{6.6cm}P{4.8cm}", notes=
              ["The 'Observed' column is computed by scripts/make_all_tables.py from the prediction files; the rules are quoted from the protocol in shortened form.",
               "Not everything was new information when the protocol was stamped: the Flat and Tree runs on subsets s0-s2 (legal 20%) and on seed 42 (legal 100%) already existed. The RebalFlat arm, subsets s3-s4, the extra seeds and all Round-2 CLINC150 runs did not.",
               f"The protocol is timestamped {PROTOCOL_STAMP_UTC} UTC, earlier than every Round-2 result. The launch time of the first Round-2 process (CLINC150) was not logged "
               "and lies within minutes of the timestamp; the logs cannot show which came first ([[timeline]])."])

    # ---- multiplicity overview
    rows = [["R2-1 legal 20%: Tree vs RebalFlat on the 2 primary metrics (the verdict rule)", 2, "0.0250",
             ", ".join(f"{PV(tr[m]['p'])}" for m in LEGAL_PRIMARY_20), sum(1 for m in LEGAL_PRIMARY_20 if tr[m]["p"] < 0.025)],
            ["R2-1 legal 20%: 3 pairwise comparisons x 2 primary metrics", 6, "0.0083",
             ", ".join(PV(c[m]["p"]) for c in (tf, tr, rf) for m in LEGAL_PRIMARY_20), sum(1 for c in (tf, tr, rf) for m in LEGAL_PRIMARY_20 if c[m]["p"] < 0.05 / 6)],
            ["R2-2 legal 100%: Tree3 vs Flat on the 2 primary metrics", 2, "0.0250", ", ".join(PV(r100[m]["p"]) for m in LEGAL_PRIMARY_100),
             sum(1 for m in LEGAL_PRIMARY_100 if r100[m]["p"] < 0.025)],
            ["R2-3 CLINC150 closed: 2 comparisons vs Flat x 2 primary metrics", 4, "0.0125",
             ", ".join(PV(cmp_c[k][m]["p"]) for k in ("closed_r2: tree-flat", "closed_r2: tree625-flat") for m in ("all_acc", "oos_f1")),
             sum(1 for k in ("closed_r2: tree-flat", "closed_r2: tree625-flat") for m in ("all_acc", "oos_f1") if cmp_c[k][m]["p"] < 0.0125)],
            ["All Round-2 primary run-level tests together", 12, "0.0042", "(the 12 p-values above)",
             sum(1 for c in (tf, tr, rf) for m in LEGAL_PRIMARY_20 if c[m]["p"] < 0.05 / 12) + sum(1 for m in LEGAL_PRIMARY_100 if r100[m]["p"] < 0.05 / 12) +
             sum(1 for k in ("closed_r2: tree-flat", "closed_r2: tree625-flat") for m in ("all_acc", "oos_f1") if cmp_c[k][m]["p"] < 0.05 / 12)]]
    V["multiplicity"] = [dict(zip(["family", "tests", "bonferroni", "p_values", "below_line"], r)) for r in rows]
    add_table("multiplicity", "Multiple-comparison overview for the pre-registered run-level tests",
              ["Family of tests", "tests", "Bonferroni line (0.05 / tests)", "run-level p-values", "tests below the line"], rows, tex_spec="P{7.4cm}rrP{5.4cm}r", notes=
              ["Wording rule used in all documents: a result is called statistically significant only if its run-level p-value is below the Bonferroni line of its family in this table; raw p-values are always shown next to the line.",
               "The protocol fixed the primary metrics, the comparisons and the verdict rules, and asked for Bonferroni lines next to the raw p-values. It did not say how to group the tests into families: "
               "the grouping by experiment used here was chosen at analysis time, which is why the line for all twelve tests together is shown as well.",
               "Secondary-metric tables carry their own test counts and Bonferroni lines in their notes."])


def build_summary(legal, clinc, debug):
    runs_l, cmp20, cmpsd, cmp100, gates_l = legal
    runs_c, cmp_c, gates_c, zs_c = clinc
    cmp_item, cmp_slug, gates12 = debug
    DB, Z = NUM["debugbench"], NUM.get("zh_case")
    tf, tr = cmp20["tree-flat"], cmp20["tree-rebal"]
    rows = []

    def row(setting, runs, metric, r, reading):
        rows.append([setting, runs, metric, P(r["b_mean"]), P(r["a_mean"]), D(r["mean"]), frac(r["wins"], r["n"]), PV(r["p"]), reading])

    # the fixed readings below are guarded by assertions: if the data changed, this script fails instead of printing a false sentence
    r = tf["mac_pr_auc"]
    assert r["wins"] == 5 and r["p"] < 0.05 / 6 and tr["mac_pr_auc"]["wins"] == 5 and 0.05 / 6 < tr["mac_pr_auc"]["p"] < 0.025
    row("Legal UNFAIR-ToS 20% (Saul-7B)", "5 subsets", "Macro PR-AUC", r,
        "Tree ahead; also ahead of the rebalanced flat control by " + D(tr["mac_pr_auc"]["mean"]) + " pp (" + frac(tr["mac_pr_auc"]["wins"], 5) + ", p = " + PV(tr["mac_pr_auc"]["p"]) + "); pre-registered criterion met")
    r = tf["rec_at_flat_spec"]
    assert r["p"] > 0.05 and tr["rec_at_flat_spec"]["p"] > 0.05
    row("Legal UNFAIR-ToS 20% (Saul-7B)", "5 subsets", "Unfair recall at Flat's clean specificity", r, "no reliable difference (second pre-registered primary metric)")
    for m, lab in (("mac_pr_auc", "Macro PR-AUC"), ("glob_mic8", "Global Val-T Micro-F1")):
        r = cmp100["tree-flat"][m]
        assert r["p"] > 0.05 and r["wins"] < 3
        row("Legal UNFAIR-ToS 100% (Saul-7B)", "3 seeds", lab, r, "no difference")
    r = cmp_c["closed_r2: tree-flat"]["all_acc"]
    v4 = cmp_c["closed_v4: tree-flat"]["all_acc"]
    assert r["wins"] == 3 and r["p"] > 0.05 and v4["mean"] < 0
    row("CLINC150 5-shot, closed-set prompt (Qwen3.5-4B)", "3 subsets", "All accuracy", r,
        "Tree ahead in 3/3 but not significant with n = 3; the archived v4 runs of the same configuration gave " + D(v4["mean"]) + " pp; pre-registered control arm failed its criterion")
    r = cmp_c["closed_r2: tree-flat"]["oos_f1"]
    assert r["p"] > 0.05
    row("CLINC150 5-shot, closed-set prompt (Qwen3.5-4B)", "3 subsets", "OOS F1", r, "no reliable difference")
    r = cmp_c["open_v4: tree-flat"]["all_acc"]
    assert r["wins"] == 0 and r["mean"] < 0
    row("CLINC150 5-shot, open-set prompt (Qwen3.5-4B)", "3 subsets", "All accuracy", r, "Tree behind in 3/3")
    for m, lab in (("mac_all", "Macro-F1 (12 classes)"), ("mac_pr_auc", "Macro PR-AUC")):
        r = cmp_item[m]
        assert r["wins"] == 0 and r["losses"] == 3 and 0.05 / 10 < r["p"] < 0.05
        row("DebugBench Static-12 (Qwen2.5-Coder-7B)", "3 seeds", lab, r, "Tree behind in 3/3: small, consistent negative (raw p < 0.05, above the Bonferroni line)")
    c19 = DB["cls19_s0"]
    r19 = c19["cmp"]["top1"]
    rows.append(["DebugBench 19-class (Qwen3.5-4B)", "1 run", "Top-1", P(c19["flat"]["top1"]), P(c19["tree"]["top1"]), D(r19["mean"]), "n/a", "n/a",
                 "single run, no difference (item bootstrap p = " + PB(r19["boot"]) + ")"])
    if Z:
        mm = Z["matched_at_flat_spec"]
        n_real = Z["test"]["n_real_err"]
        assert mm["p"] > 0.05
        rows.append(["Chinese case study, non-public (Qwen3.5-4B)", "1 run", "real errors detected at Flat's random-clean specificity",
                     frac(mm["flat_det"], n_real), frac(mm["tree_det"], n_real), f"{mm['tree_det'] - mm['flat_det']:+d} items", "n/a",
                     "exact " + PV(mm["p"]), "no difference at matched specificity; not a single-factor comparison; test set reused during development"])
    NUM["summary_rows"] = rows
    add_table("summary", "Overview: Tree->Skip versus equal-budget Flat->Flat on the main metric of every setting",
              ["Setting", "Runs", "Metric", "Flat", "Tree", "Tree - Flat (pp)", "runs with Tree ahead", "run-level p", "Reading"], rows,
              tex_spec="P{3.1cm}lP{2.7cm}rrrrrP{4.6cm}", notes=
              ["Flat and Tree columns are means over the runs, in %. Run-level p: two-sided paired t-test with the training run as the unit.",
               "Every row uses the final Stage-2 checkpoint and the same number of optimizer steps in both arms.",
               "No row is corrected for multiplicity here; see [[multiplicity]] for the families of pre-registered tests and their Bonferroni lines."])


# =============================================================================
# 7. Round 3 (follow-up): node-level adapter allocation (public data) and the R3 tree-vs-flat runs
# =============================================================================
R3_PH = ["determiner_noun_agreement", "subject_verb_agreement", "argument_structure", "filler_gap_dependency", "island_effects"]
R3_SEEDS = [1, 3, 4, 5, 6, 7, 8]          # confirmatory seeds of PLAN_NODES / PLAN_EXTRA / PLAN_MORE; seed 2 was the pilot
R3_FAMS = ["qwen_main", "qwen_para", "smol_main", "qwen_more", "qwen_more_para"]


def r3_auc(pos, neg):
    """Mann-Whitney AUC with mid-ranks for ties (the same function as the scoring scripts in r3/nodes/)."""
    s = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    rank, i = {}, 0
    while i < len(s):
        j = i
        while j < len(s) and s[j][0] == s[i][0]:
            j += 1
        for k in range(i, j):
            rank[k] = (i + j + 1) / 2
        i = j
    return (sum(rank[k] for k in range(len(s)) if s[k][1]) - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def r3_load(relpath):
    by = defaultdict(list)
    for o in load_jsonl(relpath):
        by[o["id"].split("|")[0]].append(o)
    return {n: {"acc": 100 * sum(o["pred"] == o["gold"] for o in v) / len(v),
                "auc": 100 * r3_auc([o["probs"][0] for o in v if o["gold"] == 0], [o["probs"][0] for o in v if o["gold"] == 1])}
            for n, v in by.items()}


def r3_verdict(r):
    ok = r["wins"] >= len(r["diffs"]) - 1 and r["p"] is not None and r["p"] < ALPHA and r["mean"] > 0
    return "holds" if ok else "not supported"


def build_r3():
    base = f"{ART}/r3_nodes"
    if not exists(base):
        return None
    C = {}
    for fam in R3_FAMS:
        for s in R3_SEEDS:
            d = os.path.join(ROOT, ART, "r3_nodes", fam, f"seed{s}")
            for f in sorted(os.listdir(d)):
                assert f.endswith(".jsonl.gz"), f
                C[(fam, s, f[:-len(".jsonl.gz")])] = r3_load(f"{base}/{fam}/seed{s}/{f}")
    NEW = {s: load_lines(f"{base}/nodes_meta/seed{s}/new_node.txt")[0].strip() for s in R3_SEEDS}
    PARA = {s: load_lines(f"{base}/nodes_meta/seed{s}/para_node.txt")[0].strip() for s in R3_SEEDS}
    Q, QP, SM = ("qwen_more", "qwen_main"), ("qwen_more_para", "qwen_para"), ("smol_main",)

    def get(fams, s, cell):
        for f in fams:
            if (f, s, cell) in C:
                return C[(f, s, cell)]
        raise KeyError((fams, s, cell))

    def old4(s):
        return [p for p in R3_PH if p != NEW[s]]

    def old3(s):
        return [p for p in old4(s) if p != PARA[s]]

    def om(m, ns):
        return math.fsum(m[n]["acc"] for n in ns) / len(ns)

    def drop(fams, s, cell, which):
        ns = old4(s) if which == 4 else old3(s)
        return om(get(fams, s, "A"), ns) - om(get(fams, s, cell), ns)

    def auc(fams, s, cell, node):
        return get(fams, s, cell)[NEW[s] if node == "new" else "olid"]["auc"]

    def para(s, cell, k="auc"):
        return get(QP, s, cell)["para:" + PARA[s]][k]

    def fork(fams, s, c, steps):
        node = "new" if c == "compat" else "olid"
        return auc(fams, s, f"SH_{c}_{steps}", node) - auc(fams, s, f"SEP_{c}_{steps}", node)

    prim = [
        ("PLAN_NODES", "H1", "Qwen2.5-1.5B", "old-node drop without replay: similar node - different-logic node (150 steps)",
         lambda s: drop(Q, s, "SH_compat_150", 4) - drop(Q, s, "SH_olid_150", 4)),
        ("PLAN_NODES", "H2", "Qwen2.5-1.5B", "new-node AUC at 40 steps, similar node: fork of the main adapter - fresh adapter",
         lambda s: fork(Q, s, "compat", 40)),
        ("PLAN_NODES", "H3", "Qwen2.5-1.5B", "old-node drop when the similar node is trained into the main adapter with replay (150 steps)",
         lambda s: drop(Q, s, "SHR_compat_150", 4)),
        ("PLAN_NODES", "H4", "Qwen2.5-1.5B", "fork advantage at 40 steps: similar node - different-logic node",
         lambda s: fork(Q, s, "compat", 40) - fork(Q, s, "olid", 40)),
        ("PLAN_EXTRA", "H1b", "SmolLM2-1.7B", "as H1", lambda s: drop(SM, s, "SH_compat_150", 4) - drop(SM, s, "SH_olid_150", 4)),
        ("PLAN_EXTRA", "H2b", "SmolLM2-1.7B", "as H2", lambda s: fork(SM, s, "compat", 40)),
        ("PLAN_EXTRA", "H3b", "SmolLM2-1.7B", "as H3", lambda s: drop(SM, s, "SHR_compat_150", 4)),
        ("PLAN_EXTRA", "H4b", "SmolLM2-1.7B", "as H4", lambda s: fork(SM, s, "compat", 40) - fork(SM, s, "olid", 40)),
        ("PLAN_EXTRA", "H5", "Qwen2.5-1.5B", "drop of the 3 unrelated old nodes without replay: similar (conflicting) node - same-meaning paraphrase node",
         lambda s: drop(Q, s, "SH_compat_150", 3) - drop(Q, s, "SH_para_150", 3)),
        ("PLAN_EXTRA", "H6", "Qwen2.5-1.5B", "as H5, with replay",
         lambda s: drop(Q, s, "SHR_compat_150", 3) - drop(Q, s, "SHR_para_150", 3)),
        ("PLAN_EXTRA", "H7", "Qwen2.5-1.5B", "paraphrase-node AUC at 40 steps: fork - fresh",
         lambda s: para(s, "SH_para_40") - para(s, "SEP_para_40")),
        ("PLAN_EXTRA", "H8", "Qwen2.5-1.5B", "old-node drop after weight merging (main + fresh adapter): similar node - different-logic node",
         lambda s: drop(Q, s, "MG_compat_150", 4) - drop(Q, s, "MG_olid_150", 4)),
        ("PLAN_EXTRA", "H9", "Qwen2.5-1.5B", "old-node drop, similar node: weight merging - continued training with replay",
         lambda s: drop(Q, s, "MG_compat_150", 4) - drop(Q, s, "SHR_compat_150", 4)),
        ("PLAN_MORE", "H10", "Qwen2.5-1.5B", "new-node AUC with 25 training rows, similar node: fork - fresh",
         lambda s: fork(Q, s, "compat", "n25")),
        ("PLAN_MORE", "H11", "Qwen2.5-1.5B", "fork advantage with 25 rows: similar node - different-logic node",
         lambda s: fork(Q, s, "compat", "n25") - fork(Q, s, "olid", "n25")),
        ("PLAN_MORE", "H12", "Qwen2.5-1.5B", "accuracy of the old node that the paraphrase node restates (shared adapter, replay): clean - mislabelled paraphrase data",
         lambda s: get(Q, s, "SHR_para_150")[PARA[s]]["acc"] - get(Q, s, "SHR_parabad_150")[PARA[s]]["acc"]),
        ("PLAN_MORE", "H13", "Qwen2.5-1.5B", "old-node drop of the shared adapter: 50 replay rows - 400 replay rows",
         lambda s: drop(Q, s, "SHR_compat_r50_150", 4) - drop(Q, s, "SHR_compat_150", 4)),
    ]
    sec = [
        ("PLAN_NODES", "Qwen2.5-1.5B", "new-node AUC, different-logic node, 40 steps: fork - fresh", lambda s: fork(Q, s, "olid", 40)),
        ("PLAN_NODES", "Qwen2.5-1.5B", "new-node AUC, different-logic node, 150 steps: fork - fresh", lambda s: fork(Q, s, "olid", 150)),
        ("PLAN_NODES", "Qwen2.5-1.5B", "new-node AUC, similar node, 150 steps: fork - fresh", lambda s: fork(Q, s, "compat", 150)),
        ("PLAN_NODES", "Qwen2.5-1.5B", "old-node drop with replay, 40 steps: different-logic - similar node",
         lambda s: drop(Q, s, "SHR_olid_40", 4) - drop(Q, s, "SHR_compat_40", 4)),
        ("PLAN_NODES", "Qwen2.5-1.5B", "old-node drop with replay, 150 steps: different-logic - similar node",
         lambda s: drop(Q, s, "SHR_olid_150", 4) - drop(Q, s, "SHR_compat_150", 4)),
        ("PLAN_EXTRA", "Qwen2.5-1.5B", "drop of the 3 unrelated old nodes, paraphrase node without replay (150 steps)",
         lambda s: drop(Q, s, "SH_para_150", 3)),
        ("PLAN_EXTRA", "Qwen2.5-1.5B", "paraphrase-node AUC at 150 steps: fork - fresh", lambda s: para(s, "SH_para_150") - para(s, "SEP_para_150")),
        ("PLAN_EXTRA", "Qwen2.5-1.5B", "new-node AUC, similar node, 40 steps: merged - fresh", lambda s: auc(Q, s, "MG_compat_40", "new") - auc(Q, s, "SEP_compat_40", "new")),
        ("PLAN_EXTRA", "Qwen2.5-1.5B", "new-node AUC, similar node, 150 steps: merged - fresh", lambda s: auc(Q, s, "MG_compat_150", "new") - auc(Q, s, "SEP_compat_150", "new")),
        ("PLAN_EXTRA", "Qwen2.5-1.5B", "new-node AUC, different-logic node, 40 steps: merged - fresh", lambda s: auc(Q, s, "MG_olid_40", "olid") - auc(Q, s, "SEP_olid_40", "olid")),
        ("PLAN_EXTRA", "Qwen2.5-1.5B", "new-node AUC, different-logic node, 150 steps: merged - fresh", lambda s: auc(Q, s, "MG_olid_150", "olid") - auc(Q, s, "SEP_olid_150", "olid")),
        ("PLAN_EXTRA", "Qwen2.5-1.5B", "old-node drop, similar node, 40 steps: merged - shared with replay",
         lambda s: drop(Q, s, "MG_compat_40", 4) - drop(Q, s, "SHR_compat_40", 4)),
        ("PLAN_MORE", "Qwen2.5-1.5B", "new-node AUC, similar node, 100 rows: fork - fresh", lambda s: fork(Q, s, "compat", "n100")),
        ("PLAN_MORE", "Qwen2.5-1.5B", "new-node AUC, similar node, 400 rows (= the 150-step cells): fork - fresh", lambda s: fork(Q, s, "compat", 150)),
        ("PLAN_MORE", "Qwen2.5-1.5B", "new-node AUC, different-logic node, 25 rows: fork - fresh", lambda s: fork(Q, s, "olid", "n25")),
        ("PLAN_MORE", "Qwen2.5-1.5B", "new-node AUC, similar node: fork with 25 rows - fresh with 100 rows",
         lambda s: auc(Q, s, "SH_compat_n25", "new") - auc(Q, s, "SEP_compat_n100", "new")),
        ("PLAN_MORE", "Qwen2.5-1.5B", "new-node AUC, similar node: fork with 25 rows - fresh with 400 rows",
         lambda s: auc(Q, s, "SH_compat_n25", "new") - auc(Q, s, "SEP_compat_150", "new")),
        ("PLAN_MORE", "Qwen2.5-1.5B", "paraphrase-node accuracy, separate adapter: clean - mislabelled data",
         lambda s: para(s, "SEP_para_150", "acc") - para(s, "SEP_parabad_150", "acc")),
        ("PLAN_MORE", "Qwen2.5-1.5B", "paraphrase-node accuracy, shared adapter with replay: clean - mislabelled data",
         lambda s: para(s, "SHR_para_150", "acc") - para(s, "SHR_parabad_150", "acc")),
        ("PLAN_MORE", "Qwen2.5-1.5B", "drop of the 3 unrelated old nodes, shared adapter with replay: mislabelled - clean paraphrase data",
         lambda s: drop(Q, s, "SHR_parabad_150", 3) - drop(Q, s, "SHR_para_150", 3)),
        ("PLAN_MORE", "Qwen2.5-1.5B", "old-node drop of the shared adapter: 50 replay rows - no replay",
         lambda s: drop(Q, s, "SHR_compat_r50_150", 4) - drop(Q, s, "SH_compat_150", 4)),
    ]
    out = OrderedDict()
    rows = []
    for plan, h, model, text, f in prim:
        r = paired_t([f(s) for s in R3_SEEDS])
        v = r3_verdict(r)
        out[h] = {"plan": plan, "model": model, "contrast": text, "seeds": R3_SEEDS, "diffs": r["diffs"], "mean": r["mean"],
                  "wins": r["wins"], "p": r["p"], "verdict": v}
        rows.append([plan, h, model, text, ", ".join(f"{x:+.1f}" for x in r["diffs"]), f"{r['mean']:+.2f}",
                     frac(r["wins"], r["n"]), PV(r["p"]), v])
    add_table("r3_nodes_prereg", "Round 3: pre-registered hypotheses on node-level adapter allocation (BLiMP + OLID, 7 confirmatory seeds)",
              ["Plan", "Hyp.", "Base model", "Contrast (predicted > 0)", "per-seed differences (seeds 1, 3-8)", "mean", "seeds > 0", "p", "Verdict"], rows,
              tex_spec="llP{2.3cm}P{8.2cm}P{6.4cm}rrrl", notes=
              ["Differences are in points: accuracy (%) for old-node drops and old-node accuracy, AUC x 100 for new-node and paraphrase-node AUC. "
               "An old-node drop is the main adapter A's mean accuracy on the old nodes minus the evaluated adapter's mean accuracy on the same nodes.",
               "Decision rule fixed in each plan before the confirmatory runs: a hypothesis holds if at least 6 of the 7 seeds have the predicted sign "
               "and the two-sided paired t-test over the 7 seeds gives p < 0.05. Seed 2 was the pilot of each plan and is not part of any test.",
               "SH = fork of the main adapter trained on the new node only; SHR = the same with replay of the old nodes (400 rows unless stated); "
               "SEP = fresh adapter; MG = the main adapter and the fresh adapter merged by adding their LoRA weights. "
               "Every grammar node asks 'does this sentence contain an error of type X?' over one BLiMP phenomenon; the similar new node is a held-out phenomenon asked the same way; the different-logic new node is OLID 'is this tweet offensive?'.",
               "No correction across the 17 tests; the three plans were registered and timestamped one after another (r3/prereg/)."])
    rows = []
    for plan, model, text, f in sec:
        r = paired_t([f(s) for s in R3_SEEDS])
        out.setdefault("secondary", []).append({"plan": plan, "contrast": text, "diffs": r["diffs"], "mean": r["mean"], "wins": r["wins"], "p": r["p"]})
        rows.append([plan, model, text, ", ".join(f"{x:+.1f}" for x in r["diffs"]), f"{r['mean']:+.2f}", frac(r["wins"], r["n"]), PV(r["p"])])
    add_table("r3_nodes_secondary", "Round 3: secondary node-level contrasts (reported, not part of the pre-registered decisions)",
              ["Plan", "Base model", "Contrast", "per-seed differences (seeds 1, 3-8)", "mean", "seeds > 0", "p"], rows,
              tex_spec="lP{2.3cm}P{9.8cm}P{6.6cm}rrr", notes=
              ["Same units, seeds and test as [[r3_nodes_prereg]]; these contrasts were listed as secondary in the plans or computed afterwards, so their p-values are descriptive."])
    # cell means
    rows = []
    for lab, fams, ns in (("Qwen2.5-1.5B", Q, None), ("SmolLM2-1.7B", SM, None)):
        A_old = [om(get(fams, s, "A"), old4(s)) for s in R3_SEEDS]
        rows.append(("__group__", lab + ": main adapter A, mean accuracy on the 4 old nodes " + f"{math.fsum(A_old) / len(A_old):.2f}"
                     + f" (lowest seed {min(A_old):.2f})"))
        cells = ["SEP_compat_40", "SH_compat_40", "SH_compat_150", "SHR_compat_150", "SEP_olid_40", "SH_olid_40", "SH_olid_150"]
        if fams == Q:
            cells = ["SEP_compat_n25", "SH_compat_n25"] + cells[:3] + ["SHR_compat_40", "SHR_compat_150", "SHR_compat_r50_150", "MG_compat_40", "MG_compat_150"] + cells[4:] + ["MG_olid_150"]
        for cell in cells:
            node = "new" if "compat" in cell else "olid"
            a = [auc(fams, s, cell, node) for s in R3_SEEDS]
            dr = [drop(fams, s, cell, 4) for s in R3_SEEDS] if not cell.startswith("SEP") else None
            rows.append([cell, "similar" if node == "new" else "different-logic", f"{math.fsum(a) / len(a):.2f}",
                         "0 (separate)" if dr is None else f"{math.fsum(dr) / len(dr):.2f}"])
    add_table("r3_nodes_cells", "Round 3: mean over the 7 confirmatory seeds of every node-level cell used in the tests",
              ["Cell", "new node", "new-node AUC", "old-node drop"], rows, notes=
              ["Cell names: arm_node_steps; n25 / n100 = 25 / 100 training rows of the new node (the 40- and 150-step cells use 400 rows); r50 = 50 replay rows instead of 400.",
               "A separate adapter (SEP) does not change the main adapter, so its old-node drop is 0 by construction."])
    NUM["r3_nodes"] = out
    # ---- Chinese R3 (aggregates of non-public items)
    zh = OrderedDict()
    rows = []
    designs = (("r3_eval", "N = 1,600, Flat Stage 1 = other rows"), ("r3_eval_n100", "N = 100, Flat Stage 1 = other rows"),
               ("r3_eval_n400", "N = 400, Flat Stage 1 = other rows"), ("r3_eval_same", "same 200 sentences per seed, Flat Stage 1 = the same rows again"))
    for key, lab in designs:
        Z = load_json(f"{ART}/r3_zh/{key}.json")
        cmpz = Z["comparisons"]["tree-flat"]
        zh[key] = cmpz
        rows.append(("__group__", lab))
        for m, ml in (("strict", "strict accuracy (%)"), ("prauc_real_rand", "real-error PR-AUC vs random clean"), ("prauc_real_allclean", "real-error PR-AUC vs all clean"),
                      ("real_det", "real errors detected (of 45)"), ("rand_clean_ok", "random-clean kept clean (of 400)"), ("hard_clean_ok", "hard-clean kept clean")):
            c = cmpz[m]
            fl = [Z["runs"][f"flat_seed{s}"][m] for s in range(1, 6)]
            tr = [Z["runs"][f"tree_seed{s}"][m] for s in range(1, 6)]
            r = paired_t([float(x) for x in c["diffs"]])
            assert abs(r["mean"] - c["mean"]) < 1e-9
            rows.append([ml, f"{math.fsum(fl) / 5:.2f}", f"{math.fsum(tr) / 5:.2f}", f"{r['mean']:+.2f}", frac(r["wins"], r["n"]), PV(r["p"])])
    add_table("r3_zh", "Round 3, Chinese defect localisation (non-public data): Tree Stage 1 versus Flat Stage 1, 5 seeds per design",
              ["Metric", "Flat", "Tree", "Tree - Flat", "seeds Tree ahead", "p"], rows, notes=
              ["Aggregate numbers only: the test items contain source text and are not released, so this table cannot be recomputed from the public repository.",
               "Pre-registered reading (r3/prereg/PLAN_R3.md): Tree helps only if it is ahead on at least 4 of 5 seeds with p < 0.05 on strict accuracy or on real-error PR-AUC vs random clean. No design meets it.",
               "Count rows are means of counts over the 5 seeds. In the same-sentence design the Flat arm trains on the same rows twice (FlatSame of the plan addendum)."])
    NUM["r3_zh"] = zh
    # ---- calibration prediction
    CA = load_json(f"{ART}/r3_zh/calib_all.json")
    CN = load_json(f"{ART}/r3_zh/calib_new.json")
    rows = [("__group__", "source of the prediction (post-hoc, shipped predictions)")]
    for key, lab in (("legal 20% (5 subsets)", "Legal 20%, 5 subsets"), ("legal 100% (3 seeds)", "Legal 100%, 3 seeds"), ("DebugBench Static-12 (3 seeds)", "DebugBench Static-12, 3 seeds")):
        for m in ("nll", "ece"):
            d = [t - f for t, f in zip(CA[key][m]["tree"], CA[key][m]["flat"])]
            r = paired_t(d)
            rows.append([lab, m.upper(), frac(r["losses"], r["n"]), f"{r['mean']:+.4f}", PV(r["p"]), "source"])
    rows.append(("__group__", "test of the timestamped prediction (runs not seen when it was registered)"))
    cal = OrderedDict()
    for key, lab in (("zh N=1600", "Chinese N = 1,600, seeds 2-5"), ("zh N=400", "Chinese N = 400, seeds 1-5"), ("zh N=100", "Chinese N = 100, seeds 1-5")):
        for m in ("nll", "ece"):
            d = CN[key]["tree-flat"][m]["diffs"]
            r = paired_t(d)
            ok = r["losses"] >= 4 and r["mean"] < 0
            cal[f"{key}/{m}"] = {"diffs": d, "tree_lower": r["losses"], "p": r["p"], "met": ok}
            rows.append([lab, m.upper(), frac(r["losses"], r["n"]), f"{r['mean']:+.4f}", PV(r["p"]), "met" if ok else "not met"])
    o = CN["OLID N=250"]["tree-flat"]
    for m in ("nll", "ece"):
        r = paired_t(o[m]["diffs"])
        rows.append(["OLID N = 250, seeds 1-2 (round B stopped)", m.upper(), frac(r["losses"], r["n"]), f"{r['mean']:+.4f}", PV(r["p"]), "not testable (2 seeds)"])
    add_table("r3_calib", "Round 3: the timestamped calibration prediction (Tree has lower NLL and ECE than Flat on at least 4 of 5 seeds)",
              ["Setting", "metric", "seeds Tree lower", "Tree - Flat", "p", "status"], rows, notes=
              ["NLL of the gold option and ECE with 15 equal-width bins on the top-class probability, as in r3/scripts/calib_all.py.",
               "Chinese N = 1,600 seed 1 was seen before the prediction was registered and is excluded, as the prediction states; seed 2 is the re-run after an invalid first attempt.",
               "On Chinese N = 1,600 the prediction fails in the opposite direction: Tree has the higher NLL and ECE on every tested seed."])
    NUM["r3_calib"] = cal
    # ---- OLID round B (stopped)
    O = load_json(f"{ART}/r3_olid/olid_scores.json")
    rows = []
    for arm in ("flat", "rebal", "tree"):
        for s in (1, 2):
            x = O["runs"][f"{arm}_n250_s{s}"]
            rows.append([f"{arm} seed {s}", f"{x['macro_f1']:.2f}", f"{x['macro_prauc_off4']:.2f}", f"{x['rare_f1']:.2f}", f"{x['acc']:.2f}"])
    add_table("r3_olid", "Round 3: OLID three-level tree versus flat, 250 training rows (round B, stopped by the experimenter after 2 of 5 seeds)",
              ["Run", "Macro-F1", "Macro PR-AUC (offensive types)", "rare-class F1", "accuracy"], rows, notes=
              ["Deviation from the plan: the stop rule of addendum 1 (stop if Flat's Macro-F1 at N = 250 is still below 35 after the first 6 runs) did NOT trigger, "
               "because Flat's mean was just above 35. OLID was stopped anyway, by the experimenter, because the three arms were within 1-2 points, finishing would have "
               "taken about 7 more GPU hours and the GPU was needed for the Chinese runs. No test is reported for 2 seeds.",
               "Round A (6 undertrained runs, Macro-F1 22-23, all arms near the majority-class baseline) is described in addendum 1 and is not shipped."])
    NUM["r3_olid"] = O["runs"]
    return out


# =============================================================================
# main
# =============================================================================
ORDER = ["summary", "prereg_verdicts", "multiplicity", "legal20_primary", "legal20_tests", "legal20_v4_3subsets", "legal20_seeds", "legal20_variance", "legal20_secondary",
         "legal20_mcnemar", "legal20_spec_curve", "legal_gates", "legal_stage1_mix", "legal100_primary", "legal100_secondary",
         "legal100_seed42_diag", "legal20_tree4_diag", "legal_runs_full", "clinc_closed_runs", "clinc_closed_tests", "clinc_closed_rerun",
         "clinc_mcnemar", "clinc_gates", "clinc_open_runs", "clinc_open_tests", "clinc_closed_v4_tests", "static12", "static12_boot", "static12_runs",
         "debug19", "debug_gates", "timing", "runs_incomplete", "timeline", "zh_case", "zh_spec_curve", "zh_checkpoints", "zh_composition",
         "r3_nodes_prereg", "r3_nodes_secondary", "r3_nodes_cells", "r3_zh", "r3_calib", "r3_olid", "run_ledger"]


def render(B, seed):
    by = {t.name: t for t in TABLES}
    assert set(by) <= set(ORDER), sorted(set(by) - set(ORDER))
    files = OrderedDict()
    head = ["# All tables", "",
            "Generated by `python scripts/make_all_tables.py` from the files listed in `tables/INPUT_SHA256.txt`.",
            f"Item-level bootstrap: {B:,} paired resamples, seed {seed}. Percentages are in %, differences in percentage points (pp).",
            f"Self-check: {XCHECK['fields']:,} values in {XCHECK['files']} per-run result files written on the training machine were re-derived "
            f"from the prediction files (largest absolute difference {XCHECK['max_abs_diff']:.1e}).", ""]
    allmd = list(head)
    for name in ORDER:
        if name not in by:
            continue
        t = by[name]
        files[f"{name}.md"] = t.to_md()
        if t.tex_out:
            files[f"{name}.tex"] = t.to_tex()
            if t.notes:
                files[f"{name}_notes.tex"] = t.to_tex_notes()
        allmd.append(t.to_md())
    files["ALL_TABLES.md"] = "\n".join(allmd)
    NUM["meta"] = {"n_boot": B, "seed": seed, "crosscheck": XCHECK, "tables": [n for n in ORDER if n in by]}
    files["numbers.json"] = json.dumps(jsonable(NUM), indent=1, sort_keys=False) + "\n"
    files["INPUT_SHA256.txt"] = "".join(f"{h}  {p}\n" for p, h in sorted(INPUTS.items()))
    return files


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="tables", help="output directory relative to the repository root")
    ap.add_argument("--n_boot", type=int, default=N_BOOT)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--check", action="store_true", help="recompute and fail if any file in the output directory would change")
    args = ap.parse_args()
    B = args.n_boot
    print(f"[1/7] legal UNFAIR-ToS ... (bootstrap B={B})", flush=True)
    legal = build_legal(B, args.seed)
    print("[2/7] CLINC150 ...", flush=True)
    clinc = build_clinc(B, args.seed)
    print("[3/7] DebugBench ...", flush=True)
    debug = build_debug(B, args.seed)
    print("[4/7] training logs ...", flush=True)
    build_logs()
    print("[5/7] Chinese case-study aggregates ...", flush=True)
    if build_zh() is None:
        print("      artifacts/zh_case/zh_case_summary.json not found: Chinese tables skipped", flush=True)
    print("[6/7] pre-registered verdicts ...", flush=True)
    build_verdicts(legal, clinc)
    build_summary(legal, clinc, debug)
    print("[7/7] Round 3: node-level adapter allocation and the R3 tree-vs-flat runs ...", flush=True)
    if build_r3() is None:
        print("      artifacts/r3_nodes not found: Round-3 tables skipped", flush=True)
    shipped = set()
    for d, _, fs in os.walk(os.path.join(ROOT, ART)):
        for f in fs:
            shipped.add(os.path.relpath(os.path.join(d, f), ROOT).replace(os.sep, "/"))
    unused = sorted(shipped - set(INPUTS) - {ART + "/README.md"})     # the README is documentation, not an input
    if unused:
        raise SystemExit("artifact files that no table reads (remove them or use them): " + ", ".join(unused))
    files = render(B, args.seed)
    out = os.path.join(ROOT, args.out)
    if args.check:
        bad = []
        for fn, body in files.items():
            p = os.path.join(out, fn)
            if not os.path.exists(p) or open(p, "rb").read() != body.encode("utf-8"):
                bad.append(fn)
        stale = sorted(set(f for f in os.listdir(out) if f.endswith((".md", ".tex", ".json", ".txt"))) - set(files)) if os.path.isdir(out) else []
        if bad or stale:
            print("CHECK FAILED. differing files:", bad, "unexpected files:", stale)
            sys.exit(1)
        print(f"CHECK OK: {len(files)} files in {args.out}/ are up to date.")
        return
    os.makedirs(out, exist_ok=True)
    for fn, body in files.items():
        assert all(ord(ch) < 128 for ch in body), fn
        with open(os.path.join(out, fn), "wb") as f:
            f.write(body.encode("utf-8"))
    print(f"wrote {len(files)} files to {args.out}/ ; self-check: {XCHECK['fields']} values in {XCHECK['files']} result files, "
          f"max abs diff {XCHECK['max_abs_diff']:.1e}; inputs read: {len(INPUTS)}")


if __name__ == "__main__":
    main()
