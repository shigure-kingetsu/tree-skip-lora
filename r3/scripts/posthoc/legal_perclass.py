# -*- coding: utf-8 -*-
"""Legal UNFAIR-ToS: per-class tie-safe AP, Tree - Flat and Tree - RebalFlat, against how rare the class is.
Class frequency is taken from the test split (same distribution as training). Letters B..I = unfair classes 0..7."""
import json, os, sys
import numpy as np
A = sys.argv[1]
def ap(y, s):
    o = np.argsort(-s, kind="stable"); ys = y[o].astype(float); ss = s[o]
    ends = np.r_[np.nonzero(np.diff(ss) != 0)[0], len(ss) - 1]; ctp = np.cumsum(ys)[ends]
    return float(np.cumsum(np.diff(np.r_[0.0, ctp]) / ys.sum() * ctp / (ends + 1.0))[-1])
def load(p): return [json.loads(l) for l in open(p, encoding="utf-8")]
units = [("legal_rework/preds", u) for u in ("20_s0", "20_s1", "20_s2")] + [("rework_r2/legal/preds", u) for u in ("20_s3", "20_s4")]
NAMES = ["limitation of liability", "unilateral termination", "unilateral change", "content removal", "contract by using", "choice of law", "jurisdiction", "arbitration"]
per = {k: [] for k in ("tree-flat", "tree-rebal", "rebal-flat")}
npos = None
for d, u in units:
    R = {}
    for arm, pre in (("flat", "flat"), ("tree", "skip"), ("rebal", "rebal")):
        p = os.path.join(A, d, f"{pre}{u}-test.jsonl")
        if not os.path.exists(p): p = os.path.join(A, "rework_r2/legal/preds", f"{pre}{u}-test.jsonl")
        rows = load(p)
        P = np.array([r["probs"] for r in rows]); Y = np.array([[c in r["labels"] for c in range(8)] for r in rows])
        R[arm] = [ap(Y[:, c], P[:, c + 1]) for c in range(8)]
        npos = Y.sum(0)
    for k in per:
        a, b = k.split("-"); per[k].append([R[a][c] - R[b][c] for c in range(8)])
order = np.argsort(npos)
print(f"{'class':26s} {'test pos':>8s} | {'Tree-Flat AP (pp), 5 subsets':>40s} | wins | {'Tree-Rebal':>10s} wins")
rows_out = []
for c in order:
    tf = [100 * x[c] for x in per["tree-flat"]]; tr = [100 * x[c] for x in per["tree-rebal"]]
    print(f"{NAMES[c]:26s} {int(npos[c]):8d} | {' '.join(f'{v:+6.1f}' for v in tf):>40s} | {sum(v > 0 for v in tf)}/5 | {np.mean(tr):+6.2f} {sum(v > 0 for v in tr)}/5")
    rows_out.append({"class": NAMES[c], "test_pos": int(npos[c]), "tree_flat": tf, "tree_rebal": tr})
m_tf = np.array([np.mean([100 * x[c] for x in per["tree-flat"]]) for c in range(8)])
m_tr = np.array([np.mean([100 * x[c] for x in per["tree-rebal"]]) for c in range(8)])
from math import log
lf = np.log(npos.astype(float))
def spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b)); return float(np.corrcoef(ra, rb)[0, 1])
print(f"\nSpearman(class frequency, mean Tree-Flat gain) = {spearman(npos, m_tf):+.2f};  (frequency, Tree-Rebal gain) = {spearman(npos, m_tr):+.2f}")
rare = order[:4]; common = order[4:]
print(f"4 rarest classes: mean Tree-Flat {m_tf[rare].mean():+.2f} pp, Tree-Rebal {m_tr[rare].mean():+.2f} pp;  4 most frequent: Tree-Flat {m_tf[common].mean():+.2f} pp, Tree-Rebal {m_tr[common].mean():+.2f} pp")
json.dump(rows_out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "legal_perclass.json"), "w"), indent=1)
