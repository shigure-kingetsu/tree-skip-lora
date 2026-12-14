# -*- coding: utf-8 -*-
"""Calibration of Tree vs Flat on every benchmark whose predictions carry probabilities.
Per run: NLL of the gold answer, Brier score, ECE (15 bins, top-class), share of errors made with p >= 0.9.
Paired over runs: Tree - Flat (and Tree - RebalFlat where it exists), with the run-level paired t-test."""
import json, math, os, sys, glob
sys.path.insert(0, sys.argv[2])
from make_all_tables import paired_t
A = sys.argv[1]
LET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
def load(p): return [json.loads(l) for l in open(p, encoding="utf-8")]
def gold_set(r):
    return set(r.get("valid_answers") or [r["answer"]])
def calib(rows):
    nll = br = 0.0; bins = [[0, 0.0, 0.0] for _ in range(15)]; wrong = wconf = 0
    for r in rows:
        p = r["probs"]; s = sum(p); p = [x / s for x in p]
        g = gold_set(r); gi = [LET.index(x) for x in g]
        pg = sum(p[i] for i in gi); nll += -math.log(max(pg, 1e-9))
        br += sum((p[i] - (1.0 if i in gi else 0.0)) ** 2 for i in range(len(p)))
        top = max(range(len(p)), key=lambda i: p[i]); ok = LET[top] in g
        b = min(14, int(p[top] * 15)); bins[b][0] += 1; bins[b][1] += p[top]; bins[b][2] += ok
        if not ok:
            wrong += 1; wconf += p[top] >= 0.9
    n = len(rows)
    ece = sum(abs(c - a) for k, c, a in bins if k) / n
    return {"nll": nll / n, "brier": br / n, "ece": ece, "overconf_wrong": wconf / max(1, wrong), "acc": 1 - wrong / n}
SETS = {
    "legal 20% (5 subsets)": [("rework_r2/legal/preds" if u in ("s3", "s4") else "legal_rework/preds", "flat20_%s" % u, "skip20_%s" % u, "rebal20_%s" % u) for u in ("s0", "s1", "s2", "s3", "s4")],
    "legal 20% s0 seeds": [("rework_r2/legal/preds", "flat20_s0_%s" % u, "skip20_s0_%s" % u, "rebal20_s0_%s" % u) for u in ("sd142", "sd242")],
    "legal 100% (3 seeds)": [("legal_rework/preds", "flat100_seed42", "skip100_seed42", "rebal100_seed42")] + [("rework_r2/legal/preds", "flat100_%s" % u, "skip100_%s" % u, None) for u in ("seed43", "seed44")],
    "DebugBench Static-12 (3 seeds)": [("debug_static12/preds", "flat12_%s" % u, "skip12_%s" % u, None) for u in ("seed42", "seed43", "seed44")],
    "DebugBench 19-class (1 run)": [("debug_rework_v1/preds", "flat25_s0", "skip25_s0", None)],
}
def find(d, stem, split):
    for dd in (d, "rework_r2/legal/preds", "legal_rework/preds"):
        p = os.path.join(A, dd, f"{stem}-{split}.jsonl")
        if os.path.exists(p): return p
    return None
out = {}
for name, units in SETS.items():
    R = {"flat": [], "tree": [], "rebal": []}
    for d, f, t, rb in units:
        for arm, stem in (("flat", f), ("tree", t), ("rebal", rb)):
            p = find(d, stem, "test") if stem else None
            R[arm].append(calib(load(p)) if p else None)
    print(f"\n#### {name}")
    for m in ("nll", "brier", "ece", "overconf_wrong", "acc"):
        line = f"  {m:15s} flat {[round(x[m], 4) for x in R['flat']]}  tree {[round(x[m], 4) for x in R['tree']]}"
        d = [t[m] - f[m] for t, f in zip(R["tree"], R["flat"])]
        line += f"  tree-flat mean {sum(d) / len(d):+.4f} lower in {sum(x < 0 for x in d)}/{len(d)}"
        if len(d) >= 2:
            r = paired_t(d); line += f" p={r['p']:.4f}" if r["p"] is not None else ""
        rb = [(t[m] - b[m]) for t, b in zip(R["tree"], R["rebal"]) if b]
        if rb:
            line += f" | tree-rebal lower in {sum(x < 0 for x in rb)}/{len(rb)}"
            if len(rb) >= 2:
                r = paired_t(rb); line += f" p={r['p']:.4f}" if r["p"] is not None else ""
        print(line)
        out.setdefault(name, {})[m] = {"flat": [x[m] for x in R["flat"]], "tree": [x[m] for x in R["tree"]], "rebal": [x[m] if x else None for x in R["rebal"]]}
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "calib_all.json"), "w"), indent=1)
