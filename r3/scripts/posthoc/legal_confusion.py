# -*- coding: utf-8 -*-
"""Legal UNFAIR-ToS: where do the errors go? On clauses with exactly one unfair label, take the top unfair class
(argmax over the 8 unfair letters) and count: correct / wrong but same tree group (sibling) / wrong group.
Also the probability mass each arm puts on the siblings of the gold class (lower = sharper within-group)."""
import json, os, sys
import numpy as np
sys.path.insert(0, sys.argv[2])
from make_all_tables import paired_t
A = sys.argv[1]
GROUP = {5: "K1", 6: "K1", 7: "K1", 1: "K2", 2: "K2", 3: "K2", 0: "K3", 4: "K3"}
def load(p): return [json.loads(l) for l in open(p, encoding="utf-8")]
units = [("legal_rework/preds", u) for u in ("20_s0", "20_s1", "20_s2")] + [("rework_r2/legal/preds", u) for u in ("20_s3", "20_s4")]
res = {"flat": [], "tree": [], "rebal": []}
for d, u in units:
    for arm, pre in (("flat", "flat"), ("tree", "skip"), ("rebal", "rebal")):
        p = os.path.join(A, d, f"{pre}{u}-test.jsonl")
        if not os.path.exists(p): p = os.path.join(A, "rework_r2/legal/preds", f"{pre}{u}-test.jsonl")
        ok = sib = other = 0; sibmass = []; n = 0
        for r in load(p):
            if len(r["labels"]) != 1: continue
            g = r["labels"][0]; pu = np.array(r["probs"][1:]); top = int(pu.argmax()); n += 1
            if top == g: ok += 1
            elif GROUP[top] == GROUP[g]: sib += 1
            else: other += 1
            sibs = [c for c in range(8) if GROUP[c] == GROUP[g] and c != g]
            sibmass.append(pu[sibs].sum() / max(pu.sum(), 1e-9))
        res[arm].append({"n": n, "ok": ok, "sib": sib, "other": other, "sibmass": float(np.mean(sibmass))})
print("single-label unfair test clauses per subset:", [x["n"] for x in res["flat"]])
for k in ("ok", "sib", "other", "sibmass"):
    line = f"{k:8s} " + "  ".join(f"{arm} {[round(x[k], 3) if k == 'sibmass' else x[k] for x in res[arm]]}" for arm in ("flat", "rebal", "tree"))
    for a, b in (("tree", "flat"), ("tree", "rebal")):
        dd = [t[k] - f[k] for t, f in zip(res[a], res[b])]; r = paired_t(dd)
        line += f" | {a}-{b} mean {np.mean(dd):+.3f} p={r['p']:.4f}" if r["p"] is not None else ""
    print(line)
json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "legal_confusion.json"), "w"), indent=1)
