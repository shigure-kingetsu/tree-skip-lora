# -*- coding: utf-8 -*-
"""Selective prediction: auto-accept the most confident answers, send the rest to a human.
For each run: error rate among the auto-accepted items at coverage 50/70/80/90%, and AURC (area under the
risk-coverage curve, lower is better). Ties in confidence are broken by item order (stable sort)."""
import json, os, sys
sys.path.insert(0, sys.argv[2])
from make_all_tables import paired_t
A = sys.argv[1]
LET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
def load(p): return [json.loads(l) for l in open(p, encoding="utf-8")]
def rc(rows):
    pts = []
    for r in rows:
        p = r["probs"]; top = max(range(len(p)), key=lambda i: p[i])
        g = set(r.get("valid_answers") or [r["answer"]])
        pts.append((-p[top], LET[top] not in g))
    pts.sort(key=lambda x: x[0])
    n = len(pts); cum = 0; risks = []
    for i, (_, wrong) in enumerate(pts, 1):
        cum += wrong; risks.append(cum / i)
    at = {c: risks[max(0, int(round(c * n)) - 1)] for c in (0.5, 0.7, 0.8, 0.9, 1.0)}
    return {"aurc": sum(risks) / n, **{f"risk@{int(c * 100)}": v for c, v in at.items()}}
SETS = {
    "legal 20% (5 subsets)": [("legal_rework/preds", "20_s0"), ("legal_rework/preds", "20_s1"), ("legal_rework/preds", "20_s2"), ("rework_r2/legal/preds", "20_s3"), ("rework_r2/legal/preds", "20_s4")],
    "legal 100% (3 seeds)": [("legal_rework/preds", "100_seed42"), ("rework_r2/legal/preds", "100_seed43"), ("rework_r2/legal/preds", "100_seed44")],
}
out = {}
for name, units in SETS.items():
    F = [rc(load(os.path.join(A, d, f"flat{u}-test.jsonl"))) for d, u in units]
    T = [rc(load(os.path.join(A, d, f"skip{u}-test.jsonl"))) for d, u in units]
    print(f"\n#### {name}")
    for m in ("aurc", "risk@50", "risk@70", "risk@80", "risk@90", "risk@100"):
        d = [t[m] - f[m] for t, f in zip(T, F)]; r = paired_t(d)
        print(f"  {m:9s} flat {[round(x[m] * 100, 2) for x in F]} tree {[round(x[m] * 100, 2) for x in T]} (% errors) | tree lower in {sum(x < 0 for x in d)}/{len(d)}, mean {100 * sum(d) / len(d):+.2f} pp, p={r['p']:.4f}")
        out.setdefault(name, {})[m] = {"flat": [x[m] for x in F], "tree": [x[m] for x in T]}
for name, stems in (("DebugBench Static-12 (3 seeds)", [("debug_static12/preds", "flat12_seed%d" % s, "skip12_seed%d" % s) for s in (42, 43, 44)]),):
    F = [rc(load(os.path.join(A, d, f + "-test.jsonl"))) for d, f, t in stems]
    T = [rc(load(os.path.join(A, d, t + "-test.jsonl"))) for d, f, t in stems]
    print(f"\n#### {name}")
    for m in ("aurc", "risk@50", "risk@70", "risk@80", "risk@90", "risk@100"):
        d = [t[m] - f[m] for t, f in zip(T, F)]; r = paired_t(d)
        print(f"  {m:9s} flat {[round(x[m] * 100, 2) for x in F]} tree {[round(x[m] * 100, 2) for x in T]} | tree lower in {sum(x < 0 for x in d)}/{len(d)}, mean {100 * sum(d) / len(d):+.2f} pp, p={r['p']:.4f}")
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "selective.json"), "w"), indent=1)
