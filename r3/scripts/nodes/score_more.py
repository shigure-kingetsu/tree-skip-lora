# -*- coding: utf-8 -*-
"""Score PLAN_MORE (Qwen). usage: python score_more.py <nodes_dir> <repo_scripts_dir> "<seeds>"
Reuses the 400-row cells of the main / extra runs (preds/, preds_para/) as the n400 / clean references."""
import json, math, os, sys
from collections import defaultdict
sys.path.insert(0, sys.argv[2])
from make_all_tables import paired_t
ND, SEEDS = sys.argv[1], [int(x) for x in sys.argv[3].split()]
PH = ["determiner_noun_agreement", "subject_verb_agreement", "argument_structure", "filler_gap_dependency", "island_effects"]
def auc(pos, neg):
    s = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg]); rank = {}; i = 0
    while i < len(s):
        j = i
        while j < len(s) and s[j][0] == s[i][0]: j += 1
        for k in range(i, j): rank[k] = (i + j + 1) / 2
        i = j
    return (sum(rank[k] for k in range(len(s)) if s[k][1]) - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
def load(p):
    if not os.path.exists(p): return None
    by = defaultdict(list)
    for l in open(p):
        o = json.loads(l); by[o["id"].split("|")[0]].append(o)
    return {n: {"acc": 100 * sum(o["pred"] == o["gold"] for o in v) / len(v),
                "auc": 100 * auc([o["probs"][0] for o in v if o["gold"] == 0], [o["probs"][0] for o in v if o["gold"] == 1])} for n, v in by.items()}
V = defaultdict(dict)
for s in SEEDS:
    new = open(f"{ND}/data/seed{s}/new_node.txt").read().strip(); pp = open(f"{ND}/data/seed{s}/para_node.txt").read().strip()
    old4 = [p for p in PH if p != new]; old3 = [p for p in old4 if p != pp]
    def T(a):
        m = load(f"{ND}/preds_more/seed{s}/{a}.jsonl")
        return m if m is not None else load(f"{ND}/preds/seed{s}/{a}.jsonl")
    def Q(a):
        m = load(f"{ND}/preds_more_para/seed{s}/{a}.jsonl")
        return m if m is not None else load(f"{ND}/preds_para/seed{s}/{a}.jsonl")
    A = T("A"); om = lambda m, ns: sum(m[n]["acc"] for n in ns) / len(ns)
    # data amount (n400 = the 150-step cells of the main run)
    for c, node, cells in (("compat", new, {"n25": "compat_n25", "n100": "compat_n100", "n400": "compat_150"}),
                           ("olid", "olid", {"n25": "olid_n25", "n400": "olid_150"})):
        for n, cell in cells.items():
            for st in ("SH", "SEP"):
                m = T(f"{st}_{cell}")
                if m: V[f"newAUC:{st}_{c}_{n}"][s] = m[node]["auc"]
    # bad labels on the para node
    for a in ("SHR_para_150", "SHR_parabad_150", "SEP_para_150", "SEP_parabad_150"):
        m = T(a)
        if m and a.startswith("SHR"):
            V[f"matchACC:{a}"][s] = m[pp]["acc"]                      # the OLD node with the same phenomenon (old wording, clean data)
            V[f"drop3:{a}"][s] = om(A, old3) - om(m, old3)            # the three unrelated old nodes
        q = Q(a)
        if q: V[f"paraACC:{a}"][s] = q["para:" + pp]["acc"]
    V["matchACC:A"][s] = A[pp]["acc"]
    # replay amount
    for a in ("SHR_compat_150", "SHR_compat_r50_150", "SH_compat_150"):
        m = T(a)
        if m: V[f"drop4:{a}"][s] = om(A, old4) - om(m, old4)
    print(f"seed{s} new={new} para={pp}  A old4 {om(A, old4):.1f}  A on matched old node {A[pp]['acc']:.1f}")
print("\n=== per-metric (seeds " + " ".join(map(str, SEEDS)) + ")")
for k in sorted(V):
    v = V[k]; print(f"  {k:30s} " + " ".join(f"{v[s]:6.1f}" for s in sorted(v)) + f"   mean {sum(v.values()) / len(v):6.2f}")
def diff(x, y, sub=None):
    a, b = V.get(x, {}), V.get(y, {}); ss = sorted(set(a) & set(b))
    d = {s: a[s] - b[s] for s in ss}
    if sub: d = {s: d[s] - sub[s] for s in d if s in sub}
    return d
def show(d, label):
    ss = sorted(d)
    if len(ss) < 2: return
    z = [d[s] for s in ss]; t = paired_t(z); p = float("nan") if t["p"] is None else t["p"]
    n = len(z); m = sum(z) / n; sd = math.sqrt(sum((x - m) ** 2 for x in z) / (n - 1))
    print(f"  {label:62s} diffs {[round(x, 1) for x in z]} mean {m:+.2f} sd {sd:.2f} pos {sum(x > 0 for x in z)}/{n} p={p:.4g}")
print("\n=== contrasts")
h10 = diff("newAUC:SH_compat_n25", "newAUC:SEP_compat_n25"); show(h10, "H10 new AUC fork - fresh, similar node, 25 rows")
show(diff("newAUC:SH_compat_n25", "newAUC:SEP_compat_n25", diff("newAUC:SH_olid_n25", "newAUC:SEP_olid_n25")), "H11 [fork - fresh]@25 similar minus different-logic")
show(diff("matchACC:SHR_para_150", "matchACC:SHR_parabad_150"), "H12 shared+replay: matched clean old node acc, clean - bad para")
show(diff("drop4:SHR_compat_r50_150", "drop4:SHR_compat_150"), "H13 old4 drop replay 50 - replay 400")
print("  -- secondary")
show(diff("newAUC:SH_compat_n100", "newAUC:SEP_compat_n100"), "fork - fresh, similar, 100 rows")
show(diff("newAUC:SH_compat_n400", "newAUC:SEP_compat_n400"), "fork - fresh, similar, 400 rows")
show(diff("newAUC:SH_olid_n25", "newAUC:SEP_olid_n25"), "fork - fresh, different-logic, 25 rows")
show(diff("newAUC:SH_compat_n25", "newAUC:SEP_compat_n100"), "fork@25 - fresh@100, similar")
show(diff("newAUC:SH_compat_n25", "newAUC:SEP_compat_n400"), "fork@25 - fresh@400, similar")
show(diff("drop3:SHR_parabad_150", "drop3:SHR_para_150"), "shared+replay: 3 unrelated old nodes drop, bad - clean")
show(diff("paraACC:SEP_para_150", "paraACC:SEP_parabad_150"), "separate: para acc clean - bad (error visible at the bad node)")
show(diff("paraACC:SHR_para_150", "paraACC:SHR_parabad_150"), "shared: para acc clean - bad")
show(diff("drop4:SHR_compat_r50_150", "drop4:SH_compat_150"), "old4 drop replay 50 - no replay")
