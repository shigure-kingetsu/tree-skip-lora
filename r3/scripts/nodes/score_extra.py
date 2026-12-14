# -*- coding: utf-8 -*-
"""Score the para-node and merge runs (Qwen). usage: python score_extra.py <nodes_dir> <repo_scripts_dir> "<seeds>"
old3 = the three old nodes other than the para node (the para node itself is excluded because training its paraphrase helps it)."""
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
    T = lambda a: load(f"{ND}/preds/seed{s}/{a}.jsonl"); Q = lambda a: load(f"{ND}/preds_para/seed{s}/{a}.jsonl")
    A = T("A"); qa = Q("A")
    om = lambda m, ns: sum(m[n]["acc"] for n in ns) / len(ns)
    def drop(a, ns):
        m = T(a); return None if m is None else om(A, ns) - om(m, ns)
    print(f"seed{s} new={new} para={pp}  A old4 {om(A, old4):.1f} old3 {om(A, old3):.1f}  A on para-wording: acc {qa['para:' + pp]['acc']:.1f} auc {qa['para:' + pp]['auc']:.1f}")
    for a in ["SH_compat_40", "SH_compat_150", "SHR_compat_40", "SHR_compat_150", "SHR_olid_40", "SHR_olid_150", "SH_olid_150", "SH_para_40", "SH_para_150", "SHR_para_150", "MG_compat_40", "MG_compat_150", "MG_olid_40", "MG_olid_150", "MG_para_40", "MG_para_150"]:
        d3, d4 = drop(a, old3), drop(a, old4)
        if d3 is None: continue
        V[f"drop3:{a}"][s] = d3; V[f"drop4:{a}"][s] = d4
    for a in ["SH_para_40", "SH_para_150", "SEP_para_40", "SEP_para_150", "SHR_para_150", "MG_para_40", "MG_para_150"]:
        m = Q(a)
        if m: V[f"paraAUC:{a}"][s] = m["para:" + pp]["auc"]; V[f"paraACC:{a}"][s] = m["para:" + pp]["acc"]
    for c, node in (("compat", new), ("olid", "olid")):
        for b in (40, 150):
            for st in ("MG", "SEP", "SHR", "SH"):
                m = T(f"{st}_{c}_{b}")
                if m: V[f"newAUC:{st}_{c}_{b}"][s] = m[node]["auc"]
print("\n=== per-metric (seeds " + " ".join(map(str, SEEDS)) + ")")
for k in sorted(V):
    v = V[k]; print(f"  {k:28s} " + " ".join(f"{v[s]:6.1f}" for s in sorted(v)) + f"   mean {sum(v.values()) / len(v):6.2f}")
def cmp(x, y, label):
    a, b = V.get(x, {}), V.get(y, {}); ss = sorted(set(a) & set(b))
    if len(ss) < 2: return
    d = [a[s] - (b[s] if isinstance(b, dict) else 0) for s in ss]; t = paired_t(d); p = float("nan") if t["p"] is None else t["p"]
    n = len(d); m = sum(d) / n; sd = math.sqrt(sum((z - m) ** 2 for z in d) / (n - 1)) if n > 1 else float("nan")
    print(f"  {label:58s} diffs {[round(z, 1) for z in d]} mean {m:+.2f} sd {sd:.2f} pos {sum(z > 0 for z in d)}/{n} p={p:.4g}")
Z = defaultdict(dict)
for s in SEEDS: Z["zero"][s] = 0.0
V.update(Z)
print("\n=== contrasts")
cmp("drop3:SH_compat_150", "drop3:SH_para_150", "H5 old3 drop, no replay: conflicting(compat) - para @150")
cmp("drop3:SH_compat_40", "drop3:SH_para_40", "    same @40")
cmp("drop3:SH_para_150", "zero", "    para no-replay old3 drop vs 0 @150")
cmp("drop3:SHR_compat_150", "drop3:SH_para_150", "    compat+replay drop - para no-replay drop @150")
cmp("paraAUC:SH_para_40", "paraAUC:SEP_para_40", "H6 para node AUC fork(SH) - fresh(SEP) @40")
cmp("paraAUC:SH_para_150", "paraAUC:SEP_para_150", "    same @150")
for c in ("compat", "olid"):
    for b in (40, 150):
        cmp(f"drop4:MG_{c}_{b}", "zero", f"H7 merge(A+SEP) old4 drop vs 0 [{c} {b}]")
        cmp(f"drop4:MG_{c}_{b}", f"drop4:SHR_{c}_{b}", f"    merge old4 drop - shared+replay old4 drop [{c} {b}]")
        cmp(f"newAUC:MG_{c}_{b}", f"newAUC:SEP_{c}_{b}", f"    merge new-node AUC - SEP [{c} {b}]")
        cmp(f"newAUC:MG_{c}_{b}", f"newAUC:SHR_{c}_{b}", f"    merge new-node AUC - shared+replay [{c} {b}]")
    cmp(f"drop4:MG_{c}_150", f"drop4:MG_{c}_40", f"    merge old4 drop 150 - 40 [{c}]")
cmp("drop4:MG_compat_150", "drop4:MG_olid_150", "H8 merge old4 drop compat - olid @150")
cmp("drop3:MG_para_150", "zero", "    merge para old3 drop vs 0 @150")
cmp("paraAUC:MG_para_150", "paraAUC:SEP_para_150", "    merge para AUC - SEP @150")
