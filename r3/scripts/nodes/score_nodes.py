# -*- coding: utf-8 -*-
"""Score the adapter-allocation runs. usage: python score_nodes.py <preds_dir> <data_dir> <repo_scripts_dir>"""
import glob, json, os, sys
from collections import defaultdict
sys.path.insert(0, sys.argv[3])
from make_all_tables import paired_t
PD, DD = sys.argv[1], sys.argv[2]
def auc(pos, neg):
    if not pos or not neg: return float("nan")
    s = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg]); r = 0.0; i = 0; rank = {}
    while i < len(s):
        j = i
        while j < len(s) and s[j][0] == s[i][0]: j += 1
        for k in range(i, j): rank[k] = (i + j + 1) / 2
        i = j
    return (sum(rank[k] for k in range(len(s)) if s[k][1]) - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
def load(p):
    by = defaultdict(list)
    for l in open(p):
        o = json.loads(l); by[o["id"].split("|")[0]].append(o)
    return {n: {"acc": 100 * sum(o["pred"] == o["gold"] for o in v) / len(v),
                "auc": 100 * auc([o["probs"][0] for o in v if o["gold"] == 0], [o["probs"][0] for o in v if o["gold"] == 1])} for n, v in by.items()}
R = {}  # (seed) -> adapter -> node -> metrics
for d in sorted(glob.glob(os.path.join(PD, "seed*"))):
    s = int(os.path.basename(d)[4:]); R[s] = {os.path.basename(p)[:-6]: load(p) for p in glob.glob(d + "/*.jsonl")}
NEW = {s: open(f"{DD}/seed{s}/new_node.txt").read().strip() for s in R}
PH = ["determiner_noun_agreement", "subject_verb_agreement", "argument_structure", "filler_gap_dependency", "island_effects"]
def old_mean(m, s, k="acc"): return sum(m[n][k] for n in PH if n != NEW[s]) / 4
rows = defaultdict(dict)   # metric name -> seed -> value
for s, ad in sorted(R.items()):
    if "A" not in ad: continue
    a = ad["A"]; print(f"seed{s} new={NEW[s]}  A: old acc {old_mean(a, s):.1f}  new-node(untrained) acc {a[NEW[s]]['acc']:.1f} auc {a[NEW[s]]['auc']:.1f}  olid(untrained) acc {a['olid']['acc']:.1f} auc {a['olid']['auc']:.1f}")
    for b in (40, 150):
        for c in ("compat", "olid"):
            node = NEW[s] if c == "compat" else "olid"
            for st in ("SHR", "SH", "SEP"):
                k = f"{st}_{c}_{b}"
                if k not in ad: continue
                m = ad[k]; old = old_mean(m, s) if st != "SEP" else old_mean(a, s)
                rows[f"{c}_{b}_{st}_new_auc"][s] = m[node]["auc"]; rows[f"{c}_{b}_{st}_new_acc"][s] = m[node]["acc"]
                rows[f"{c}_{b}_{st}_old_drop"][s] = old_mean(a, s) - (old_mean(m, s) if st != "SEP" else old_mean(a, s))
                print(f"   {k:16s} new-node acc {m[node]['acc']:5.1f} auc {m[node]['auc']:5.1f} | old acc on this adapter {old_mean(m, s):5.1f} (drop {old_mean(a, s) - old_mean(m, s):+5.1f})")
print("\n=== means over seeds (and paired comparisons)")
for k in sorted(rows):
    v = rows[k]; print(f"  {k:28s} " + " ".join(f"{v[s]:6.1f}" for s in sorted(v)) + f"   mean {sum(v.values()) / len(v):6.2f}")
def cmp(x, y, label):
    a, b = rows.get(x, {}), rows.get(y, {}); ss = sorted(set(a) & set(b))
    if len(ss) < 2: return
    d = [a[s] - b[s] for s in ss]; p = paired_t(d)["p"]; p = float("nan") if p is None else p
    print(f"  {label:60s} diffs {[round(z, 1) for z in d]} mean {sum(d) / len(d):+.2f} pos {sum(z > 0 for z in d)}/{len(d)} p={p:.4f}")
print("\n=== key contrasts")
for b in (40, 150):
    for c in ("compat", "olid"):
        cmp(f"{c}_{b}_SH_new_auc", f"{c}_{b}_SEP_new_auc", f"[{c} {b}] new-node AUC: fork(SH) - fresh(SEP)")
        cmp(f"{c}_{b}_SHR_new_auc", f"{c}_{b}_SEP_new_auc", f"[{c} {b}] new-node AUC: shared+replay - fresh")
        cmp(f"{c}_{b}_SHR_old_drop", f"{c}_{b}_SEP_old_drop", f"[{c} {b}] old-node drop: shared+replay - separate(0)")
        cmp(f"{c}_{b}_SH_old_drop", f"{c}_{b}_SEP_old_drop", f"[{c} {b}] old-node drop: shared no-replay - separate(0)")
    cmp(f"olid_{b}_SHR_old_drop", f"compat_{b}_SHR_old_drop", f"[{b}] interference: old drop (olid) - old drop (compat), shared+replay")
    cmp(f"olid_{b}_SH_old_drop", f"compat_{b}_SH_old_drop", f"[{b}] interference: old drop (olid) - old drop (compat), no replay")
