# -*- coding: utf-8 -*-
"""Score the OLID runs. usage: python score_olid.py <preds_dir> <repo_scripts_dir>"""
import glob, json, os, re, sys
import numpy as np
PD, SCR = sys.argv[1], sys.argv[2]
sys.path.insert(0, SCR)
from make_all_tables import paired_t
def ap(y, s):
    o = np.argsort(-s, kind="stable"); ys = y[o].astype(float); ss = s[o]
    ends = np.r_[np.nonzero(np.diff(ss) != 0)[0], len(ss) - 1]; ctp = np.cumsum(ys)[ends]
    return float(np.cumsum(np.diff(np.r_[0.0, ctp]) / ys.sum() * ctp / (ends + 1.0))[-1])
M = {}
for p in sorted(glob.glob(os.path.join(PD, "*.jsonl"))):
    m = re.match(r"(.+)_n(\d+)_s(\d+)\.jsonl", os.path.basename(p))
    if not m: continue
    R = [json.loads(l) for l in open(p)]
    g = np.array([r["gold"] for r in R]); pr = np.array([r["pred"] for r in R]); P = np.array([r["probs"] for r in R])
    f1 = []
    for c in range(5):
        tp = ((pr == c) & (g == c)).sum(); fp = ((pr == c) & (g != c)).sum(); fn = ((pr != c) & (g == c)).sum()
        f1.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    M[(m.group(1), int(m.group(2)), int(m.group(3)))] = {
        "macro_f1": 100 * float(np.mean(f1)), "macro_prauc_off4": 100 * float(np.mean([ap(g == c, P[:, c]) for c in range(1, 5)])),
        "acc": 100 * float((pr == g).mean()), "off_prauc": 100 * ap(g > 0, 1 - P[:, 0]), "rare_f1": 100 * float(np.mean([f1[1], f1[4]])), "n": len(R)}
keys = ["macro_f1", "macro_prauc_off4", "acc", "off_prauc", "rare_f1"]
sizes = sorted({k[1] for k in M}); out = {"runs": {f"{a}_n{n}_s{s}": v for (a, n, s), v in M.items()}, "comparisons": {}}
for n in sizes:
    arms = sorted({k[0] for k in M if k[1] == n})
    print(f"\n##### N = {n}")
    for a in arms:
        ss = sorted(k[2] for k in M if k[0] == a and k[1] == n)
        print(f"  {a:6s} seeds {ss} " + "  ".join(f"{k}={np.mean([M[(a, n, s)][k] for s in ss]):.2f}" for k in keys))
    for a, b in (("tree", "flat"), ("tree", "rebal"), ("rebal", "flat")):
        ss = sorted(k[2] for k in M if k[0] == a and k[1] == n and (b, n, k[2]) in M)
        if len(ss) < 2: continue
        for k in keys[:2] + keys[4:]:
            d = [M[(a, n, s)][k] - M[(b, n, s)][k] for s in ss]; r = paired_t(d)
            print(f"  {a}-{b} {k:17s} diffs {[round(x, 2) for x in d]} mean {np.mean(d):+.2f} wins {sum(x > 0 for x in d)}/{len(d)} t={(r['t'] if r['t'] is not None else float('nan')):+.2f} p={(r['p'] if r['p'] is not None else float('nan')):.4f}")
            out["comparisons"][f"n{n}/{a}-{b}/{k}"] = {"diffs": d, "mean": float(np.mean(d)), "wins": int(sum(x > 0 for x in d)), "t": r["t"], "p": r["p"]}
json.dump(out, open(os.path.join(os.path.dirname(PD.rstrip('/')), "olid_scores.json"), "w"), indent=1)
