# -*- coding: utf-8 -*-
"""Score the R3 Chinese runs. usage: python score_r3_agg.py <eval_dir> <test.jsonl> <repo_scripts_dir> <out.json>
Writes aggregate numbers only (no item text)."""
import glob, json, math, os, re, sys
from collections import Counter, defaultdict
import numpy as np
EV, TEST, SCR, OUTP = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
sys.path.insert(0, SCR)
from make_all_tables import paired_t, mcnemar_exact
NO = "\u6ca1\u6709"
def ap(y, s):
    o = np.argsort(-s, kind="stable"); ys = y[o].astype(float); ss = s[o]
    ends = np.r_[np.nonzero(np.diff(ss) != 0)[0], len(ss) - 1]; ctp = np.cumsum(ys)[ends]
    return float(np.cumsum(np.diff(np.r_[0.0, ctp]) / ys.sum() * ctp / (ends + 1.0))[-1])
test = [json.loads(l) for l in open(TEST, encoding="utf-8") if l.strip()]
meta = {r["id"]: r for r in test}
runs = {}
for p in sorted(glob.glob(os.path.join(EV, "*_seed*.json"))):
    arm, seed = re.match(r"(.+)_seed(\d+)\.json", os.path.basename(p)).groups()
    rows = json.load(open(p, encoding="utf-8"))["rows"]
    assert [r["id"] for r in rows] == [r["id"] for r in test]
    runs[(arm, int(seed))] = rows
cnt = defaultdict(Counter)
for rows in runs.values():
    for r in rows:
        for k in r["probs"]:
            if k.startswith(NO): cnt[r["layer"]][k] += 1
CLEAN = {l: c.most_common(1)[0][0] for l, c in cnt.items()}
kind = np.array([meta[r["id"]]["meta"].get("kind") for r in test])
real, rand, hard, syn = kind == "real_err", kind == "rand_clean", kind == "hard_clean", kind == "syn_err"
def metrics(rows):
    co = [CLEAN[r["layer"]] for r in rows]
    det = np.array([r["pred"] != c for r, c in zip(rows, co)]); ex = np.array([r["pred"] == r["gold"] for r in rows])
    sc = np.array([1.0 - r["probs"][c] for r, c in zip(rows, co)])
    y = np.r_[np.ones(real.sum()), np.zeros(rand.sum())].astype(bool)
    ya = np.r_[np.ones(real.sum()), np.zeros((rand | hard).sum())].astype(bool)
    ys = np.r_[np.ones(syn.sum()), np.zeros(hard.sum())].astype(bool)
    return {"strict": 100.0 * ex.mean(), "prauc_real_rand": 100 * ap(y, np.r_[sc[real], sc[rand]]), "prauc_real_allclean": 100 * ap(ya, np.r_[sc[real], sc[rand | hard]]),
            "prauc_syn_hard": 100 * ap(ys, np.r_[sc[syn], sc[hard]]),
            "real_det": int(det[real].sum()), "real_loc": int(ex[real].sum()), "syn_loc": int(ex[syn].sum()),
            "rand_clean_ok": int(ex[rand].sum()), "hard_clean_ok": int(ex[hard].sum()), "_ex": ex, "_sc": sc, "_det": det}
M = {k: metrics(v) for k, v in runs.items()}
arms = sorted({a for a, _ in M}); seeds = sorted({s for _, s in M})
print("test n", len(test), "real", int(real.sum()), "syn", int(syn.sum()), "hard_clean", int(hard.sum()), "rand_clean", int(rand.sum()))
keys = ["strict", "prauc_real_rand", "prauc_real_allclean", "prauc_syn_hard", "real_det", "real_loc", "syn_loc", "rand_clean_ok", "hard_clean_ok"]
for a in arms:
    for s in seeds:
        if (a, s) in M: print(f"{a:9s} seed{s}  " + "  ".join(f"{k}={M[(a, s)][k]:.2f}" if isinstance(M[(a, s)][k], float) else f"{k}={M[(a, s)][k]}" for k in keys))
out = {"runs": {f"{a}_seed{s}": {k: M[(a, s)][k] for k in keys} for (a, s) in M}, "comparisons": {}}
def matched(a, b, s):     # real errors detected by arm a at arm b's random-clean specificity (score threshold)
    A, Bm = M[(a, s)], M[(b, s)]
    k = Bm["rand_clean_ok"]; neg = np.sort(A["_sc"][rand]); thr = neg[k - 1] if k >= 1 else -1.0
    return int((A["_sc"][real] > thr).sum())
for a, b in (("tree", "flat"), ("tree", "flatsame"), ("flat", "flatsame")):
    ss = [s for s in seeds if (a, s) in M and (b, s) in M]
    if len(ss) < 2: continue
    print(f"\n=== {a} - {b} over seeds {ss}")
    for k in keys:
        d = [float(M[(a, s)][k] - M[(b, s)][k]) for s in ss]
        r = paired_t(d)
        print(f"  {k:20s} diffs {[round(x, 2) for x in d]} mean {np.mean(d):+.2f} wins {sum(x > 0 for x in d)}/{len(d)} t={(r['t'] if r['t'] is not None else float('nan')):+.2f} p={(r['p'] if r['p'] is not None else float('nan')):.4f}")
        out["comparisons"].setdefault(f"{a}-{b}", {})[k] = {"diffs": d, "mean": float(np.mean(d)), "wins": int(sum(x > 0 for x in d)), "t": r["t"], "p": r["p"]}
    d = [matched(a, b, s) - M[(b, s)]["real_det"] for s in ss]
    out["comparisons"][f"{a}-{b}"]["matched_det"] = {"a": [matched(a, b, s) for s in ss], "b": [M[(b, s)]["real_det"] for s in ss], "seeds": ss}
    print(f"  real_det at {b}'s specificity: {a} {[matched(a, b, s) for s in ss]} vs {b} {[M[(b, s)]['real_det'] for s in ss]} diffs {d}")
    # pooled item-level McNemar on strict correctness
    bb = sum(int((M[(a, s)]["_ex"] & ~M[(b, s)]["_ex"]).sum()) for s in ss); cc = sum(int((~M[(a, s)]["_ex"] & M[(b, s)]["_ex"]).sum()) for s in ss)
    out["comparisons"][f"{a}-{b}"]["strict_pooled_discordant"] = [bb, cc, mcnemar_exact(bb, cc)]
    print(f"  strict, pooled discordant items: {a}-only {bb} : {b}-only {cc}")
out["test"] = {"n": len(test), "real": int(real.sum()), "syn": int(syn.sum()), "hard_clean": int(hard.sum()), "rand_clean": int(rand.sum())}
json.dump(out, open(OUTP, "w"), indent=1)
