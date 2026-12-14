# -*- coding: utf-8 -*-
"""Calibration test of PREDICTION_CALIBRATION.md on the Chinese R3 runs and OLID round B.
usage: python calib_new.py <r3_dir> <repo_scripts_dir> <out.json>"""
import glob, json, math, os, re, sys
from collections import defaultdict
sys.path.insert(0, sys.argv[2])
from make_all_tables import paired_t
D = sys.argv[1]
def calib(items):          # items: list of (probs list, gold index)
    nll = 0.0; bins = [[0, 0.0, 0] for _ in range(15)]; wrong = wconf = right = 0
    for p, g in items:
        s = sum(p); p = [x / s for x in p]
        nll += -math.log(max(p[g], 1e-9))
        top = max(range(len(p)), key=lambda i: p[i]); ok = top == g
        b = min(14, int(p[top] * 15)); bins[b][0] += 1; bins[b][1] += p[top]; bins[b][2] += ok
        right += ok
        if not ok: wrong += 1; wconf += p[top] >= 0.9
    n = len(items)
    return {"nll": nll / n, "ece": sum(abs(c - a) for k, c, a in bins if k) / n, "overconf_wrong": wconf / max(1, wrong), "acc": right / n}
res = defaultdict(dict)        # setting -> (arm, seed) -> metrics
for ev in ("eval", "eval_n400", "eval_n100", "eval_same"):
    for p in glob.glob(os.path.join(D, ev, "*_seed*.json")):
        arm, seed = re.match(r"(.+)_seed(\d+)\.json", os.path.basename(p)).groups()
        rows = json.load(open(p, encoding="utf-8"))["rows"]
        items = []
        for r in rows:
            opts = list(r["probs"]); items.append(([r["probs"][o] for o in opts], opts.index(r["gold"])))
        res[{"eval": "zh N=1600", "eval_n400": "zh N=400", "eval_n100": "zh N=100", "eval_same": "zh same-sentences N=370"}[ev]][(arm, int(seed))] = calib(items)
for p in glob.glob(os.path.join(D, "olid", "preds_b", "*.jsonl")):
    m = re.match(r"(.+)_n(\d+)_s(\d+)\.jsonl", os.path.basename(p))
    rows = [json.loads(l) for l in open(p)]
    res[f"OLID N={m.group(2)}"][(m.group(1), int(m.group(3)))] = calib([(r["probs"], r["gold"]) for r in rows])
out = {}
for setting in sorted(res, key=lambda s: s):
    R = res[setting]
    for a, b in (("tree", "flat"), ("tree", "rebal"), ("tree", "flatsame")):
        seeds = sorted(s for (x, s) in R if x == a and (b, s) in R)
        if setting.startswith("zh N=1600"): seeds_test = [s for s in seeds if s != 1]
        else: seeds_test = seeds
        if not seeds: continue
        print(f"\n## {setting}  {a}-{b}  seeds {seeds} (prediction test uses {seeds_test})")
        for m in ("nll", "ece", "overconf_wrong", "acc"):
            d = [R[(a, s)][m] - R[(b, s)][m] for s in seeds_test]
            line = f"   {m:15s} {a} {[round(R[(a, s)][m], 4) for s in seeds]} {b} {[round(R[(b, s)][m], 4) for s in seeds]}"
            if d:
                r = paired_t(d) if len(d) >= 2 else {"p": None}
                line += f" | diff mean {sum(d) / len(d):+.4f}, {a} lower in {sum(x < 0 for x in d)}/{len(d)}" + (f", p={r['p']:.4f}" if r["p"] is not None else "")
            print(line)
            out.setdefault(setting, {}).setdefault(f"{a}-{b}", {})[m] = {"seeds": seeds_test, "diffs": d}
json.dump(out, open(sys.argv[3], "w"), indent=1)
