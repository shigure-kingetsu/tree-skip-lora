# -*- coding: utf-8 -*-
"""Stage-2 training loss of every Flat / RebalFlat / Tree run, from the shipped logs.
Both arms train Stage 2 on the identical file with the identical schedule, so the Stage-2 loss is a
within-protocol measure of how much the Stage-1 adapter already knows about the final task.
avg_loss in the logs is the running mean since step 1 of that stage; the loss of one window is recovered as
(avg_k * k - avg_j * j) / (k - j)."""
import glob, os, re, sys, json
from collections import defaultdict
ART = sys.argv[1]
HDR = re.compile(r"^=== \[(.+?)\] Stage 2")
STEP = re.compile(r"^step +(\d+)/(\d+) \| avg_loss=([0-9.]+)")
def arm_of(tag):
    t = tag.lower()
    if "rebal" in t: return "RebalFlat"
    if "oos625" in t: return "TreeOOS625"
    if "tree4" in t or "skip4" in t: return "Tree4"
    if t.startswith(("tree", "skip")) or "tree->skip" in t or "tree3" in t or "->skip" in t: return "Tree"
    if t.startswith("flat") or "flat->flat" in t: return "Flat"
    return None
def unit_of(tag):
    m = re.search(r"(100_seed\d+|20_s\d(?:_sd\d+)?|s\d(?:_sd\d+)?|seed\d+|\d+_s\d)", tag)
    return m.group(1) if m else tag
runs = defaultdict(dict)
for log in sorted(glob.glob(os.path.join(ART, "*", "logs", "*.log")) + glob.glob(os.path.join(ART, "rework_r2", "*", "logs", "*.log"))):
    bench = os.path.relpath(log, ART).split(os.sep)[0] + ("/" + os.path.relpath(log, ART).split(os.sep)[1] if "rework_r2" in log else "")
    cur = None
    for line in open(log, encoding="utf-8", errors="replace"):
        line = line.replace("\r", "\n").split("\n")[-1] if "\r" in line else line
        m = HDR.match(line)
        if m:
            tag = m.group(1); a = arm_of(tag)
            cur = (bench, a, unit_of(tag), tag) if a else None
            if cur: runs[cur] = {}
            continue
        if line.startswith("=== "): cur = None; continue
        m = STEP.match(line)
        if m and cur:
            runs[cur][int(m.group(1))] = (int(m.group(2)), float(m.group(3)))
def windows(d):
    ks = sorted(d); tot = d[ks[-1]][0]
    if ks[-1] != tot: return None
    w, prev = [], (0, 0.0)
    for k in ks:
        s = d[k][1] * k
        w.append((prev[0], k, (s - prev[1]) / (k - prev[0]))); prev = (k, s)
    return w
by = defaultdict(lambda: defaultdict(dict))
for (bench, arm, unit, tag), d in runs.items():
    w = windows(d)
    if not w: continue
    by[bench][unit][arm] = {"first": w[0][2], "early": [x for x in w if x[0] == 0 or x[1] <= max(1, w[-1][1] // 4)], "final_avg": d[max(d)][1], "w": w, "tag": tag}
out = {}
for bench in sorted(by):
    print(f"\n######## {bench}")
    for unit in sorted(by[bench]):
        A = by[bench][unit]
        if "Flat" not in A: continue
        row = []
        for arm in ("Flat", "RebalFlat", "Tree", "TreeOOS625", "Tree4"):
            if arm in A:
                first_window = A[arm]["w"][1] if len(A[arm]["w"]) > 1 else A[arm]["w"][0]
                row.append(f"{arm}: step1={A[arm]['w'][0][2]:.4f} win{first_window[0]}-{first_window[1]}={first_window[2]:.4f} stage_mean={A[arm]['final_avg']:.4f}")
                out.setdefault(bench, {}).setdefault(unit, {})[arm] = {"step1": A[arm]["w"][0][2], "first_window": first_window, "stage_mean": A[arm]["final_avg"], "windows": A[arm]["w"]}
        print(f"  {unit:14s} " + " | ".join(row))
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stage2_loss.json"), "w"), indent=1)
