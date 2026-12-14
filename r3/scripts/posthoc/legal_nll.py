# -*- coding: utf-8 -*-
"""Legal UNFAIR-ToS: confidence on the correct answer, per arm, on validation and test.
NLL = -log(sum of probabilities over the valid answers). Also: mean NLL on fair vs unfair clauses, and
over-confidence (share of wrong predictions made with p >= 0.9)."""
import json, math, os, sys
from statistics import mean
A = sys.argv[1]
def load(p): return [json.loads(l) for l in open(p, encoding="utf-8")]
def files(arm, unit):
    pre = {"flat": "flat", "rebal": "rebal", "tree": "skip"}[arm]
    for d in ("rework_r2/legal/preds", "legal_rework/preds"):
        p = os.path.join(A, d, f"{pre}{unit}-test.jsonl")
        if os.path.exists(p): return p, p.replace("-test.jsonl", "-val.jsonl")
    return None, None
L = "ABCDEFGHI"
def stats(rows):
    nll, nll_f, nll_u, wrong_conf, wrong = [], [], [], 0, 0
    for r in rows:
        ok = sum(r["probs"][L.index(v)] for v in r["valid_answers"])
        x = -math.log(max(ok, 1e-9)); nll.append(x)
        (nll_f if r["answer"] == "A" and not r["labels"] else nll_u).append(x)
        if r["pred"] not in r["valid_answers"]:
            wrong += 1; wrong_conf += max(r["probs"]) >= 0.9
    return {"nll": mean(nll), "nll_fair": mean(nll_f), "nll_unfair": mean(nll_u), "overconf_wrong": wrong_conf / max(1, wrong), "wrong": wrong}
units = ["20_s0", "20_s1", "20_s2", "20_s3", "20_s4", "20_s0_sd142", "20_s0_sd242", "100_seed42", "100_seed43", "100_seed44"]
out = {}
print(f"{'unit':12s} {'arm':6s} {'val NLL':>8s} {'test NLL':>9s} {'test NLL fair':>13s} {'test NLL unfair':>15s} {'wrong>=0.9':>10s}")
for u in units:
    for arm in ("flat", "rebal", "tree"):
        t, v = files(arm, u)
        if not t: continue
        st, sv = stats(load(t)), stats(load(v))
        out[f"{arm}{u}"] = {"test": st, "val": sv}
        print(f"{u:12s} {arm:6s} {sv['nll']:8.4f} {st['nll']:9.4f} {st['nll_fair']:13.4f} {st['nll_unfair']:15.4f} {st['overconf_wrong']:10.2f}")
print()
for grp, us in (("20%", units[:7]), ("100%", units[7:])):
    for a, b in (("tree", "flat"), ("tree", "rebal"), ("rebal", "flat")):
        d = [out[f"{a}{u}"]["test"]["nll_unfair"] - out[f"{b}{u}"]["test"]["nll_unfair"] for u in us if f"{a}{u}" in out and f"{b}{u}" in out]
        d2 = [out[f"{a}{u}"]["test"]["nll"] - out[f"{b}{u}"]["test"]["nll"] for u in us if f"{a}{u}" in out and f"{b}{u}" in out]
        if d: print(f"{grp:5s} {a}-{b}: unfair-clause NLL diff {[round(x, 3) for x in d]} (negative = more confident on the right answer); overall NLL diff {[round(x, 3) for x in d2]}")
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "legal_nll.json"), "w"), indent=1)
