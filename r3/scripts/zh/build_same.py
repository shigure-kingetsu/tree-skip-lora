# -*- coding: utf-8 -*-
"""Same-sentences design: per seed, K sentences (uids) that have both flat localisation rows and tree rows.
S2 = all flat *_skip_loc rows of those sentences; Tree S1 = all tree rows of the same sentences;
FlatSame S1 (written as seed{s}_flat_s1.jsonl) = the S2 rows cycled to the Tree S1 row count.
usage: python build_same.py <out_dir> <K> <seeds...>"""
import json, random, sys, os, hashlib
from collections import defaultdict
out, K, seeds = sys.argv[1], int(sys.argv[2]), [int(x) for x in sys.argv[3:]]
D = "/root/t/decv2/"
def jl(f): return [l for l in open(D + f, encoding="utf-8") if l.strip()]
uw, us = defaultdict(list), defaultdict(list)
for l in jl("merge4-warmup-train.jsonl"): uw[(json.loads(l).get("meta") or {}).get("uid")].append(l)
for l in jl("merge4-skip-train.jsonl"):
    r = json.loads(l)
    if r["layer"].endswith("_skip_loc"): us[(r.get("meta") or {}).get("uid")].append(l)
shared = sorted(u for u in us if u in uw and u is not None)
assert len(shared) == 1947, len(shared)
os.makedirs(out, exist_ok=True); man = {}
for s in seeds:
    rng = random.Random(5000 + s)
    pick = rng.sample(shared, K)
    s2 = [l for u in pick for l in us[u]]; t1 = [l for u in pick for l in uw[u]]
    f1 = [s2[i % len(s2)] for i in range(len(t1))]
    rng.shuffle(s2); rng.shuffle(t1); rng.shuffle(f1)
    for name, rows in (("s2", s2), ("tree_s1", t1), ("flat_s1", f1)):
        p = f"{out}/seed{s}_{name}.jsonl"
        open(p, "w", encoding="utf-8", newline="\n").write("".join(rows))
        man[os.path.basename(p)] = {"rows": len(rows), "sha256": hashlib.sha256("".join(rows).encode()).hexdigest()}
json.dump(man, open(f"{out}/manifest.json", "w"), indent=1)
print({k: v["rows"] for k, v in man.items()})
