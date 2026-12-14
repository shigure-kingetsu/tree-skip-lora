# -*- coding: utf-8 -*-
"""R3 low-data clean comparison: build the per-seed training files.
Stage 2 (both arms): N2 flat localisation rows. Stage 1: Tree = N1 tree-node rows;
Flat = N1 other flat localisation rows; FlatSame = the Stage-2 rows again."""
import json, random, sys, hashlib, os
N1, N2 = int(os.environ.get("N1", "1600")), int(os.environ.get("N2", "1600"))
D = "/root/t/decv2/"
def jl(f): return [l for l in open(D + f, encoding="utf-8") if l.strip()]
loc = [l for l in jl("merge4-skip-train.jsonl") if json.loads(l)["layer"].endswith("_skip_loc")]
tree = jl("merge4-warmup-train.jsonl")
assert len(loc) == 9517 and len(tree) == 4800, (len(loc), len(tree))
out = sys.argv[1]; os.makedirs(out, exist_ok=True); man = {}
for seed in [int(x) for x in sys.argv[2:]]:
    rng = random.Random(1000 + seed)
    idx = list(range(len(loc))); rng.shuffle(idx)
    s2, f1 = [loc[i] for i in idx[:N2]], [loc[i] for i in idx[N2:N2 + N1]]
    t1 = rng.sample(tree, N1)
    for name, rows in (("s2", s2), ("flat_s1", f1), ("tree_s1", t1)):
        p = f"{out}/seed{seed}_{name}.jsonl"
        open(p, "w", encoding="utf-8", newline="\n").write("".join(rows))
        man[os.path.basename(p)] = {"rows": len(rows), "sha256": hashlib.sha256("".join(rows).encode("utf-8")).hexdigest()}
json.dump(man, open(f"{out}/manifest.json", "w"), indent=1)
print(json.dumps(man, indent=1))
