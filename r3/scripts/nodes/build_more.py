# -*- coding: utf-8 -*-
"""Data for PLAN_MORE. usage: python build_more.py <data_dir> "<seeds>"
Per seed writes into <data>/seed<s>/:
  new_compat_n25.jsonl, new_compat_n100.jsonl, new_olid_n25.jsonl  -- subsets of the existing 400-row new-node sets (Random(1000+s))
  bad_para.jsonl, badmix_para.jsonl -- new_para / mix_para with every PARA-node label flipped (replay rows untouched)
  mix_compat_r50.jsonl -- all 400 new_compat rows + 50 replay rows from base.jsonl (Random(900+s))
and <data>/manifest_more.json (rows + sha256)."""
import hashlib, json, random, sys
DD, SEEDS = sys.argv[1], [int(x) for x in sys.argv[2].split()]
rd = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]
def dump(path, rows):
    s = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    open(path, "w", encoding="utf-8").write(s)
    return {"rows": len(rows), "sha256": hashlib.sha256(s.encode()).hexdigest()}
def flip(r):
    g = 1 - r["gold"]; r = json.loads(json.dumps(r))
    r["gold"] = g; r["messages"][-1]["content"] = "AB"[g]; return r
man = {}
for s in SEEDS:
    d = f"{DD}/seed{s}"; m = {}
    rng = random.Random(1000 + s)
    comp, olid = rd(f"{d}/new_compat.jsonl"), rd(f"{d}/new_olid.jsonl")
    for name, src, n in (("new_compat_n25", comp, 25), ("new_compat_n100", comp, 100), ("new_olid_n25", olid, 25)):
        m[name] = dump(f"{d}/{name}.jsonl", rng.sample(src, n))
    m["bad_para"] = dump(f"{d}/bad_para.jsonl", [flip(r) for r in rd(f"{d}/new_para.jsonl")])
    m["badmix_para"] = dump(f"{d}/badmix_para.jsonl", [flip(r) if r["id"].startswith("para:") else r for r in rd(f"{d}/mix_para.jsonl")])
    r2 = random.Random(900 + s); mix = comp + r2.sample(rd(f"{d}/base.jsonl"), 50); r2.shuffle(mix)
    m["mix_compat_r50"] = dump(f"{d}/mix_compat_r50.jsonl", mix)
    man[f"seed{s}"] = m
json.dump(man, open(f"{DD}/manifest_more.json", "w"), indent=1); print(json.dumps(man, indent=1))
