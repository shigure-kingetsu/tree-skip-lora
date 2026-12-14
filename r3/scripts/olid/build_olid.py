# -*- coding: utf-8 -*-
"""OLID (offensive language, 3-level labels) -> flat / tree / rebalanced-flat training files and a fixed test file.
usage: python build_olid.py <out_dir> "<sizes>" "<seeds>"   (dataset: christophsonntag/OLID, read from the HF datasets-server)"""
import hashlib, json, os, random, sys, time, urllib.parse, urllib.request
OUT, SIZES, SEEDS = sys.argv[1], [int(x) for x in sys.argv[2].split()], [int(x) for x in sys.argv[3].split()]
os.makedirs(OUT, exist_ok=True)
UA = {"User-Agent": "Mozilla/5.0 (compatible; dataset-check)"}
def fetch(split):
    cache = f"{OUT}/raw_{split}.jsonl"
    if os.path.exists(cache):
        return [json.loads(l) for l in open(cache, encoding="utf-8")]
    rows, off, total = [], 0, None
    while total is None or off < total:
        url = f"https://datasets-server.huggingface.co/rows?dataset={urllib.parse.quote('christophsonntag/OLID', safe='')}&config=1.0.0&split={split}&offset={off}&length=100"
        for attempt in range(12):
            try:
                j = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read().decode("utf-8"))
                assert "rows" in j, str(j)[:200]
                break
            except Exception as e:
                time.sleep(20 * (attempt + 1) if "429" in str(e) else 3 + 3 * attempt)
        else:
            raise RuntimeError("fetch failed")
        total = j["num_rows_total"]
        rows += [r["row"] for r in j["rows"]]
        off += 100; time.sleep(0.5)
    assert len(rows) == total
    with open(cache, "w", encoding="utf-8", newline="\n") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return rows

FLAT = ["Not offensive", "Offensive, not targeted at anyone (general profanity)", "Offensive, targeted at an individual",
        "Offensive, targeted at a group of people", "Offensive, targeted at something else (an organisation, an event, an issue)"]
def cls(r):
    a, b, c = r["subtask_a"], r["subtask_b"], r["subtask_c"]
    if a == "NOT": return 0
    if a == "OFF" and b == "UNT": return 1
    if a == "OFF" and b == "TIN" and c in ("IND", "GRP", "OTH"): return {"IND": 2, "GRP": 3, "OTH": 4}[c]
    return None
L = "ABCDE"
def prompt(tweet, question, options):
    return "Tweet:\n" + tweet.strip() + "\n\n" + question + "\n\nOptions:\n" + "\n".join(f"{L[i]}: {o}" for i, o in enumerate(options)) + "\nAnswer with the letter of one option only."
def row(rid, tweet, question, options, gold, kind):
    return {"id": rid, "kind": kind, "n_opts": len(options), "gold": gold,
            "messages": [{"role": "user", "content": prompt(tweet, question, options)}, {"role": "assistant", "content": L[gold]}]}
def flat(x, tag=""):
    return row(f"{x['id']}{tag}", x["tweet"], "Classify the tweet.", FLAT, x["y"], "flat")
def tree(x):
    y, out = x["y"], []
    out.append(row(f"{x['id']}_L1", x["tweet"], "Level 1. Is the tweet offensive?", ["Not offensive", "Offensive"], int(y > 0), "L1"))
    if y > 0:
        out.append(row(f"{x['id']}_L2", x["tweet"], "Level 2. The tweet is offensive. Is the offence targeted at someone or something?",
                       ["Not targeted (general profanity)", "Targeted"], int(y > 1), "L2"))
    if y > 1:
        out.append(row(f"{x['id']}_L3", x["tweet"], "Level 3. The tweet is a targeted offence. Who or what is the target?",
                       ["An individual", "A group of people", "Something else (an organisation, an event, an issue)"], y - 2, "L3"))
    return out
def dump(name, rows):
    s = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    open(f"{OUT}/{name}", "w", encoding="utf-8", newline="\n").write(s)
    return {"rows": len(rows), "sha256": hashlib.sha256(s.encode("utf-8")).hexdigest()}

tr = [dict(r, y=cls(r)) for r in fetch("train")]; te = [dict(r, y=cls(r)) for r in fetch("test")]
print("raw train", len(tr), "test", len(te), "unusable", sum(x["y"] is None for x in tr), sum(x["y"] is None for x in te))
tr = [x for x in tr if x["y"] is not None]; te = [x for x in te if x["y"] is not None]
rng = random.Random(0); idx = list(range(len(tr))); rng.shuffle(idx)
held = [tr[i] for i in idx[:3000]]; pool = [tr[i] for i in idx[3000:]]
man = {"class_names": FLAT, "pool": len(pool), "class_counts_pool": [sum(x["y"] == k for x in pool) for k in range(5)]}
test_rows = [flat(x, "_t") for x in te] + [flat(x, "_h") for x in held]
man["test.jsonl"] = dump("test.jsonl", test_rows)
man["class_counts_test"] = [sum(r["gold"] == k for r in test_rows) for k in range(5)]
for n in SIZES:
    for s in SEEDS:
        r2 = random.Random(100000 * n + s)
        sub = r2.sample(pool, n)
        f = [flat(x) for x in sub]
        t = [r for x in sub for r in tree(x)]
        reb = [flat(x, "_" + r["kind"]) for x in sub for r in tree(x)]          # same tweets, same multiplicity as the tree rows, flat prompt
        fl1 = [f[i % len(f)] for i in range(len(t))]                             # flat rows cycled to the tree row count
        r2.shuffle(t); r2.shuffle(reb); r2.shuffle(fl1)
        tag = f"n{n}_s{s}"
        man[f"{tag}_s2.jsonl"] = dump(f"{tag}_s2.jsonl", f)
        man[f"{tag}_tree_s1.jsonl"] = dump(f"{tag}_tree_s1.jsonl", t)
        man[f"{tag}_rebal_s1.jsonl"] = dump(f"{tag}_rebal_s1.jsonl", reb)
        man[f"{tag}_flat_s1.jsonl"] = dump(f"{tag}_flat_s1.jsonl", fl1)
        man[f"{tag}_classes"] = [sum(x["y"] == k for x in sub) for k in range(5)]
json.dump(man, open(f"{OUT}/manifest.json", "w"), indent=1)
print("test", man["test.jsonl"], man["class_counts_test"]); print("pool classes", man["class_counts_pool"])
