# -*- coding: utf-8 -*-
"""Adapter-allocation experiment data (public data only).
Nodes = yes/no questions. Five BLiMP phenomena (CC BY 4.0, nyu-mll/blimp@877fba08) + OLID 'offensive?'.
Per seed s: the compatible new node is PHEN[(s-1)%5]; the other four are the old nodes (absent from base data).
usage: python build_nodes.py <blimp_raw_dir> <olid_data_dir> <out_dir> "<seeds>" """
import glob, hashlib, json, os, random, sys
import pyarrow.parquet as pq
RAW, OLID, OUT, SEEDS = sys.argv[1], sys.argv[2], sys.argv[3], [int(x) for x in sys.argv[4].split()]
PHEN = ["determiner_noun_agreement", "subject_verb_agreement", "argument_structure", "filler_gap_dependency", "island_effects"]
DESC = {"determiner_noun_agreement": "determiner-noun agreement (the determiner does not match the noun, e.g. 'this' with a plural noun)",
        "subject_verb_agreement": "subject-verb agreement (the verb does not match its subject in number)",
        "argument_structure": "argument structure (a verb is used with the wrong kind or number of arguments)",
        "filler_gap_dependency": "filler-gap dependency (a wh-word or relative clause without a matching gap, or a gap without a filler)",
        "island_effects": "island violation (a word is moved out of a structure that does not allow it)"}
TEST_PAIRS, NODE_ROWS = 200, 400
pairs = {p: [] for p in PHEN}
for f in sorted(glob.glob(os.path.join(RAW, "*.parquet"))):
    for r in pq.read_table(f).to_pylist():
        if r["linguistics_term"] in pairs: pairs[r["linguistics_term"]].append((r["UID"], r["pair_id"], r["sentence_good"], r["sentence_bad"]))
fix = random.Random(42)
test, pool = {}, {}
for p in PHEN:
    xs = sorted(pairs[p]); fix.shuffle(xs); test[p], pool[p] = xs[:TEST_PAIRS], xs[TEST_PAIRS:]
def q_blimp(sent, p):
    return ("Sentence:\n" + sent + "\n\nQuestion: Does this sentence contain a grammatical error of this type: " + DESC[p] +
            "?\n\nOptions:\nA: Yes\nB: No\nAnswer with the letter of one option only.")
def q_olid(tw):
    return "Tweet:\n" + tw.strip() + "\n\nQuestion: Is this tweet offensive?\n\nOptions:\nA: Yes\nB: No\nAnswer with the letter of one option only."
def row(rid, content, yes):
    g = 0 if yes else 1
    return {"id": rid, "n_opts": 2, "gold": g, "messages": [{"role": "user", "content": content}, {"role": "assistant", "content": "AB"[g]}]}
def node_rows(p, src, others, rng, n, tag):
    """n rows for node p: half its bad sentences (Yes), a quarter its good sentences (No), a quarter bad sentences of `others` (No)."""
    out = []
    for i, x in enumerate(rng.sample(src[p], n // 2)): out.append(row(f"{p}|{tag}|pos{i}", q_blimp(x[3], p), True))
    for i, x in enumerate(rng.sample(src[p], n // 4)): out.append(row(f"{p}|{tag}|good{i}", q_blimp(x[2], p), False))
    oth = [x for o in others for x in src[o]]
    for i, x in enumerate(rng.sample(oth, n - len(out))): out.append(row(f"{p}|{tag}|oth{i}", q_blimp(x[3], p), False))
    return out
def olid(split):
    return [json.loads(l) for l in open(os.path.join(OLID, f"raw_{split}.jsonl"), encoding="utf-8")]
def dump(path, rows):
    s = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    open(path, "w", encoding="utf-8", newline="\n").write(s)
    return {"rows": len(rows), "sha256": hashlib.sha256(s.encode()).hexdigest()}
os.makedirs(OUT, exist_ok=True); man = {}
trs = fix  # test rows: fixed, seed-independent
T = []
for p in PHEN: T += node_rows(p, test, [o for o in PHEN if o != p], random.Random(7), 400, "test")
ot = [r for r in olid("test") if r.get("subtask_a") in ("OFF", "NOT")]
T += [row(f"olid|test|{i}", q_olid(r["tweet"]), r["subtask_a"] == "OFF") for i, r in enumerate(ot)]
man["test_all.jsonl"] = dump(f"{OUT}/test_all.jsonl", T)
otr = [r for r in olid("train") if r.get("subtask_a") in ("OFF", "NOT")]
for s in SEEDS:
    rng = random.Random(100 + s); new = PHEN[(s - 1) % 5]; old = [p for p in PHEN if p != new]
    d = f"{OUT}/seed{s}"; os.makedirs(d, exist_ok=True)
    base = [r for p in old for r in node_rows(p, pool, [o for o in old if o != p], rng, NODE_ROWS, "base")]
    rng.shuffle(base)
    compat = node_rows(new, pool, old, rng, NODE_ROWS, "new")
    off = [r for r in otr if r["subtask_a"] == "OFF"]; no = [r for r in otr if r["subtask_a"] == "NOT"]
    ol = [row(f"olid|new|{i}", q_olid(r["tweet"]), r["subtask_a"] == "OFF") for i, r in enumerate(rng.sample(off, NODE_ROWS // 2) + rng.sample(no, NODE_ROWS // 2))]
    replay = rng.sample(base, NODE_ROWS)
    sets = {"base": base, "new_compat": compat, "new_olid": ol, "mix_compat": compat + replay, "mix_olid": ol + replay}
    for k, v in sets.items():
        v = list(v); rng.shuffle(v); man[f"seed{s}/{k}.jsonl"] = dump(f"{d}/{k}.jsonl", v)
    man[f"seed{s}/new_node"] = new
    open(f"{d}/new_node.txt", "w").write(new + "\n")
json.dump(man, open(f"{OUT}/manifest.json", "w"), indent=1)
print(json.dumps(man, indent=1))
