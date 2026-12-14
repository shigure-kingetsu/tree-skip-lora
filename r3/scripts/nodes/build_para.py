# -*- coding: utf-8 -*-
"""Non-conflicting 'para' node: one OLD phenomenon asked with a reworded question, trained on sentences not used in base.
Labels agree exactly with the old node. Para phenomenon for seed s = PHEN[s % 5] (always an old node, never the compat new node).
usage: python build_para.py <blimp_raw_dir> <nodes_data_dir> "<seeds>"
Writes <data>/seed<s>/new_para.jsonl (400 rows), mix_para.jsonl (+400 replay), test_para.jsonl (400 rows, from the fixed test pairs), para_node.txt"""
import glob, hashlib, json, os, random, sys
import pyarrow.parquet as pq
RAW, DD, SEEDS = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split()]
PHEN = ["determiner_noun_agreement", "subject_verb_agreement", "argument_structure", "filler_gap_dependency", "island_effects"]
DESC2 = {"determiner_noun_agreement": "a determiner (such as this, these, a, many) that does not fit the number of the noun it goes with",
         "subject_verb_agreement": "a verb whose number does not match the number of its subject",
         "argument_structure": "a verb that takes the wrong type or the wrong number of arguments",
         "filler_gap_dependency": "a wh-word or relative clause whose gap is missing, or a gap that has no filler",
         "island_effects": "a word that has been extracted out of a structure that forbids extraction"}
pairs = {p: [] for p in PHEN}
for f in sorted(glob.glob(os.path.join(RAW, "*.parquet"))):
    for r in pq.read_table(f).to_pylist():
        if r["linguistics_term"] in pairs: pairs[r["linguistics_term"]].append((r["UID"], r["pair_id"], r["sentence_good"], r["sentence_bad"]))
fix = random.Random(42); test, pool = {}, {}
for p in PHEN:  # identical split to build_nodes.py
    xs = sorted(pairs[p]); fix.shuffle(xs); test[p], pool[p] = xs[:200], xs[200:]
def q(sent, p):
    return ("Text:\n" + sent + "\n\nQuestion: Does this text contain " + DESC2[p] +
            "?\n\nOptions:\nA: Yes\nB: No\nAnswer with the letter of one option only.")
def row(rid, content, yes):
    g = 0 if yes else 1
    return {"id": rid, "n_opts": 2, "gold": g, "messages": [{"role": "user", "content": content}, {"role": "assistant", "content": "AB"[g]}]}
def node_rows(p, src, others, rng, n, tag):
    out = []
    for i, x in enumerate(rng.sample(src[p], n // 2)): out.append(row(f"para:{p}|{tag}|pos{i}", q(x[3], p), True))
    for i, x in enumerate(rng.sample(src[p], n // 4)): out.append(row(f"para:{p}|{tag}|good{i}", q(x[2], p), False))
    oth = [x for o in others for x in src[o]]
    for i, x in enumerate(rng.sample(oth, n - len(out))): out.append(row(f"para:{p}|{tag}|oth{i}", q(x[3], p), False))
    return out
def dump(path, rows):
    s = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    open(path, "w", encoding="utf-8", newline="\n").write(s); return hashlib.sha256(s.encode()).hexdigest()
man = {}
for s in SEEDS:
    d = f"{DD}/seed{s}"; new = open(f"{d}/new_node.txt").read().strip(); old = [p for p in PHEN if p != new]
    pp = PHEN[s % 5]; assert pp in old
    used = set()
    base = [json.loads(l) for l in open(f"{d}/base.jsonl", encoding="utf-8")]
    for r in base:
        c = r["messages"][0]["content"]; used.add(c.split("Sentence:\n", 1)[1].split("\n\nQuestion:", 1)[0])
    fresh = {o: [x for x in pool[o] if x[2] not in used and x[3] not in used] for o in old}
    rng = random.Random(500 + s)
    para = node_rows(pp, fresh, [o for o in old if o != pp], rng, 400, "new"); rng.shuffle(para)
    mix = para + rng.sample(base, 400); rng.shuffle(mix)
    tp = node_rows(pp, test, [o for o in PHEN if o != pp], random.Random(7), 400, "test")
    man[f"seed{s}"] = {"para_node": pp, "fresh_pairs": len(fresh[pp]), "new_para": dump(f"{d}/new_para.jsonl", para),
                       "mix_para": dump(f"{d}/mix_para.jsonl", mix), "test_para": dump(f"{d}/test_para.jsonl", tp)}
    open(f"{d}/para_node.txt", "w").write(pp + "\n")
json.dump(man, open(f"{DD}/manifest_para.json", "w"), indent=1); print(json.dumps(man, indent=1))
