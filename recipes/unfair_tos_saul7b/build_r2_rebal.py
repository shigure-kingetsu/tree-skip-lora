#!/usr/bin/env python3
"""
Build Round-2 Legal UNFAIR-ToS datasets per pre-registered PROTOCOL_R2.md:
  1. Generate (or load) fixed 20% subsets s3 (seed=303) and s4 (seed=404) using the exact same
     stratified 20% sampler as s1/s2, saving index lists into subsets/.
  2. Build flat20_{s0..s4}-train.jsonl, tree20_{s0..s4}-train.jsonl, flat100-train.jsonl, tree100-train.jsonl,
     plus eval splits (flat-{val,test}.jsonl, tree-{val,test}.jsonl).
  3. Construct exact clause-matched Rebalanced-Flat (`rebalflat20_{s0..s4}-train.jsonl`, `rebalflat100-train.jsonl`)
     by transforming each row of the corresponding tree train file into a 9-way flat prompt for the
     EXACT SAME clause id (identical row count, identical per-clause multiplicity, identical unfair-clause share):
       - Fair clause -> answer "A"
       - Single-label unfair clause -> answer LETTERS9[label + 1]
       - Multi-label unfair clause:
           * If source tree row is L2_* targeting group-local class cid -> answer LETTERS9[cid + 1]
           * If source tree row is L1_* (pos or hard neg) -> deterministically cycle over sorted(labels)
             via occ_count[clause_id] % len(labels) so all gold labels are equally represented.
  4. Assert exact clause-id multiset equality between tree and rebalflat files, and write r2_data_manifest.json.
"""
import argparse, hashlib, json, os, random, sys
from collections import Counter
from datasets import load_dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_datasets import (
    GROUPS, LABELS, LETTERS9, build_flat, build_tree,
    make_flat_prompt, make_l1_prompt, make_l2_prompt, write_jsonl,
)


def sample20_stratified(train_recs, seed):
    rng = random.Random(seed)
    fair_all = [x for x in train_recs if not x["labels"]]
    unfair_all = [x for x in train_recs if x["labels"]]
    rng.shuffle(fair_all)
    sub_fair = fair_all[: int(round(len(fair_all) * 0.20))]
    picked, sub_unfair = set(), []
    cls_counts = Counter(c for x in unfair_all for c in x["labels"])
    for c, _ in sorted(cls_counts.items(), key=lambda kv: kv[1]):
        cand = [x for x in unfair_all if c in x["labels"] and x["id"] not in picked]
        rng.shuffle(cand)
        already = sum(1 for x in sub_unfair if c in x["labels"])
        need = max(0, max(5, int(round(cls_counts[c] * 0.20))) - already)
        for x in cand[:need]:
            picked.add(x["id"])
            sub_unfair.append(x)
    return sorted(x["id"] for x in sub_fair + sub_unfair)


def build_rebal_flat_from_tree(tree_rows, by_id, shuffle_seed):
    rebal = []
    l1_multi_occ = Counter()
    for tr in tree_rows:
        cid_row = tr["id"]
        x = by_id[cid_row]
        lbls = sorted(x["labels"])
        if not lbls:
            ans = "A"
            va = ["A"]
        elif len(lbls) == 1:
            ans = LETTERS9[lbls[0] + 1]
            va = [ans]
        else:
            va = [LETTERS9[c + 1] for c in lbls]
            task = tr["task"]
            if task.startswith("L2_"):
                gkey = task[3:]
                ids = GROUPS[gkey]["ids"]
                local_idx = ord(tr["answer"]) - ord("A")
                target_cls = ids[local_idx]
                ans = LETTERS9[target_cls + 1]
            else:
                k = l1_multi_occ[cid_row]
                l1_multi_occ[cid_row] += 1
                ans = LETTERS9[lbls[k % len(lbls)] + 1]
        rebal.append({
            "id": x["id"],
            "task": "flat9_rebal",
            "k": 9,
            "prompt": make_flat_prompt(x["text"]),
            "answer": ans,
            "valid_answers": va,
            "labels": x["labels"],
        })
    assert Counter(r["id"] for r in tree_rows) == Counter(r["id"] for r in rebal), "Clause multiplicity mismatch!"
    random.Random(shuffle_seed).shuffle(rebal)
    return rebal


def unfair_share(rows):
    u = sum(1 for r in rows if r["labels"])
    return round(u / len(rows), 4) if rows else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="data/unfair_tos_r2")
    ap.add_argument("--subsets_dir", default="subsets")
    ap.add_argument("--local_raw_dir", default="")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.subsets_dir, exist_ok=True)

    splits = {}
    if args.local_raw_dir and os.path.exists(os.path.join(args.local_raw_dir, "train.jsonl")):
        for sp in ("train", "validation", "test"):
            with open(os.path.join(args.local_raw_dir, f"{sp}.jsonl"), encoding="utf-8") as f:
                splits[sp] = [json.loads(l) for l in f if l.strip()]
    else:
        ds = load_dataset("coastalcph/lex_glue", "unfair_tos")
        hf_names = ds["train"].features["labels"].feature.names
        expected_names = [n for n, _ in LABELS]
        assert hf_names == expected_names, f"HF label mismatch: {hf_names} != {expected_names}"
        for sp in ("train", "validation", "test"):
            splits[sp] = [{"id": i, "text": x["text"], "labels": list(x["labels"])} for i, x in enumerate(ds[sp])]

    manifest = {"files": [], "subsets": {}, "unfair_row_shares": {}}
    for sp in ("train", "validation", "test"):
        manifest["files"].append(write_jsonl(os.path.join(args.out_dir, f"{sp}.jsonl"), splits[sp]))

    by_id = {x["id"]: x for x in splits["train"]}

    # Generate fixed s3 (seed=303) and s4 (seed=404) if absent; verify if present
    for tag, sd in [("s3", 303), ("s4", 404)]:
        fn = f"unfair_tos_20pct_{tag}_seed{sd}.json"
        fp = os.path.join(args.subsets_dir, fn)
        ids = sample20_stratified(splits["train"], sd)
        if os.path.exists(fp):
            existing = json.load(open(fp, encoding="utf-8"))
            assert existing == ids, f"Existing {fp} differs from deterministic sample20({sd})!"
        else:
            with open(fp, "w", encoding="utf-8", newline="\n") as f:
                json.dump(ids, f)
                f.write("\n")
            print(f"Created fixed subset {fp} ({len(ids)} clauses)")

    # Eval splits
    for sp_name, sp_key in [("val", "validation"), ("test", "test")]:
        flat_rows = []
        for x in splits[sp_key]:
            va = ["A"] if not x["labels"] else [LETTERS9[c + 1] for c in x["labels"]]
            flat_rows.append({
                "id": x["id"], "task": "flat9", "k": 9, "prompt": make_flat_prompt(x["text"]),
                "answer": va[0], "valid_answers": va, "labels": x["labels"],
            })
        manifest["files"].append(write_jsonl(os.path.join(args.out_dir, f"flat-{sp_name}.jsonl"), flat_rows))

        tree_rows = []
        for gkey, gcfg in GROUPS.items():
            gset = set(gcfg["ids"])
            for x in splits[sp_key]:
                ans = "A" if any(c in gset for c in x["labels"]) else "B"
                tree_rows.append({
                    "id": x["id"], "task": f"L1_{gkey}", "k": 2, "prompt": make_l1_prompt(gkey, x["text"]),
                    "answer": ans, "valid_answers": [ans], "labels": x["labels"],
                })
        for gkey, gcfg in GROUPS.items():
            ids = gcfg["ids"]
            for x in splits[sp_key]:
                hits = [c for c in x["labels"] if c in ids]
                if hits:
                    va = [chr(ord("A") + ids.index(c)) for c in hits]
                    tree_rows.append({
                        "id": x["id"], "task": f"L2_{gkey}", "k": len(ids),
                        "prompt": make_l2_prompt(gkey, x["text"]),
                        "answer": va[0], "valid_answers": va, "labels": x["labels"],
                    })
        manifest["files"].append(write_jsonl(os.path.join(args.out_dir, f"tree-{sp_name}.jsonl"), tree_rows))

    # 100% splits + RebalFlat 100%
    flat100 = build_flat(splits["train"], min_per_cls=120, seed=1001)
    tree100 = build_tree(splits["train"], l1_target_pos=280, l2_target=120, seed=1002)
    rebal100 = build_rebal_flat_from_tree(tree100, by_id, shuffle_seed=3100)
    manifest["files"].append(write_jsonl(os.path.join(args.out_dir, "flat100-train.jsonl"), flat100))
    manifest["files"].append(write_jsonl(os.path.join(args.out_dir, "tree100-train.jsonl"), tree100))
    manifest["files"].append(write_jsonl(os.path.join(args.out_dir, "rebalflat100-train.jsonl"), rebal100))
    manifest["unfair_row_shares"]["100pct"] = {
        "flat": unfair_share(flat100), "tree": unfair_share(tree100), "rebalflat": unfair_share(rebal100),
    }

    # 20% subsets s0..s4 + RebalFlat 20%
    subset_specs = [
        ("s0", "unfair_tos_20pct_s0_orig1108.json", 2001, 3000),
        ("s1", "unfair_tos_20pct_s1_seed101.json", 2011, 3001),
        ("s2", "unfair_tos_20pct_s2_seed202.json", 2021, 3002),
        ("s3", "unfair_tos_20pct_s3_seed303.json", 2031, 3003),
        ("s4", "unfair_tos_20pct_s4_seed404.json", 2041, 3004),
    ]
    for tag, fname, base_seed, rebal_seed in subset_specs:
        fpath = os.path.join(args.subsets_dir, fname)
        ids = json.load(open(fpath, encoding="utf-8"))
        sub_train = [by_id[i] for i in ids]
        f20 = build_flat(sub_train, min_per_cls=30, seed=base_seed)
        t20 = build_tree(sub_train, l1_target_pos=70, l2_target=35, seed=base_seed + 1)
        rf20 = build_rebal_flat_from_tree(t20, by_id, shuffle_seed=rebal_seed)
        manifest["files"].append(write_jsonl(os.path.join(args.out_dir, f"flat20_{tag}-train.jsonl"), f20))
        manifest["files"].append(write_jsonl(os.path.join(args.out_dir, f"tree20_{tag}-train.jsonl"), t20))
        manifest["files"].append(write_jsonl(os.path.join(args.out_dir, f"rebalflat20_{tag}-train.jsonl"), rf20))
        cc = Counter(c for x in sub_train for c in x["labels"])
        manifest["subsets"][tag] = {
            "index_file": fname, "total": len(sub_train),
            "fair": sum(1 for x in sub_train if not x["labels"]),
            "unfair": sum(1 for x in sub_train if x["labels"]),
            "per_cls": {str(k): cc[k] for k in range(8)},
            "flat_rows": len(f20), "tree_rows": len(t20), "rebalflat_rows": len(rf20),
        }
        manifest["unfair_row_shares"][f"20pct_{tag}"] = {
            "flat": unfair_share(f20), "tree": unfair_share(t20), "rebalflat": unfair_share(rf20),
        }

    mpath = os.path.join(args.out_dir, "r2_data_manifest.json")
    with open(mpath, "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    print(f"Wrote {len(manifest['files'])} files and {mpath}")
    for k, v in manifest["unfair_row_shares"].items():
        print(f"  Unfair-row share [{k}]: flat={v['flat']*100:.1f}% | tree={v['tree']*100:.1f}% | rebalflat={v['rebalflat']*100:.1f}%")


if __name__ == "__main__":
    main()
