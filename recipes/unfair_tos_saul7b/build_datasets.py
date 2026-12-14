#!/usr/bin/env python3
"""
Download LexGLUE / UNFAIR-ToS (coastalcph/lex_glue, temporal split: 2006-2016 train vs 2017 val/test)
and build strictly reproducible 100% and 20% (from fixed saved index JSONs) Flat and Tree datasets.

Design guarantees:
  1. Asserts HuggingFace ClassLabel names match our label ordering exactly.
  2. Uses an independent random.Random(seed) per dataset (zero RNG coupling across builds).
  3. Loads 20% subsets exclusively from fixed index lists in subsets/unfair_tos_20pct_*.json.
  4. Multi-label handling:
     - Training: each gold unfair label in a multi-label clause emits one row (identical for Flat & Tree L2).
     - Evaluation: stores `valid_answers` (all valid gold letters) so hitting ANY gold label counts as Top-1 / L2 correct.
  5. Writes data_manifest.json with exact row counts and SHA-256 checksums for every output file.
"""
import argparse, hashlib, json, os, random
from collections import Counter
from datasets import load_dataset

LABELS = [
    ("Limitation of liability", "disclaims or caps provider's liability or damages"),
    ("Unilateral termination", "provider can suspend or terminate account/service at will"),
    ("Unilateral change", "provider can modify terms or service unilaterally"),
    ("Content removal", "provider can remove or delete user content at its discretion"),
    ("Contract by using", "merely using or accessing the service binds the user to the terms"),
    ("Choice of law", "specifies governing law of a particular state or country"),
    ("Jurisdiction", "requires disputes to be brought in a specific court or venue"),
    ("Arbitration", "requires mandatory binding arbitration instead of court"),
]
LETTERS9 = list("ABCDEFGHI")

GROUPS = {
    "K1_dispute": {
        "ids": [5, 6, 7],
        "q": "Does the following Terms of Service clause restrict how or where legal disputes are resolved (governing law, exclusive court jurisdiction/venue, or mandatory arbitration)?",
        "l2_q": "Which specific dispute-resolution restriction does this Terms of Service clause impose?",
    },
    "K2_unilateral": {
        "ids": [1, 2, 3],
        "q": "Does the following Terms of Service clause grant the provider unilateral power to modify terms/services, terminate/suspend accounts, or remove user content?",
        "l2_q": "Which specific unilateral provider power does this Terms of Service clause grant?",
    },
    "K3_liability_bind": {
        "ids": [0, 4],
        "q": "Does the following Terms of Service clause limit/disclaim the provider's liability for damages, or bind the user to the contract merely by using the service?",
        "l2_q": "Which specific unfair provision does this Terms of Service clause contain?",
    },
}


def make_flat_prompt(text: str) -> str:
    opts = ["A. Fair (no unfair clause)"] + [
        f"{LETTERS9[i+1]}. {n} ({d})" for i, (n, d) in enumerate(LABELS)
    ]
    return (
        "Review the following Terms of Service clause and classify whether it is fair or contains an unfair provision.\n"
        f'Clause: "{text.strip()}"\n\nOptions:\n' + "\n".join(opts) + "\n\nAnswer with a single letter (A-I):"
    )


def make_l1_prompt(gkey: str, text: str) -> str:
    return f"{GROUPS[gkey]['q']}\nClause: \"{text.strip()}\"\n\nA. Yes\nB. No\n\nAnswer with a single letter (A or B):"


def make_l2_prompt(gkey: str, text: str) -> str:
    ids = GROUPS[gkey]["ids"]
    letters = [chr(ord("A") + i) for i in range(len(ids))]
    opts = [f"{letters[i]}. {LABELS[cid][0]} ({LABELS[cid][1]})" for i, cid in enumerate(ids)]
    rng = f"A-{letters[-1]}" if len(letters) > 2 else "A or B"
    return f"{GROUPS[gkey]['l2_q']}\nClause: \"{text.strip()}\"\n\nOptions:\n" + "\n".join(opts) + f"\n\nAnswer with a single letter ({rng}):"


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    h = hashlib.sha256(open(path, "rb").read()).hexdigest()
    return {"path": os.path.basename(path), "rows": len(rows), "sha256": h}


def build_flat(sub_train, min_per_cls, seed):
    rng = random.Random(seed)
    by_cls = {i: [] for i in range(8)}
    fair = []
    for x in sub_train:
        if not x["labels"]:
            fair.append(x)
        else:
            for c in x["labels"]:
                by_cls[c].append(x)

    flat = [
        {"id": x["id"], "task": "flat9", "k": 9, "prompt": make_flat_prompt(x["text"]),
         "answer": "A", "valid_answers": ["A"], "labels": []}
        for x in fair
    ]
    for c in range(8):
        items = list(by_cls[c])
        if not items:
            continue
        target_n = max(len(items), min_per_cls)
        reps = []
        while len(reps) < target_n:
            sh = list(items); rng.shuffle(sh); reps.extend(sh)
        for x in reps[:target_n]:
            flat.append({
                "id": x["id"], "task": "flat9", "k": 9,
                "prompt": make_flat_prompt(x["text"]),
                "answer": LETTERS9[c + 1],
                "valid_answers": [LETTERS9[lbl + 1] for lbl in x["labels"]],
                "labels": x["labels"],
            })
    rng.shuffle(flat)
    return flat


def build_tree(sub_train, l1_target_pos, l2_target, seed):
    rng = random.Random(seed)
    by_cls = {i: [] for i in range(8)}
    fair = []
    for x in sub_train:
        if not x["labels"]:
            fair.append(x)
        else:
            for c in x["labels"]:
                by_cls[c].append(x)

    tree = []
    for gkey, gcfg in GROUPS.items():
        gset = set(gcfg["ids"])
        pos = [x for x in sub_train if any(c in gset for c in x["labels"])]
        if not pos:
            continue
        other_unfair = [x for x in sub_train if x["labels"] and not any(c in gset for c in x["labels"])]
        pos_rep = []
        tpos = max(len(pos), l1_target_pos)
        while len(pos_rep) < tpos:
            sh = list(pos); rng.shuffle(sh); pos_rep.extend(sh)
        pos_rep = pos_rep[:tpos]

        fair_copy = list(fair)
        rng.shuffle(fair_copy)
        n_neg = len(pos_rep) * 3
        neg_hard = list(other_unfair); rng.shuffle(neg_hard)
        neg_hard = neg_hard[: min(len(neg_hard), len(pos_rep))]
        neg_fair = fair_copy[: max(0, n_neg - len(neg_hard))]
        for x in pos_rep:
            tree.append({"id": x["id"], "task": f"L1_{gkey}", "k": 2, "prompt": make_l1_prompt(gkey, x["text"]), "answer": "A", "valid_answers": ["A"], "labels": x["labels"]})
        for x in neg_hard + neg_fair:
            tree.append({"id": x["id"], "task": f"L1_{gkey}", "k": 2, "prompt": make_l1_prompt(gkey, x["text"]), "answer": "B", "valid_answers": ["B"], "labels": x["labels"]})

        ids = gcfg["ids"]
        tl2 = max(max(len(by_cls[c]) for c in ids), l2_target)
        for idx_in_g, cid in enumerate(ids):
            items = list(by_cls[cid])
            if not items:
                continue
            reps = []
            while len(reps) < tl2:
                sh = list(items); rng.shuffle(sh); reps.extend(sh)
            for x in reps[:tl2]:
                valid_l2 = [chr(ord("A") + ids.index(lbl)) for lbl in x["labels"] if lbl in ids]
                tree.append({
                    "id": x["id"], "task": f"L2_{gkey}", "k": len(ids),
                    "prompt": make_l2_prompt(gkey, x["text"]),
                    "answer": chr(ord("A") + idx_in_g),
                    "valid_answers": valid_l2,
                    "labels": x["labels"],
                })
    rng.shuffle(tree)
    return tree


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="data/unfair_tos")
    ap.add_argument("--subsets_dir", default="subsets")
    ap.add_argument("--local_raw_dir", default="", help="Optional dir with existing train/validation/test.jsonl for offline runs")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    manifest = {"files": []}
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

    for sp in ("train", "validation", "test"):
        manifest["files"].append(write_jsonl(os.path.join(args.out_dir, f"{sp}.jsonl"), splits[sp]))

    by_id = {x["id"]: x for x in splits["train"]}

    # Eval splits (val & test, multi-label aware valid_answers)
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

    # 100% splits (independent RNG streams!)
    flat100 = build_flat(splits["train"], min_per_cls=120, seed=1001)
    tree100 = build_tree(splits["train"], l1_target_pos=280, l2_target=120, seed=1002)
    manifest["files"].append(write_jsonl(os.path.join(args.out_dir, "flat100-train.jsonl"), flat100))
    manifest["files"].append(write_jsonl(os.path.join(args.out_dir, "tree100-train.jsonl"), tree100))

    # Fixed 20% subsets loaded strictly from saved index JSONs
    subset_specs = [
        ("s0", "unfair_tos_20pct_s0_orig1108.json", 2001),
        ("s1", "unfair_tos_20pct_s1_seed101.json", 2011),
        ("s2", "unfair_tos_20pct_s2_seed202.json", 2021),
    ]
    manifest["subsets"] = {}
    for tag, fname, base_seed in subset_specs:
        fpath = os.path.join(args.subsets_dir, fname)
        ids = json.load(open(fpath, encoding="utf-8"))
        sub_train = [by_id[i] for i in ids]
        f20 = build_flat(sub_train, min_per_cls=30, seed=base_seed)
        t20 = build_tree(sub_train, l1_target_pos=70, l2_target=35, seed=base_seed + 1)
        manifest["files"].append(write_jsonl(os.path.join(args.out_dir, f"flat20_{tag}-train.jsonl"), f20))
        manifest["files"].append(write_jsonl(os.path.join(args.out_dir, f"tree20_{tag}-train.jsonl"), t20))
        cc = Counter(c for x in sub_train for c in x["labels"])
        manifest["subsets"][tag] = {
            "index_file": fname,
            "total": len(sub_train),
            "fair": sum(1 for x in sub_train if not x["labels"]),
            "unfair": sum(1 for x in sub_train if x["labels"]),
            "per_cls": {str(k): cc[k] for k in range(8)},
            "flat_rows": len(f20),
            "tree_rows": len(t20),
        }

    mpath = os.path.join(args.out_dir, "data_manifest.json")
    with open(mpath, "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    print(f"Wrote {len(manifest['files'])} files and {mpath}")
    for tag, info in manifest["subsets"].items():
        print(f"  20% {tag}: raw={info['total']} (fair={info['fair']}, unfair={info['unfair']}) | flat={info['flat_rows']} tree={info['tree_rows']}")


if __name__ == "__main__":
    main()
