#!/usr/bin/env python3
"""
Download Rtian/DebugBench (Apache-2.0, C++/Java/Python, 4,253 buggy snippets across 587 LeetCode slugs)
plus 1 unique bug-free ground-truth `solution` per (slug, language) (~1,400 clean snippets),
and construct a strictly slug-grouped (ZERO problem leakage) 19-class closed-set benchmark:
  - A: Clean (no bug)
  - B..S: 18 official DebugBench bug subtypes nested cleanly under 4 official major categories
    (syntax error [7], reference error [4], logic error [4], multiple error [3]).

Design guarantees:
  1. Strict slug-level split (70% train / 15% val / 15% test) saved in subsets/debugbench_slug_splits.json.
  2. 3 strictly disjoint 25% low-resource train subsets (~102 train slugs each) saved in subsets/debugbench_25pct_{s0,s1,s2}.json.
  3. Clean 5-way multi-class L1 router (A=Clean, B=Syntax, C=Reference, D=Logic, E=Multiple) under natural distribution
     (ZERO dirty nodes, ZERO binary oversampling prior shift).
  4. Closed-set single-letter output (A-S for Flat/Skip, A-E for L1, A-G for L2), so no invalid output string can occur.
  5. Writes data_manifest.json with exact row counts and SHA-256 hashes.
"""
import argparse, hashlib, json, os, random
from collections import Counter
from datasets import load_dataset

CAT_ORDER = ["clean", "syntax error", "reference error", "logic error", "multiple error"]
L1_LETTERS = list("ABCDE")

# Fixed deterministic ordering of all 18 official subtypes grouped by category
SUBTYPE_TREE = {
    "syntax error": [
        ("illegal comment", "malformed or unclosed comment syntax"),
        ("illegal indentation", "incorrect block indentation"),
        ("illegal separation", "missing or misplaced statement separator/semicolon"),
        ("missing colons", "missing required colon in block/clause header"),
        ("misused == or =", "confusing assignment (=) with equality comparison (==)"),
        ("unclosed parentheses", "unmatched or unclosed (), [], or {}"),
        ("unclosed string", "unterminated string or character literal"),
    ],
    "reference error": [
        ("faulty indexing", "out-of-bounds or incorrect array/list/map indexing"),
        ("illegal keywords", "misspelled or misused language keyword"),
        ("undefined methods", "calling a nonexistent or misspelled method/function"),
        ("undefined objects", "referencing an undeclared or misspelled variable/identifier"),
    ],
    "logic error": [
        ("condition error", "incorrect boolean condition, branch, or loop guard"),
        ("operation error", "wrong arithmetic, bitwise, or logical operator/expression"),
        ("variable error", "updating or using the wrong variable in computation"),
        ("other error", "other algorithmic or control-flow logic mistake"),
    ],
    "multiple error": [
        ("double", "contains 2 distinct bugs simultaneously"),
        ("triple", "contains 3 distinct bugs simultaneously"),
        ("quadruple", "contains 4 distinct bugs simultaneously"),
    ],
}

FLAT19 = [("clean", "clean", "no bug; valid correct implementation")]
for cat in CAT_ORDER[1:]:
    for sub, desc in SUBTYPE_TREE[cat]:
        FLAT19.append((cat, sub, desc))
assert len(FLAT19) == 19
LETTERS19 = [chr(ord("A") + i) for i in range(19)]  # A..S
SUB_TO_LETTER19 = {(c, s): LETTERS19[i] for i, (c, s, _) in enumerate(FLAT19)}


def trim_question(q: str, max_words: int = 90) -> str:
    words = (q or "").split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words]) + " ..."


def make_header(rec: dict) -> str:
    return (
        f"Language: {rec['language']}\n"
        f"Problem Summary: {trim_question(rec['question'])}\n"
        f"Code:\n```{rec['language']}\n{rec['code'].strip()}\n```"
    )


def make_flat_prompt(rec: dict) -> str:
    opts = [
        f"{LETTERS19[i]}. {c + ' - ' + s if c != 'clean' else 'Clean (no bug)'} ({d})"
        for i, (c, s, d) in enumerate(FLAT19)
    ]
    return (
        "Inspect the following code snippet and classify whether it is clean (bug-free) or identify its exact bug type.\n\n"
        + make_header(rec)
        + "\n\nOptions:\n"
        + "\n".join(opts)
        + "\n\nAnswer with a single letter (A-S):"
    )


def make_l1_prompt(rec: dict) -> str:
    opts = [
        "A. Clean (no bug; valid correct implementation)",
        "B. Syntax error (punctuation, quotes, parentheses, indentation, comments, == vs =)",
        "C. Reference error (undefined object/method, illegal keyword, faulty indexing)",
        "D. Logic error (wrong condition, operator, variable, or algorithmic logic)",
        "E. Multiple errors (2, 3, or 4 distinct bugs combined)",
    ]
    return (
        "Inspect the following code snippet and classify its high-level defect category.\n\n"
        + make_header(rec)
        + "\n\nOptions:\n"
        + "\n".join(opts)
        + "\n\nAnswer with a single letter (A-E):"
    )


def make_l2_prompt(cat: str, rec: dict) -> str:
    subs = SUBTYPE_TREE[cat]
    letters = [chr(ord("A") + i) for i in range(len(subs))]
    opts = [f"{letters[i]}. {s} ({d})" for i, (s, d) in enumerate(subs)]
    return (
        f"The following code snippet contains a \"{cat}\". Identify its specific subtype.\n\n"
        + make_header(rec)
        + "\n\nOptions:\n"
        + "\n".join(opts)
        + f"\n\nAnswer with a single letter (A-{letters[-1]}):"
    )


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    h = hashlib.sha256(open(path, "rb").read()).hexdigest()
    return {"path": os.path.basename(path), "rows": len(rows), "sha256": h}


def build_flat_rows(recs, seed):
    rows = []
    for r in recs:
        ans = SUB_TO_LETTER19[(r["category"], r["subtype"])]
        rows.append({
            "id": r["id"], "slug": r["slug"], "language": r["language"],
            "task": "flat19", "k": 19,
            "category": r["category"], "subtype": r["subtype"],
            "prompt": make_flat_prompt(r), "answer": ans,
        })
    if seed is not None:
        random.Random(seed).shuffle(rows)
    return rows


def build_tree_rows(recs, seed):
    rows = []
    for r in recs:
        l1_ans = L1_LETTERS[CAT_ORDER.index(r["category"])]
        rows.append({
            "id": r["id"], "slug": r["slug"], "language": r["language"],
            "task": "L1_category", "k": 5,
            "category": r["category"], "subtype": r["subtype"],
            "prompt": make_l1_prompt(r), "answer": l1_ans,
        })
        if r["category"] != "clean":
            subs = [s for s, _ in SUBTYPE_TREE[r["category"]]]
            l2_ans = chr(ord("A") + subs.index(r["subtype"]))
            rows.append({
                "id": r["id"], "slug": r["slug"], "language": r["language"],
                "task": f"L2_{r['category'].replace(' ', '_')}", "k": len(subs),
                "category": r["category"], "subtype": r["subtype"],
                "prompt": make_l2_prompt(r["category"], r), "answer": l2_ans,
            })
    if seed is not None:
        random.Random(seed).shuffle(rows)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="data/debugbench")
    ap.add_argument("--subsets_dir", default="subsets")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.subsets_dir, exist_ok=True)

    ds = load_dataset("Rtian/DebugBench")["test"]

    # Construct unified record pool: all 4,253 buggy + 1 unique clean solution per (slug, language)
    all_recs = []
    seen_clean = set()
    for i, x in enumerate(ds):
        cat, sub = x["category"], x["subtype"]
        assert (cat, sub) in SUB_TO_LETTER19, f"Unexpected ({cat}, {sub})"
        all_recs.append({
            "id": f"bug_{i}", "slug": x["slug"], "language": x["language"],
            "question": x["question"], "code": x["buggy_code"],
            "category": cat, "subtype": sub,
        })
        key = (x["slug"], x["language"])
        if key not in seen_clean and x.get("solution"):
            seen_clean.add(key)
            all_recs.append({
                "id": f"clean_{x['slug']}_{x['language']}", "slug": x["slug"], "language": x["language"],
                "question": x["question"], "code": x["solution"],
                "category": "clean", "subtype": "clean",
            })

    # Fixed slug-grouped split (70% train / 15% val / 15% test)
    split_file = os.path.join(args.subsets_dir, "debugbench_slug_splits.json")
    if os.path.exists(split_file):
        slug_splits = json.load(open(split_file, encoding="utf-8"))
    else:
        slugs = sorted({r["slug"] for r in all_recs})
        random.Random(20261210).shuffle(slugs)
        n = len(slugs)
        n_tr = int(round(n * 0.70))
        n_va = int(round(n * 0.15))
        slug_splits = {
            "train": sorted(slugs[:n_tr]),
            "val": sorted(slugs[n_tr : n_tr + n_va]),
            "test": sorted(slugs[n_tr + n_va :]),
        }
        with open(split_file, "w", encoding="utf-8", newline="\n") as f:
            json.dump(slug_splits, f, indent=2); f.write("\n")

    # 3 strictly disjoint 25% train-slug subsets (~102 slugs each)
    sub_files = [
        ("s0", os.path.join(args.subsets_dir, "debugbench_25pct_s0.json")),
        ("s1", os.path.join(args.subsets_dir, "debugbench_25pct_s1.json")),
        ("s2", os.path.join(args.subsets_dir, "debugbench_25pct_s2.json")),
    ]
    if not all(os.path.exists(p) for _, p in sub_files):
        tr_slugs = list(slug_splits["train"])
        random.Random(20261211).shuffle(tr_slugs)
        k_sz = len(tr_slugs) // 4  # 25% each, 3 disjoint slices!
        for idx_s, (_, fpath) in enumerate(sub_files):
            sl = sorted(tr_slugs[idx_s * k_sz : (idx_s + 1) * k_sz])
            with open(fpath, "w", encoding="utf-8", newline="\n") as f:
                json.dump(sl, f, indent=2); f.write("\n")

    tr_set, va_set, te_set = set(slug_splits["train"]), set(slug_splits["val"]), set(slug_splits["test"])
    assert not (tr_set & va_set) and not (tr_set & te_set) and not (va_set & te_set)

    tr_recs = [r for r in all_recs if r["slug"] in tr_set]
    va_recs = [r for r in all_recs if r["slug"] in va_set]
    te_recs = [r for r in all_recs if r["slug"] in te_set]

    manifest = {
        "slug_counts": {"train": len(tr_set), "val": len(va_set), "test": len(te_set)},
        "record_counts": {"train": len(tr_recs), "val": len(va_recs), "test": len(te_recs)},
        "files": [],
        "subsets": {},
    }

    # Eval splits
    manifest["files"].append(write_jsonl(os.path.join(args.out_dir, "flat-val.jsonl"), build_flat_rows(va_recs, None)))
    manifest["files"].append(write_jsonl(os.path.join(args.out_dir, "flat-test.jsonl"), build_flat_rows(te_recs, None)))
    manifest["files"].append(write_jsonl(os.path.join(args.out_dir, "tree-val.jsonl"), build_tree_rows(va_recs, None)))

    # 100% train splits
    manifest["files"].append(write_jsonl(os.path.join(args.out_dir, "flat100-train.jsonl"), build_flat_rows(tr_recs, 7001)))
    manifest["files"].append(write_jsonl(os.path.join(args.out_dir, "tree100-train.jsonl"), build_tree_rows(tr_recs, 7002)))

    # 25% 3 disjoint slug subsets
    for idx_s, (tag, fpath) in enumerate(sub_files):
        sl_set = set(json.load(open(fpath, encoding="utf-8")))
        sub_recs = [r for r in tr_recs if r["slug"] in sl_set]
        f_rows = build_flat_rows(sub_recs, 8001 + idx_s * 10)
        t_rows = build_tree_rows(sub_recs, 8002 + idx_s * 10)
        manifest["files"].append(write_jsonl(os.path.join(args.out_dir, f"flat25_{tag}-train.jsonl"), f_rows))
        manifest["files"].append(write_jsonl(os.path.join(args.out_dir, f"tree25_{tag}-train.jsonl"), t_rows))
        manifest["subsets"][tag] = {
            "index_file": os.path.basename(fpath),
            "slugs": len(sl_set),
            "total": len(sub_recs),
            "clean": sum(1 for r in sub_recs if r["category"] == "clean"),
            "buggy": sum(1 for r in sub_recs if r["category"] != "clean"),
            "flat_rows": len(f_rows),
            "tree_rows": len(t_rows),
        }

    mpath = os.path.join(args.out_dir, "data_manifest.json")
    with open(mpath, "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2); f.write("\n")
    print(f"Wrote {len(manifest['files'])} files and {mpath}")
    print(f"  Slugs: train={len(tr_set)} val={len(va_set)} test={len(te_set)} | Recs: train={len(tr_recs)} val={len(va_recs)} test={len(te_recs)}")
    for tag, info in manifest["subsets"].items():
        print(f"  25% {tag}: slugs={info['slugs']} recs={info['total']} (clean={info['clean']}, buggy={info['buggy']}) | flat={info['flat_rows']} tree={info['tree_rows']}")


if __name__ == "__main__":
    main()
