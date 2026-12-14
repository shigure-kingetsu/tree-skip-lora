#!/usr/bin/env python3
"""
Static-12 Code Defect Diagnosis Builder (Rtian/DebugBench, Apache-2.0) for Qwen2.5-Coder-7B-Instruct.
Retains ONLY pure static-analysis single-bug defects + Clean Code (zero slug leakage):
  - A: Clean (bug-free ground-truth solution)
  - B..H: Syntax error (7 official subtypes)
  - I..L: Reference error (4 official subtypes)
Total = 12 closed-set single-letter classes (A-L), naturally balanced 3-way L1 router (~1:1:1).
"""
import argparse, hashlib, json, os, random
from collections import Counter
from datasets import load_dataset

CAT_ORDER = ["clean", "syntax error", "reference error"]
L1_LETTERS = list("ABC")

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
}

FLAT12 = [("clean", "clean", "no syntax or reference defect; valid code")]
for cat in CAT_ORDER[1:]:
    for sub, desc in SUBTYPE_TREE[cat]:
        FLAT12.append((cat, sub, desc))
assert len(FLAT12) == 12
LETTERS12 = [chr(ord("A") + i) for i in range(12)]  # A..L
SUB_TO_LETTER12 = {(c, s): LETTERS12[i] for i, (c, s, _) in enumerate(FLAT12)}


def make_code_block(rec: dict) -> str:
    return f"Language: {rec['language']}\nCode:\n```{rec['language']}\n{rec['code'].strip()}\n```"


def make_flat_prompt(rec: dict) -> str:
    opts = [
        f"{LETTERS12[i]}. {c + ' - ' + s if c != 'clean' else 'Clean (no bug)'} ({d})"
        for i, (c, s, d) in enumerate(FLAT12)
    ]
    return (
        "Perform static code inspection on the following snippet. Classify whether it is clean or identify its exact syntax/reference defect subtype.\n\n"
        + make_code_block(rec)
        + "\n\nOptions:\n" + "\n".join(opts) + "\n\nAnswer with a single letter (A-L):"
    )


def make_l1_prompt(rec: dict) -> str:
    opts = [
        "A. Clean (no syntax or reference defect)",
        "B. Syntax error (punctuation, quotes, parentheses, indentation, comments, == vs =)",
        "C. Reference error (undefined object/method, illegal keyword, faulty indexing)",
    ]
    return (
        "Perform static code inspection on the following snippet and classify its high-level defect category.\n\n"
        + make_code_block(rec)
        + "\n\nOptions:\n" + "\n".join(opts) + "\n\nAnswer with a single letter (A-C):"
    )


def make_l2_prompt(cat: str, rec: dict) -> str:
    subs = SUBTYPE_TREE[cat]
    letters = [chr(ord("A") + i) for i in range(len(subs))]
    opts = [f"{letters[i]}. {s} ({d})" for i, (s, d) in enumerate(subs)]
    return (
        f"The following code snippet contains a \"{cat}\". Identify its specific subtype.\n\n"
        + make_code_block(rec)
        + "\n\nOptions:\n" + "\n".join(opts) + f"\n\nAnswer with a single letter (A-{letters[-1]}):"
    )


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    h = hashlib.sha256(open(path, "rb").read()).hexdigest()
    return {"path": os.path.basename(path), "rows": len(rows), "sha256": h}


def build_flat(recs, seed):
    rows = [
        {"id": r["id"], "slug": r["slug"], "language": r["language"], "task": "flat12", "k": 12,
         "category": r["category"], "subtype": r["subtype"],
         "prompt": make_flat_prompt(r), "answer": SUB_TO_LETTER12[(r["category"], r["subtype"])]}
        for r in recs
    ]
    if seed is not None:
        random.Random(seed).shuffle(rows)
    return rows


def build_tree(recs, seed):
    rows = []
    for r in recs:
        rows.append({
            "id": r["id"], "slug": r["slug"], "language": r["language"], "task": "L1_category", "k": 3,
            "category": r["category"], "subtype": r["subtype"],
            "prompt": make_l1_prompt(r), "answer": L1_LETTERS[CAT_ORDER.index(r["category"])],
        })
        if r["category"] != "clean":
            subs = [s for s, _ in SUBTYPE_TREE[r["category"]]]
            rows.append({
                "id": r["id"], "slug": r["slug"], "language": r["language"],
                "task": f"L2_{r['category'].replace(' ', '_')}", "k": len(subs),
                "category": r["category"], "subtype": r["subtype"],
                "prompt": make_l2_prompt(r["category"], r), "answer": chr(ord("A") + subs.index(r["subtype"])),
            })
    if seed is not None:
        random.Random(seed).shuffle(rows)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--slug_splits_json", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    ds = load_dataset("Rtian/DebugBench")["test"]
    slug_splits = json.load(open(args.slug_splits_json, encoding="utf-8"))
    tr_set, va_set, te_set = set(slug_splits["train"]), set(slug_splits["val"]), set(slug_splits["test"])

    all_recs = []
    seen_clean = set()
    for i, x in enumerate(ds):
        cat, sub = x["category"], x["subtype"]
        if cat in ("syntax error", "reference error"):
            assert (cat, sub) in SUB_TO_LETTER12
            all_recs.append({
                "id": f"bug_{i}", "slug": x["slug"], "language": x["language"],
                "code": x["buggy_code"], "category": cat, "subtype": sub,
            })
        key = (x["slug"], x["language"])
        if key not in seen_clean and x.get("solution"):
            seen_clean.add(key)
            all_recs.append({
                "id": f"clean_{x['slug']}_{x['language']}", "slug": x["slug"], "language": x["language"],
                "code": x["solution"], "category": "clean", "subtype": "clean",
            })

    tr_recs = [r for r in all_recs if r["slug"] in tr_set]
    va_recs = [r for r in all_recs if r["slug"] in va_set]
    te_recs = [r for r in all_recs if r["slug"] in te_set]

    manifest = {
        "counts": {"train": len(tr_recs), "val": len(va_recs), "test": len(te_recs)},
        "train_cats": dict(Counter(r["category"] for r in tr_recs)),
        "files": [
            write_jsonl(os.path.join(args.out_dir, "flat-val.jsonl"), build_flat(va_recs, None)),
            write_jsonl(os.path.join(args.out_dir, "flat-test.jsonl"), build_flat(te_recs, None)),
            write_jsonl(os.path.join(args.out_dir, "tree-val.jsonl"), build_tree(va_recs, None)),
            write_jsonl(os.path.join(args.out_dir, "flat100-train.jsonl"), build_flat(tr_recs, 9101)),
            write_jsonl(os.path.join(args.out_dir, "tree100-train.jsonl"), build_tree(tr_recs, 9102)),
        ],
    }
    with open(os.path.join(args.out_dir, "data_manifest.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2); f.write("\n")
    print("Static-12 DebugBench built:", manifest["counts"], manifest["train_cats"])
    for fi in manifest["files"]:
        print(f"  {fi['path']}: rows={fi['rows']}")


if __name__ == "__main__":
    main()
