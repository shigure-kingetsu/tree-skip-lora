#!/usr/bin/env python3
"""
Download CLINC150 (clinc/clinc_oos, small split, CC-BY-3.0) and build 3 five-shot low-resource
subsets (5 examples x 150 intents + 50 OOS = 800 train rows each). The in-scope rows of the three
subsets are disjoint; the 50 OOS rows of each subset are drawn independently from the same
100-row OOS train pool, so the OOS rows of different subsets overlap. Fixed index lists are
saved to subsets/clinc150_5shot_{s0,s1,s2}.json.

Design guarantees:
  - Uses official Clinc 10-domain x 15-intent taxonomy (domains.json), zero dirty nodes.
  - Multi-class L1 router (11-way: 10 domains + out_of_scope) under natural class ratio (no binary oversampling).
  - Pure single-step Skip-Step output: Stage-2 predicts ONLY the bare intent string (e.g. "freeze_account" or "oos"),
    with ZERO domain prefix or chain-of-thought.
  - Writes data_manifest.json with exact row counts and SHA-256 hashes.
"""
import argparse, hashlib, json, os, random
from datasets import load_dataset

DOMAIN_ORDER = [
    "banking",
    "credit_cards",
    "kitchen_and_dining",
    "home",
    "auto_and_commute",
    "travel",
    "utility",
    "work",
    "small_talk",
    "meta",
]
L1_LETTERS = list("ABCDEFGHIJK")  # A-J = 10 domains, K = out_of_scope


def make_flat_prompt(text: str) -> str:
    return (
        "Classify the following user utterance into its exact intent label (or \"oos\" if it is out of scope).\n"
        f"Utterance: \"{text.strip()}\"\n"
        "Intent:"
    )


def make_l1_prompt(text: str) -> str:
    opts = [f"{L1_LETTERS[i]}. {d}" for i, d in enumerate(DOMAIN_ORDER)] + ["K. out_of_scope"]
    return (
        "Classify the following user utterance into one of the 10 domains or \"out_of_scope\":\n"
        + "\n".join(opts)
        + f"\n\nUtterance: \"{text.strip()}\"\n"
        + "Answer with a single letter (A-K):"
    )


def make_l2_prompt(domain: str, domain_intents: list, text: str) -> str:
    return (
        f"This user utterance belongs to the \"{domain}\" domain. "
        f"Choose its exact intent from these 15 options:\n"
        + ", ".join(domain_intents)
        + f"\n\nUtterance: \"{text.strip()}\"\n"
        + "Intent:"
    )


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    h = hashlib.sha256(open(path, "rb").read()).hexdigest()
    return {"path": os.path.basename(path), "rows": len(rows), "sha256": h}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="data/clinc150")
    ap.add_argument("--subsets_dir", default="subsets")
    ap.add_argument("--domains_json", required=True)
    ap.add_argument("--shots", type=int, default=5)
    ap.add_argument("--oos_shots", type=int, default=50)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.subsets_dir, exist_ok=True)

    domains = json.load(open(args.domains_json, encoding="utf-8"))
    assert set(domains.keys()) == set(DOMAIN_ORDER)
    intent_to_domain = {}
    for d in DOMAIN_ORDER:
        assert len(domains[d]) == 15
        for it in domains[d]:
            intent_to_domain[it] = d

    ds = load_dataset("clinc/clinc_oos", "small")
    names = ds["train"].features["intent"].names
    assert set(names) == set(intent_to_domain.keys()) | {"oos"}

    def to_recs(split_name):
        out = []
        for idx, x in enumerate(ds[split_name]):
            it = names[x["intent"]]
            dom = "out_of_scope" if it == "oos" else intent_to_domain[it]
            out.append({"id": idx, "text": x["text"], "intent": it, "domain": dom})
        return out

    splits = {sp: to_recs(sp) for sp in ("train", "validation", "test")}
    manifest = {"files": [], "subsets": {}}

    # Build or load the 3 five-shot subsets (s0, s1, s2): in-scope rows disjoint, OOS rows drawn independently
    by_intent = {}
    for r in splits["train"]:
        by_intent.setdefault(r["intent"], []).append(r["id"])

    subset_files = [
        ("s0", os.path.join(args.subsets_dir, "clinc150_5shot_s0.json")),
        ("s1", os.path.join(args.subsets_dir, "clinc150_5shot_s1.json")),
        ("s2", os.path.join(args.subsets_dir, "clinc150_5shot_s2.json")),
    ]

    if not all(os.path.exists(p) for _, p in subset_files):
        rng = random.Random(20261210)
        pools = {it: list(ids) for it, ids in by_intent.items()}
        for it in sorted(pools):
            rng.shuffle(pools[it])
        # s0, s1, s2 get disjoint in-scope slices (5 of 50 per intent each); each draws its own 50 of the 100 OOS rows (overlapping)
        for k, (tag, fpath) in enumerate(subset_files):
            chosen = []
            for it in sorted(pools):
                if it == "oos":
                    oos_pool = list(by_intent["oos"])
                    random.Random(20261210 + k * 101).shuffle(oos_pool)
                    chosen.extend(oos_pool[: args.oos_shots])
                else:
                    chosen.extend(pools[it][k * args.shots : (k + 1) * args.shots])
            chosen.sort()
            with open(fpath, "w", encoding="utf-8", newline="\n") as f:
                json.dump(chosen, f)
                f.write("\n")

    by_id = {r["id"]: r for r in splits["train"]}

    for k, (tag, fpath) in enumerate(subset_files):
        ids = json.load(open(fpath, encoding="utf-8"))
        sub = [by_id[i] for i in ids]
        # Flat train (800 rows)
        flat_rows = [
            {"id": r["id"], "task": "flat151", "prompt": make_flat_prompt(r["text"]),
             "answer": r["intent"], "domain": r["domain"]}
            for r in sub
        ]
        random.Random(5000 + k).shuffle(flat_rows)

        # Tree train (800 L1 + 750 L2 = 1,550 rows, natural ratio, zero oversampling)
        tree_rows = []
        for r in sub:
            l1_ans = "K" if r["domain"] == "out_of_scope" else L1_LETTERS[DOMAIN_ORDER.index(r["domain"])]
            tree_rows.append({
                "id": r["id"], "task": "L1_domain", "prompt": make_l1_prompt(r["text"]),
                "answer": l1_ans, "domain": r["domain"], "intent": r["intent"],
            })
            if r["domain"] != "out_of_scope":
                tree_rows.append({
                    "id": r["id"], "task": f"L2_{r['domain']}",
                    "prompt": make_l2_prompt(r["domain"], sorted(domains[r["domain"]]), r["text"]),
                    "answer": r["intent"], "domain": r["domain"], "intent": r["intent"],
                })
        random.Random(6000 + k).shuffle(tree_rows)

        manifest["files"].append(write_jsonl(os.path.join(args.out_dir, f"flat5_{tag}-train.jsonl"), flat_rows))
        manifest["files"].append(write_jsonl(os.path.join(args.out_dir, f"tree5_{tag}-train.jsonl"), tree_rows))
        manifest["subsets"][tag] = {
            "index_file": os.path.basename(fpath),
            "total": len(sub),
            "in_scope": sum(1 for r in sub if r["intent"] != "oos"),
            "oos": sum(1 for r in sub if r["intent"] == "oos"),
            "flat_rows": len(flat_rows),
            "tree_rows": len(tree_rows),
        }

    # Eval splits: flat-val (3100), flat-test (5500), tree-val (3100 L1 + 3000 L2 = 6100)
    for sp_short, sp_full in [("val", "validation"), ("test", "test")]:
        f_eval = [
            {"id": r["id"], "task": "flat151", "prompt": make_flat_prompt(r["text"]),
             "answer": r["intent"], "domain": r["domain"]}
            for r in splits[sp_full]
        ]
        manifest["files"].append(write_jsonl(os.path.join(args.out_dir, f"flat-{sp_short}.jsonl"), f_eval))

    tree_val = []
    for r in splits["validation"]:
        l1_ans = "K" if r["domain"] == "out_of_scope" else L1_LETTERS[DOMAIN_ORDER.index(r["domain"])]
        tree_val.append({
            "id": r["id"], "task": "L1_domain", "prompt": make_l1_prompt(r["text"]),
            "answer": l1_ans, "domain": r["domain"], "intent": r["intent"],
        })
        if r["domain"] != "out_of_scope":
            tree_val.append({
                "id": r["id"], "task": f"L2_{r['domain']}",
                "prompt": make_l2_prompt(r["domain"], sorted(domains[r["domain"]]), r["text"]),
                "answer": r["intent"], "domain": r["domain"], "intent": r["intent"],
            })
    manifest["files"].append(write_jsonl(os.path.join(args.out_dir, "tree-val.jsonl"), tree_val))

    mpath = os.path.join(args.out_dir, "data_manifest.json")
    with open(mpath, "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    print(f"Wrote {len(manifest['files'])} files and {mpath}")
    for tag, info in manifest["subsets"].items():
        print(f"  5-shot {tag}: total={info['total']} (in_scope={info['in_scope']}, oos={info['oos']}) | flat={info['flat_rows']} tree={info['tree_rows']}")


if __name__ == "__main__":
    main()
