#!/usr/bin/env python3
"""
Closed-set CLINC150 builder: the Flat / Stage-2 prompt lists all 151 valid intent labels in
alphabetical order (the list carries no domain grouping), so the model chooses from a visible
label set instead of producing a label string from memory,
while reusing the exact same fixed 5-shot subset JSONs (clinc150_5shot_{s0,s1,s2}.json; in-scope disjoint, OOS 50/100)
and the exact same clean 2-level Tree (L1 11-way domain+OOS -> L2 15-way intra-domain).
"""
import argparse, hashlib, json, os, random
from datasets import load_dataset

DOMAIN_ORDER = [
    "banking", "credit_cards", "kitchen_and_dining", "home", "auto_and_commute",
    "travel", "utility", "work", "small_talk", "meta",
]
L1_LETTERS = list("ABCDEFGHIJK")


def make_flat_closed_prompt(alpha_intents_str: str, text: str) -> str:
    return (
        "Classify the following user utterance into exactly ONE of the 151 valid intent labels listed below "
        "(alphabetical order; choose \"oos\" if out of scope).\n"
        f"Valid intents: {alpha_intents_str}\n\n"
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
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--subsets_dir", required=True)
    ap.add_argument("--domains_json", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    domains = json.load(open(args.domains_json, encoding="utf-8"))
    intent_to_domain = {it: d for d in DOMAIN_ORDER for it in domains[d]}
    all_alpha = sorted(list(intent_to_domain.keys()) + ["oos"])
    assert len(all_alpha) == 151
    alpha_str = ", ".join(all_alpha)

    ds = load_dataset("clinc/clinc_oos", "small")
    names = ds["train"].features["intent"].names

    def to_recs(sp):
        return [
            {"id": i, "text": x["text"], "intent": names[x["intent"]],
             "domain": "out_of_scope" if names[x["intent"]] == "oos" else intent_to_domain[names[x["intent"]]]}
            for i, x in enumerate(ds[sp])
        ]

    splits = {sp: to_recs(sp) for sp in ("train", "validation", "test")}
    by_id = {r["id"]: r for r in splits["train"]}
    manifest = {"files": []}

    for k, tag in enumerate(["s0", "s1", "s2"]):
        ids = json.load(open(os.path.join(args.subsets_dir, f"clinc150_5shot_{tag}.json"), encoding="utf-8"))
        sub = [by_id[i] for i in ids]
        flat_rows = [
            {"id": r["id"], "task": "flat151_closed", "prompt": make_flat_closed_prompt(alpha_str, r["text"]),
             "answer": r["intent"], "domain": r["domain"]}
            for r in sub
        ]
        random.Random(5100 + k).shuffle(flat_rows)

        tree_rows = []
        for r in sub:
            l1_ans = "K" if r["domain"] == "out_of_scope" else L1_LETTERS[DOMAIN_ORDER.index(r["domain"])]
            tree_rows.append({"id": r["id"], "task": "L1_domain", "prompt": make_l1_prompt(r["text"]), "answer": l1_ans, "domain": r["domain"], "intent": r["intent"]})
            if r["domain"] != "out_of_scope":
                tree_rows.append({"id": r["id"], "task": f"L2_{r['domain']}", "prompt": make_l2_prompt(r["domain"], sorted(domains[r["domain"]]), r["text"]), "answer": r["intent"], "domain": r["domain"], "intent": r["intent"]})
        random.Random(6100 + k).shuffle(tree_rows)

        # OOS-Matched (6.25% OOS = 100 / 1,600 rows, matching Flat's 50 / 800 = 6.25%)
        tree_oos625 = list(tree_rows)
        oos_l1_rows = [row for row in tree_rows if row["task"] == "L1_domain" and row["answer"] == "K"]
        assert len(oos_l1_rows) == 50, f"Expected 50 L1 OOS rows, got {len(oos_l1_rows)}"
        tree_oos625.extend(oos_l1_rows)  # 50 + 50 = 100 OOS out of 1,600 rows = 6.25%
        random.Random(7100 + k).shuffle(tree_oos625)

        manifest["files"].append(write_jsonl(os.path.join(args.out_dir, f"flat5_{tag}-train.jsonl"), flat_rows))
        manifest["files"].append(write_jsonl(os.path.join(args.out_dir, f"tree5_{tag}-train.jsonl"), tree_rows))
        manifest["files"].append(write_jsonl(os.path.join(args.out_dir, f"tree5_oos625_{tag}-train.jsonl"), tree_oos625))

    for sp_short, sp_full in [("val", "validation"), ("test", "test")]:
        f_eval = [
            {"id": r["id"], "task": "flat151_closed", "prompt": make_flat_closed_prompt(alpha_str, r["text"]),
             "answer": r["intent"], "domain": r["domain"]}
            for r in splits[sp_full]
        ]
        manifest["files"].append(write_jsonl(os.path.join(args.out_dir, f"flat-{sp_short}.jsonl"), f_eval))

    tree_val = []
    for r in splits["validation"]:
        l1_ans = "K" if r["domain"] == "out_of_scope" else L1_LETTERS[DOMAIN_ORDER.index(r["domain"])]
        tree_val.append({"id": r["id"], "task": "L1_domain", "prompt": make_l1_prompt(r["text"]), "answer": l1_ans, "domain": r["domain"], "intent": r["intent"]})
        if r["domain"] != "out_of_scope":
            tree_val.append({"id": r["id"], "task": f"L2_{r['domain']}", "prompt": make_l2_prompt(r["domain"], sorted(domains[r["domain"]]), r["text"]), "answer": r["intent"], "domain": r["domain"], "intent": r["intent"]})
    manifest["files"].append(write_jsonl(os.path.join(args.out_dir, "tree-val.jsonl"), tree_val))

    mpath = os.path.join(args.out_dir, "data_manifest.json")
    with open(mpath, "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2); f.write("\n")
    print(f"Wrote {len(manifest['files'])} closed-set alphabetical CLINC150 files to {args.out_dir}")


if __name__ == "__main__":
    main()
