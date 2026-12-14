#!/usr/bin/env python3
"""
Single-Factor Dirty-Node Ablation Builder for LexGLUE / UNFAIR-ToS.

Splits the composite "OR" gate K3_liability_bind ([0, 4]: Limitation of liability OR Contract by using)
into two semantically pure single-concept L1 gates:
  - K3_liability ([0]): Limitation of liability (pure leaf, no L2 needed)
  - K4_bind ([4]):      Contract by using (pure leaf, no L2 needed)
while keeping K1_dispute ([5, 6, 7]) and K2_unilateral ([1, 2, 3]) identical,
keeping the exact same 1:3 L1 positive:negative ratio and total L1 budget (~3,360 rows for 100%, ~880 for 20%).
"""
import argparse, hashlib, json, os, random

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

GROUPS_CLEAN4 = {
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
    "K3_liability": {
        "ids": [0],
        "q": "Does the following Terms of Service clause disclaim, cap, or limit the provider's liability for damages?",
        "l2_q": None,
    },
    "K4_bind": {
        "ids": [4],
        "q": "Does the following Terms of Service clause bind the user to the contract or terms merely by using or accessing the service?",
        "l2_q": None,
    },
}


def make_l1_prompt(gkey: str, text: str) -> str:
    return f"{GROUPS_CLEAN4[gkey]['q']}\nClause: \"{text.strip()}\"\n\nA. Yes\nB. No\n\nAnswer with a single letter (A or B):"


def make_l2_prompt(gkey: str, text: str) -> str:
    ids = GROUPS_CLEAN4[gkey]["ids"]
    letters = [chr(ord("A") + i) for i in range(len(ids))]
    opts = [f"{letters[i]}. {LABELS[cid][0]} ({LABELS[cid][1]})" for i, cid in enumerate(ids)]
    rng = f"A-{letters[-1]}" if len(letters) > 2 else "A or B"
    return f"{GROUPS_CLEAN4[gkey]['l2_q']}\nClause: \"{text.strip()}\"\n\nOptions:\n" + "\n".join(opts) + f"\n\nAnswer with a single letter ({rng}):"


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    h = hashlib.sha256(open(path, "rb").read()).hexdigest()
    return {"path": os.path.basename(path), "rows": len(rows), "sha256": h}


def build_tree4(sub_train, l1_target_pos, l2_target, seed):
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
    for gkey, gcfg in GROUPS_CLEAN4.items():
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
        if len(ids) > 1:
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
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--subsets_dir", required=True)
    args = ap.parse_args()

    train = [json.loads(l) for l in open(os.path.join(args.data_dir, "train.jsonl"), encoding="utf-8") if l.strip()]
    val = [json.loads(l) for l in open(os.path.join(args.data_dir, "validation.jsonl"), encoding="utf-8") if l.strip()]
    by_id = {x["id"]: x for x in train}

    # Validation tree4 rows
    val_rows = []
    for gkey, gcfg in GROUPS_CLEAN4.items():
        gset = set(gcfg["ids"])
        for x in val:
            ans = "A" if any(c in gset for c in x["labels"]) else "B"
            val_rows.append({"id": x["id"], "task": f"L1_{gkey}", "k": 2, "prompt": make_l1_prompt(gkey, x["text"]), "answer": ans, "valid_answers": [ans], "labels": x["labels"]})
    for gkey, gcfg in GROUPS_CLEAN4.items():
        ids = gcfg["ids"]
        if len(ids) <= 1:
            continue
        for x in val:
            hits = [c for c in x["labels"] if c in ids]
            if hits:
                va = [chr(ord("A") + ids.index(c)) for c in hits]
                val_rows.append({"id": x["id"], "task": f"L2_{gkey}", "k": len(ids), "prompt": make_l2_prompt(gkey, x["text"]), "answer": va[0], "valid_answers": va, "labels": x["labels"]})

    # 100% clean4: 4 gates x 210 pos x 4 = 3360 L1 + L2_K1/K2
    t4_100 = build_tree4(train, l1_target_pos=210, l2_target=120, seed=3002)

    # 20% s0 clean4: 4 gates x 55 pos x 4 = 880 L1 + L2_K1/K2
    s0_ids = json.load(open(os.path.join(args.subsets_dir, "unfair_tos_20pct_s0_orig1108.json"), encoding="utf-8"))
    sub_s0 = [by_id[i] for i in s0_ids]
    t4_20_s0 = build_tree4(sub_s0, l1_target_pos=55, l2_target=35, seed=3012)

    info = [
        write_jsonl(os.path.join(args.data_dir, "tree4-val.jsonl"), val_rows),
        write_jsonl(os.path.join(args.data_dir, "tree4_100-train.jsonl"), t4_100),
        write_jsonl(os.path.join(args.data_dir, "tree4_20_s0-train.jsonl"), t4_20_s0),
    ]
    with open(os.path.join(args.data_dir, "tree4_manifest.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"files": info}, f, indent=2)
        f.write("\n")
    for x in info:
        print(f"Wrote {x['path']}: rows={x['rows']} sha256={x['sha256'][:16]}...")


if __name__ == "__main__":
    main()
