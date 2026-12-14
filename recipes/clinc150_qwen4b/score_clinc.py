#!/usr/bin/env python3
"""
CLINC150 metrics, validation-only Stage-1 gate check, cross-domain confusion rate, and a
quick paired-bootstrap table in Markdown.
The published tables are produced by scripts/make_all_tables.py; the table mode below is a quick look at the end of a training run.
"""
import argparse, json, os, random


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def build_intent_to_domain(domains_json):
    dom = json.load(open(domains_json, encoding="utf-8"))
    i2d = {}
    for d, intents in dom.items():
        for it in intents:
            i2d[it] = d
    i2d["oos"] = "out_of_scope"
    return i2d


def compute_clinc_metrics(rows, i2d):
    n = len(rows)
    all_ok = sum(1 for r in rows if r["pred"] == r["answer"])
    in_rows = [r for r in rows if r["answer"] != "oos"]
    oos_rows = [r for r in rows if r["answer"] == "oos"]

    in_ok = sum(1 for r in in_rows if r["pred"] == r["answer"])
    # Cross-domain confusion among in-scope errors (predicted a valid in-scope intent in WRONG domain)
    in_errs = [r for r in in_rows if r["pred"] != r["answer"]]
    xdom_err = sum(
        1 for r in in_errs
        if r["pred"] in i2d and r["pred"] != "oos" and i2d[r["pred"]] != r["domain"]
    )
    false_oos = sum(1 for r in in_errs if r["pred"] == "oos")
    same_dom_err = sum(
        1 for r in in_errs
        if r["pred"] in i2d and i2d[r["pred"]] == r["domain"]
    )
    invalid_pred = sum(1 for r in rows if r["pred"] not in i2d)

    # 150-class In-Scope Macro-F1
    intents150 = sorted(k for k in i2d if k != "oos")
    tp_c = {k: 0 for k in intents150}
    fp_c = {k: 0 for k in intents150}
    fn_c = {k: 0 for k in intents150}
    for r in rows:
        g, p = r["answer"], r["pred"]
        if g != "oos" and p == g:
            tp_c[g] += 1
        else:
            if g != "oos":
                fn_c[g] += 1
            if p in fp_c:
                fp_c[p] += 1
    f1s = [
        (2 * tp_c[k] / (2 * tp_c[k] + fp_c[k] + fn_c[k])) if (2 * tp_c[k] + fp_c[k] + fn_c[k]) else 0.0
        for k in intents150
    ]
    in_mac_f1 = sum(f1s) / len(intents150)

    # OOS Recall / Precision / F1
    oos_tp = sum(1 for r in rows if r["answer"] == "oos" and r["pred"] == "oos")
    oos_fp = sum(1 for r in rows if r["answer"] != "oos" and r["pred"] == "oos")
    oos_fn = sum(1 for r in rows if r["answer"] == "oos" and r["pred"] != "oos")
    oos_rec = oos_tp / (oos_tp + oos_fn) if (oos_tp + oos_fn) else 0.0
    oos_prec = oos_tp / (oos_tp + oos_fp) if (oos_tp + oos_fp) else 0.0
    oos_f1 = 2 * oos_prec * oos_rec / (oos_prec + oos_rec) if (oos_prec + oos_rec) else 0.0

    return {
        "n": n,
        "all_acc": all_ok / n,
        "in_acc": in_ok / len(in_rows),
        "in_mac_f1": in_mac_f1,
        "oos_rec": oos_rec,
        "oos_prec": oos_prec,
        "oos_f1": oos_f1,
        "xdom_rate_all_in": xdom_err / len(in_rows),
        "xdom_err_cnt": xdom_err,
        "same_dom_err_cnt": same_dom_err,
        "false_oos_cnt": false_oos,
        "invalid_cnt": invalid_pred,
    }


def eval_gate(val_path, json_out=""):
    rows = load_jsonl(val_path)
    l1 = [r for r in rows if r["task"] == "L1_domain"]
    l2 = [r for r in rows if r["task"].startswith("L2_")]
    l1_acc = sum(1 for r in l1 if r["pred"] == r["answer"]) / len(l1)
    l2_acc = sum(1 for r in l2 if r["pred"] == r["answer"]) / len(l2)
    # L1 OOS F1 (answer == 'K')
    tp = sum(1 for r in l1 if r["answer"] == "K" and r["pred"] == "K")
    fp = sum(1 for r in l1 if r["answer"] != "K" and r["pred"] == "K")
    fn = sum(1 for r in l1 if r["answer"] == "K" and r["pred"] != "K")
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    rep = {
        "val_path": val_path,
        "l1_acc": l1_acc, "l1_oos_rec": rec, "l1_oos_prec": prec, "l1_oos_f1": f1,
        "l2_acc": l2_acc, "passed": (l1_acc >= 0.85 and l2_acc >= 0.85),
    }
    print(f"\n=== VALIDATION-ONLY TREE GATE ({val_path}) ===")
    print(f"  L1 11-way Domain Acc = {l1_acc*100:.2f}% | L1 OOS Rec={rec*100:.1f}% Prec={prec*100:.1f}% F1={f1*100:.1f}%")
    print(f"  L2 15-way Intra-Domain Acc = {l2_acc*100:.2f}% | Gate (>=85% both): {'PASSED' if rep['passed'] else 'FAILED'}")
    if json_out:
        os.makedirs(os.path.dirname(json_out), exist_ok=True)
        with open(json_out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(rep, f, indent=2); f.write("\n")
    return rep


def paired_bootstrap(flat_preds, tree_preds, i2d, n_boot=10000, seed=2026):
    rng = random.Random(seed)
    K = len(flat_preds)
    n = len(flat_preds[0])
    # Precompute fast per-item arrays for exact-match metrics; full macro-F1 via exact counts per bootstrap
    # Fast vectorization for all_acc, in_acc, oos_f1, xdom_rate, in_mac_f1
    intents = sorted(k for k in i2d if k != "oos")
    it2idx = {k: i for i, k in enumerate(intents)}
    pre = []
    for fr, tr in zip(flat_preds, tree_preds):
        assert len(fr) == n and len(tr) == n
        f_ok = [1 if r["pred"] == r["answer"] else 0 for r in fr]
        t_ok = [1 if r["pred"] == r["answer"] else 0 for r in tr]
        is_in = [1 if r["answer"] != "oos" else 0 for r in fr]
        f_xd = [1 if (r["answer"] != "oos" and r["pred"] != r["answer"] and r["pred"] in i2d and r["pred"] != "oos" and i2d[r["pred"]] != r["domain"]) else 0 for r in fr]
        t_xd = [1 if (r["answer"] != "oos" and r["pred"] != r["answer"] and r["pred"] in i2d and r["pred"] != "oos" and i2d[r["pred"]] != r["domain"]) else 0 for r in tr]
        f_oos = [1 if r["pred"] == "oos" else 0 for r in fr]
        t_oos = [1 if r["pred"] == "oos" else 0 for r in tr]
        g_idx = [it2idx.get(r["answer"], -1) for r in fr]
        fp_idx = [it2idx.get(r["pred"], -1) for r in fr]
        tp_idx = [it2idx.get(r["pred"], -1) for r in tr]
        pre.append((f_ok, t_ok, is_in, f_xd, t_xd, f_oos, t_oos, g_idx, fp_idx, tp_idx))

    metrics = ["all_acc", "in_acc", "in_mac_f1", "oos_rec", "oos_f1", "xdom_rate_all_in"]
    deltas = {m: [] for m in metrics}
    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        acc = {m: 0.0 for m in metrics}
        for (f_ok, t_ok, is_in, f_xd, t_xd, f_oos, t_oos, g_idx, fp_idx, tp_idx) in pre:
            n_in = sum(is_in[i] for i in idxs)
            n_oos = n - n_in
            acc["all_acc"] += (sum(t_ok[i] - f_ok[i] for i in idxs)) / n
            acc["in_acc"] += (sum((t_ok[i] - f_ok[i]) for i in idxs if is_in[i])) / max(1, n_in)
            acc["xdom_rate_all_in"] += (sum(t_xd[i] - f_xd[i] for i in idxs)) / max(1, n_in)

            # OOS F1 / Rec
            ft = sum(1 for i in idxs if not is_in[i] and f_oos[i])
            ffp = sum(1 for i in idxs if is_in[i] and f_oos[i])
            ffn = n_oos - ft
            tt = sum(1 for i in idxs if not is_in[i] and t_oos[i])
            tfp = sum(1 for i in idxs if is_in[i] and t_oos[i])
            tfn = n_oos - tt
            acc["oos_rec"] += (tt - ft) / max(1, n_oos)
            f_of1 = 2 * ft / (2 * ft + ffp + ffn) if (2 * ft + ffp + ffn) else 0.0
            t_of1 = 2 * tt / (2 * tt + tfp + tfn) if (2 * tt + tfp + tfn) else 0.0
            acc["oos_f1"] += t_of1 - f_of1

            # 150-class Macro F1
            ftp = [0]*150; ffp_c = [0]*150; ffn_c = [0]*150
            ttp = [0]*150; tfp_c = [0]*150; tfn_c = [0]*150
            for i in idxs:
                g = g_idx[i]; fp = fp_idx[i]; tp = tp_idx[i]
                if g >= 0 and fp == g: ftp[g] += 1
                else:
                    if g >= 0: ffn_c[g] += 1
                    if fp >= 0: ffp_c[fp] += 1
                if g >= 0 and tp == g: ttp[g] += 1
                else:
                    if g >= 0: tfn_c[g] += 1
                    if tp >= 0: tfp_c[tp] += 1
            f_mf1 = sum((2*ftp[c]/(2*ftp[c]+ffp_c[c]+ffn_c[c])) if (2*ftp[c]+ffp_c[c]+ffn_c[c]) else 0.0 for c in range(150)) / 150.0
            t_mf1 = sum((2*ttp[c]/(2*ttp[c]+tfp_c[c]+tfn_c[c])) if (2*ttp[c]+tfp_c[c]+tfn_c[c]) else 0.0 for c in range(150)) / 150.0
            acc["in_mac_f1"] += t_mf1 - f_mf1

        for m in metrics:
            deltas[m].append(acc[m] / K)

    out = {}
    for m in metrics:
        arr = sorted(deltas[m])
        lo, hi = arr[int(0.025 * n_boot)], arr[int(0.975 * n_boot)]
        mean = sum(arr) / n_boot
        p_pos = sum(1 for x in arr if x <= 0.0) / n_boot
        p_neg = sum(1 for x in arr if x >= 0.0) / n_boot
        out[m] = {"mean_delta": mean, "ci95": [lo, hi], "p_two_sided": min(1.0, 2.0 * min(p_pos, p_neg))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["single", "gate", "tables"])
    ap.add_argument("--domains_json", required=True)
    ap.add_argument("--pred", default="")
    ap.add_argument("--label", default="")
    ap.add_argument("--json_out", default="")
    ap.add_argument("--pred_dir", default="")
    ap.add_argument("--out_dir", default="")
    ap.add_argument("--n_boot", type=int, default=10000)
    args = ap.parse_args()
    i2d = build_intent_to_domain(args.domains_json)

    if args.mode == "gate":
        eval_gate(args.pred, args.json_out)
        return

    if args.mode == "single":
        res = compute_clinc_metrics(load_jsonl(args.pred), i2d)
        print(f"\n=== {args.label} ===")
        print(
            f"  AllAcc={res['all_acc']*100:.2f}% | InScopeAcc={res['in_acc']*100:.2f}% | "
            f"InScopeMacF1={res['in_mac_f1']*100:.2f}% | OOS Rec={res['oos_rec']*100:.2f}% Prec={res['oos_prec']*100:.2f}% F1={res['oos_f1']*100:.2f}% | "
            f"XDomErr={res['xdom_rate_all_in']*100:.2f}% ({res['xdom_err_cnt']}) | Invalid={res['invalid_cnt']}"
        )
        if args.json_out:
            os.makedirs(os.path.dirname(args.json_out), exist_ok=True)
            with open(args.json_out, "w", encoding="utf-8", newline="\n") as f:
                json.dump(res, f, indent=2); f.write("\n")
        return

    # tables mode
    os.makedirs(args.out_dir, exist_ok=True)
    tags = ["s0", "s1", "s2"]
    f_preds, t_preds, f_res, t_res = [], [], [], []
    for tag in tags:
        fp = os.path.join(args.pred_dir, f"flat5_{tag}-test.jsonl")
        tp = os.path.join(args.pred_dir, f"skip5_{tag}-test.jsonl")
        if os.path.exists(fp) and os.path.exists(tp):
            fr, tr = load_jsonl(fp), load_jsonl(tp)
            f_preds.append(fr); t_preds.append(tr)
            f_res.append((tag, compute_clinc_metrics(fr, i2d)))
            t_res.append((tag, compute_clinc_metrics(tr, i2d)))

    def mean_m(lst):
        keys = ["all_acc", "in_acc", "in_mac_f1", "oos_rec", "oos_prec", "oos_f1", "xdom_rate_all_in"]
        return {k: sum(d[k] for _, d in lst) / len(lst) for k in keys}

    f_mean = mean_m(f_res)
    t_mean = mean_m(t_res)
    boot = paired_bootstrap(f_preds, t_preds, i2d, n_boot=args.n_boot)

    summary = {
        "total_steps": 240,
        "flat": dict(f_res), "tree_skip": dict(t_res),
        "flat_mean": f_mean, "tree_skip_mean": t_mean,
        "paired_bootstrap": boot,
    }
    zs_p = os.path.join(args.pred_dir, "zeroshot-test.jsonl")
    if os.path.exists(zs_p):
        summary["zeroshot"] = compute_clinc_metrics(load_jsonl(zs_p), i2d)

    def row_md(name, steps, r):
        return (
            f"| {name} | {steps} | {r['all_acc']*100:.2f}% | {r['in_acc']*100:.2f}% | "
            f"{r['in_mac_f1']*100:.2f}% | {r['oos_rec']*100:.2f}% | {r['oos_prec']*100:.2f}% | "
            f"{r['oos_f1']*100:.2f}% | {r['xdom_rate_all_in']*100:.2f}% |"
        )

    md = [
        "# CLINC150 5-Shot Low-Resource (151 Classes, Qwen3.5-4B, 3 Subsets, Mirrored 120+120 = 240 Steps)\n",
        "| Run / Model | Total Steps | All Acc (5500) | In-Scope Acc (4500) | In-Scope Mac-F1 (150) | OOS Rec | OOS Prec | OOS F1 | Cross-Domain Err |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    if "zeroshot" in summary:
        md.append(row_md("Zero-Shot Qwen3.5-4B", 0, summary["zeroshot"]))
    for tag, r in f_res:
        md.append(row_md(f"Flat->Flat 5-shot ({tag})", 240, r))
    md.append(row_md("**Flat->Flat 5-shot MEAN**", 240, f_mean))
    for tag, r in t_res:
        md.append(row_md(f"Tree->Skip 5-shot ({tag})", 240, r))
    md.append(row_md("**Tree->Skip 5-shot MEAN**", 240, t_mean))
    md.append("\n### Paired Bootstrap Delta (Tree->Skip minus Flat->Flat, 10,000 resamples)\n")
    md.append("| Metric | Mean Delta (pp) | 95% CI (pp) | Two-Sided p |")
    md.append("| :--- | :---: | :---: | :---: |")
    for m, st in boot.items():
        md.append(f"| {m} | {st['mean_delta']*100:+.2f} | [{st['ci95'][0]*100:+.2f}, {st['ci95'][1]*100:+.2f}] | {st['p_two_sided']:.4f} |")

    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=2); f.write("\n")
    with open(os.path.join(args.out_dir, "tables.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
