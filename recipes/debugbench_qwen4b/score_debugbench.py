#!/usr/bin/env python3
"""
DebugBench 19-class closed-set scorer, validation-only Stage-1 gate checker, and a quick
paired-bootstrap table (Markdown + JSON).
The published tables are produced by scripts/make_all_tables.py; the table mode below is a quick look at the end of a training run.
"""
import argparse, json, os, random

# Letter index -> coarse category index (0=clean, 1=syntax[1..7], 2=reference[8..11], 3=logic[12..15], 4=multiple[16..18])
IDX_TO_CAT = [0] + [1]*7 + [2]*4 + [3]*4 + [4]*3


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def tie_safe_ap(y_true, y_score):
    buckets = {}
    for y, s in zip(y_true, y_score):
        buckets.setdefault(s, [0, 0])
        buckets[s][0] += y
        buckets[s][1] += 1
    tot = sum(y_true)
    if tot == 0:
        return 0.0
    tp = seen = 0
    ap = 0.0
    for s in sorted(buckets.keys(), reverse=True):
        pos_b, n_b = buckets[s]
        tp += pos_b
        seen += n_b
        if pos_b > 0:
            ap += (pos_b / tot) * (tp / seen)
    return ap


def compute_metrics(rows):
    n = len(rows)
    g_idx = [ord(r["answer"]) - ord("A") for r in rows]
    p_idx = [ord(r["pred"]) - ord("A") for r in rows]

    top1 = sum(1 for g, p in zip(g_idx, p_idx) if g == p) / n
    cat_acc = sum(1 for g, p in zip(g_idx, p_idx) if IDX_TO_CAT[g] == IDX_TO_CAT[p]) / n

    # 19-class Macro F1 and 18-bug-only Macro F1
    f1s = []
    tp18 = fp18 = fn18 = 0
    for c in range(19):
        tp = sum(1 for g, p in zip(g_idx, p_idx) if g == c and p == c)
        fp = sum(1 for g, p in zip(g_idx, p_idx) if g != c and p == c)
        fn = sum(1 for g, p in zip(g_idx, p_idx) if g == c and p != c)
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        f1s.append(f1)
        if c >= 1:
            tp18 += tp; fp18 += fp; fn18 += fn
    mac19 = sum(f1s) / 19.0
    mac18 = sum(f1s[1:]) / 18.0
    mic18 = 2 * tp18 / (2 * tp18 + fp18 + fn18) if (2 * tp18 + fp18 + fn18) else 0.0

    # Bug detection recall & Clean specificity
    bug_tot = sum(1 for g in g_idx if g >= 1)
    bug_det = sum(1 for g, p in zip(g_idx, p_idx) if g >= 1 and p >= 1)
    cln_tot = sum(1 for g in g_idx if g == 0)
    cln_ok = sum(1 for g, p in zip(g_idx, p_idx) if g == 0 and p == 0)

    # Cross-category confusion rate among buggy items
    xcat_bug = sum(1 for g, p in zip(g_idx, p_idx) if g >= 1 and p >= 1 and IDX_TO_CAT[g] != IDX_TO_CAT[p]) / max(1, bug_tot)

    # 19-class Macro PR-AUC
    aps = [tie_safe_ap([1 if g == c else 0 for g in g_idx], [r["probs"][c] for r in rows]) for c in range(19)]
    mac_ap = sum(aps) / 19.0

    return {
        "n": n, "top1": top1, "cat_acc": cat_acc,
        "mac19": mac19, "mic18": mic18, "mac18": mac18,
        "mac_pr_auc": mac_ap,
        "bug_rec": bug_det / max(1, bug_tot),
        "clean_spec": cln_ok / max(1, cln_tot),
        "xcat_bug_rate": xcat_bug,
    }


def eval_gate(val_path, json_out=""):
    rows = load_jsonl(val_path)
    by_t = {}
    for r in rows:
        by_t.setdefault(r["task"], []).append(r)
    rep = {"val_path": val_path, "tasks": {}}
    print(f"\n=== VALIDATION-ONLY TREE GATE ({val_path}) ===")
    for t in sorted(by_t):
        rs = by_t[t]
        ok = sum(1 for r in rs if r["pred"] == r["answer"])
        acc = ok / len(rs)
        rep["tasks"][t] = {"correct": ok, "total": len(rs), "acc": acc}
        print(f"  {t:22s} | Acc = {acc*100:5.2f}% ({ok}/{len(rs)})")
    if json_out:
        os.makedirs(os.path.dirname(json_out), exist_ok=True)
        with open(json_out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(rep, f, indent=2); f.write("\n")
    return rep


def paired_bootstrap(flat_runs, tree_runs, n_boot=10000, seed=2026):
    rng = random.Random(seed)
    K = len(flat_runs)
    n = len(flat_runs[0])
    pre = []
    for fr, tr in zip(flat_runs, tree_runs):
        assert len(fr) == n and len(tr) == n
        fg = [ord(r["answer"]) - ord("A") for r in fr]
        fp = [ord(r["pred"]) - ord("A") for r in fr]
        tp = [ord(r["pred"]) - ord("A") for r in tr]
        pre.append((fg, fp, tp))

    metrics = ["top1", "cat_acc", "mac19", "mic18", "mac18", "bug_rec", "clean_spec", "xcat_bug_rate"]
    deltas = {m: [] for m in metrics}
    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        acc = {m: 0.0 for m in metrics}
        for (g_all, fp_all, tp_all) in pre:
            # Fast single-pass counts
            f_ok = t_ok = f_cat = t_cat = 0
            bug_n = cln_n = f_bd = t_bd = f_ck = t_ck = f_xc = t_xc = 0
            ftp = [0]*19; ffp = [0]*19; ffn = [0]*19
            ttp = [0]*19; tfp = [0]*19; tfn = [0]*19
            for i in idxs:
                g = g_all[i]; fp = fp_all[i]; tp = tp_all[i]
                cg = IDX_TO_CAT[g]
                if fp == g: f_ok += 1; ftp[g] += 1
                else: ffn[g] += 1; ffp[fp] += 1
                if tp == g: t_ok += 1; ttp[g] += 1
                else: tfn[g] += 1; tfp[tp] += 1
                if IDX_TO_CAT[fp] == cg: f_cat += 1
                if IDX_TO_CAT[tp] == cg: t_cat += 1
                if g >= 1:
                    bug_n += 1
                    if fp >= 1:
                        f_bd += 1
                        if IDX_TO_CAT[fp] != cg: f_xc += 1
                    if tp >= 1:
                        t_bd += 1
                        if IDX_TO_CAT[tp] != cg: t_xc += 1
                else:
                    cln_n += 1
                    if fp == 0: f_ck += 1
                    if tp == 0: t_ck += 1

            acc["top1"] += (t_ok - f_ok) / n
            acc["cat_acc"] += (t_cat - f_cat) / n
            acc["bug_rec"] += (t_bd - f_bd) / max(1, bug_n)
            acc["clean_spec"] += (t_ck - f_ck) / max(1, cln_n)
            acc["xcat_bug_rate"] += (t_xc - f_xc) / max(1, bug_n)

            ff1 = [(2*ftp[c]/(2*ftp[c]+ffp[c]+ffn[c])) if (2*ftp[c]+ffp[c]+ffn[c]) else 0.0 for c in range(19)]
            tf1 = [(2*ttp[c]/(2*ttp[c]+tfp[c]+tfn[c])) if (2*ttp[c]+tfp[c]+tfn[c]) else 0.0 for c in range(19)]
            acc["mac19"] += (sum(tf1) - sum(ff1)) / 19.0
            acc["mac18"] += (sum(tf1[1:]) - sum(ff1[1:])) / 18.0
            ft18, ffp18, ffn18 = sum(ftp[1:]), sum(ffp[1:]), sum(ffn[1:])
            tt18, tfp18, tfn18 = sum(ttp[1:]), sum(tfp[1:]), sum(tfn[1:])
            fmic = 2*ft18 / (2*ft18 + ffp18 + ffn18) if (2*ft18 + ffp18 + ffn18) else 0.0
            tmic = 2*tt18 / (2*tt18 + tfp18 + tfn18) if (2*tt18 + tfp18 + tfn18) else 0.0
            acc["mic18"] += tmic - fmic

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
    ap.add_argument("--pred", default="")
    ap.add_argument("--label", default="")
    ap.add_argument("--json_out", default="")
    ap.add_argument("--pred_dir", default="")
    ap.add_argument("--out_dir", default="")
    ap.add_argument("--n_boot", type=int, default=10000)
    args = ap.parse_args()

    if args.mode == "gate":
        eval_gate(args.pred, args.json_out)
        return

    if args.mode == "single":
        r = compute_metrics(load_jsonl(args.pred))
        print(f"\n=== {args.label} ===")
        print(
            f"  Top1={r['top1']*100:.2f}% | Cat5Acc={r['cat_acc']*100:.2f}% | MacF1(19)={r['mac19']*100:.2f}% | "
            f"Bug18(Mic/Mac)={r['mic18']*100:.2f}/{r['mac18']*100:.2f} | MacPR-AUC={r['mac_pr_auc']*100:.2f}% | "
            f"BugRec={r['bug_rec']*100:.2f}% | ClnSpec={r['clean_spec']*100:.2f}% | XCatBugErr={r['xcat_bug_rate']*100:.2f}%"
        )
        if args.json_out:
            os.makedirs(os.path.dirname(args.json_out), exist_ok=True)
            with open(args.json_out, "w", encoding="utf-8", newline="\n") as f:
                json.dump(r, f, indent=2); f.write("\n")
        return

    os.makedirs(args.out_dir, exist_ok=True)
    summary = {}
    md = ["# DebugBench 19-Class Closed-Set Code Defect Diagnosis (Qwen3.5-4B, Slug-Grouped Zero Leakage)\n"]
    hdr = (
        "| Run / Model | Total Steps | Top-1 (19) | Cat5 Acc | Mac-F1 (19) | Bug18 Mic/Mac | Mac PR-AUC | BugRec | ClnSpec | XCatErr |\n"
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    )

    def row_md(name, steps, r):
        return (
            f"| {name} | {steps} | {r['top1']*100:.2f}% | {r['cat_acc']*100:.2f}% | "
            f"{r['mac19']*100:.2f}% | {r['mic18']*100:.2f} / {r['mac18']*100:.2f} | "
            f"{r['mac_pr_auc']*100:.2f}% | {r['bug_rec']*100:.2f}% | {r['clean_spec']*100:.2f}% | {r['xcat_bug_rate']*100:.2f}% |"
        )

    def mean_m(lst):
        ks = ["top1", "cat_acc", "mac19", "mic18", "mac18", "mac_pr_auc", "bug_rec", "clean_spec", "xcat_bug_rate"]
        return {k: sum(d[k] for _, d in lst) / len(lst) for k in ks}

    zs_p = os.path.join(args.pred_dir, "zeroshot-test.jsonl")
    if os.path.exists(zs_p):
        summary["zeroshot"] = compute_metrics(load_jsonl(zs_p))

    for bench_key, prefix, tags, steps, title in [
        ("bench_25pct", "25", ["s0", "s1", "s2"], 120, "25% Low-Resource (3 Disjoint Slug Subsets, Mirrored 60+60 = 120 Steps)"),
        ("bench_100pct", "100", ["seed42", "seed43", "seed44"], 400, "100% Full Train (3 Seeds, Mirrored 180+220 = 400 Steps)"),
    ]:
        fp_list, tp_list, f_res, t_res = [], [], [], []
        for tag in tags:
            fp = os.path.join(args.pred_dir, f"flat{prefix}_{tag}-test.jsonl")
            tp = os.path.join(args.pred_dir, f"skip{prefix}_{tag}-test.jsonl")
            if os.path.exists(fp) and os.path.exists(tp):
                fr, tr = load_jsonl(fp), load_jsonl(tp)
                fp_list.append(fr); tp_list.append(tr)
                f_res.append((tag, compute_metrics(fr)))
                t_res.append((tag, compute_metrics(tr)))
        if not fp_list:
            continue
        f_mean, t_mean = mean_m(f_res), mean_m(t_res)
        boot = paired_bootstrap(fp_list, tp_list, n_boot=args.n_boot)
        summary[bench_key] = {
            "total_steps": steps, "flat": dict(f_res), "tree_skip": dict(t_res),
            "flat_mean": f_mean, "tree_skip_mean": t_mean, "paired_bootstrap": boot,
        }
        md.append(f"\n## {title}\n")
        md.append(hdr)
        if "zeroshot" in summary:
            md.append(row_md("Zero-Shot Qwen3.5-4B", 0, summary["zeroshot"]))
        for tag, r in f_res:
            md.append(row_md(f"Flat->Flat {prefix}% ({tag})", steps, r))
        md.append(row_md(f"**Flat->Flat {prefix}% MEAN**", steps, f_mean))
        for tag, r in t_res:
            md.append(row_md(f"Tree->Skip {prefix}% ({tag})", steps, r))
        md.append(row_md(f"**Tree->Skip {prefix}% MEAN**", steps, t_mean))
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
