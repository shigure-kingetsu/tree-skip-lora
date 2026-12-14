#!/usr/bin/env python3
"""
Quick-look paired bootstrap and Markdown tables printed at the end of a training run.
Reads only saved prediction JSONL files (preds/) and writes:
  - results/summary.json
  - results/tables.md
Covers the Flat / Tree pairs that run_all.sh trains (20% subsets s0-s2, 100% seeds 42-44); it knows
nothing about the RebalFlat arm, subsets s3-s4 or the extra seeds.
The published tables are produced by scripts/make_all_tables.py; the table mode below is a quick look at the end of a training run.
"""
import argparse, json, os, random
from score_lexglue import eval_flat9_dict, compute_metrics, tune_thresholds_on_val, tie_safe_ap


def load_preds(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def paired_bootstrap_delta(flat_runs, tree_runs, n_boot=10000, seed=2026):
    """
    Paired bootstrap over test clauses (n=1,607) across K paired runs (3 subsets or 3 seeds).
    For each bootstrap resample of clause indices I, computes mean(Tree_k(I) - Flat_k(I)) across k=1..K.
    Returns mean delta, 95% CI [lo, hi], and two-sided bootstrap p-value for each metric.
    """
    rng = random.Random(seed)
    K = len(flat_runs)
    assert K == len(tree_runs) and K > 0

    # Precompute per-run per-clause binary/set predictions under val-tuned thresholds
    pre = []
    n_test = None
    for (fv, ft), (tv, tt) in zip(flat_runs, tree_runs):
        f_vr, f_tr = load_preds(fv), load_preds(ft)
        t_vr, t_tr = load_preds(tv), load_preds(tt)
        assert len(f_tr) == len(t_tr)
        n_test = len(f_tr)
        gold = [set(r["labels"]) for r in f_tr]

        f_gt, f_pt = tune_thresholds_on_val(f_vr)
        t_gt, t_pt = tune_thresholds_on_val(t_vr)

        f_top1 = [1 if r["pred"] in (r.get("valid_answers") or [r["answer"]]) else 0 for r in f_tr]
        t_top1 = [1 if r["pred"] in (r.get("valid_answers") or [r["answer"]]) else 0 for r in t_tr]

        f_arg = [set() if r["pred"] == "A" else {ord(r["pred"]) - ord("B")} for r in f_tr]
        t_arg = [set() if r["pred"] == "A" else {ord(r["pred"]) - ord("B")} for r in t_tr]

        f_gset = [{c for c in range(8) if r["probs"][c + 1] >= f_gt} for r in f_tr]
        t_gset = [{c for c in range(8) if r["probs"][c + 1] >= t_gt} for r in t_tr]

        f_pset = [{c for c in range(8) if r["probs"][c + 1] >= f_pt[c]} for r in f_tr]
        t_pset = [{c for c in range(8) if r["probs"][c + 1] >= t_pt[c]} for r in t_tr]

        pre.append((gold, f_top1, t_top1, f_arg, t_arg, f_gset, t_gset, f_pset, t_pset))

    metric_names = [
        "test_top1", "arg_mic8", "arg_mac8",
        "glob_mic8", "glob_mac8", "percls_mic8", "percls_mac8",
        "lex9_mic", "lex9_mac", "unfair_rec", "clean_spec",
    ]
    deltas = {m: [] for m in metric_names}

    for _ in range(n_boot):
        idxs = [rng.randrange(n_test) for _ in range(n_test)]
        acc = {m: 0.0 for m in metric_names}
        for (gold, f_t1, t_t1, f_arg, t_arg, f_gs, t_gs, f_ps, t_ps) in pre:
            g_sub = [gold[i] for i in idxs]
            acc["test_top1"] += (sum(t_t1[i] for i in idxs) - sum(f_t1[i] for i in idxs)) / n_test

            fa = compute_metrics(g_sub, [f_arg[i] for i in idxs])
            ta = compute_metrics(g_sub, [t_arg[i] for i in idxs])
            acc["arg_mic8"] += ta["mic8"] - fa["mic8"]
            acc["arg_mac8"] += ta["mac8"] - fa["mac8"]

            fg = compute_metrics(g_sub, [f_gs[i] for i in idxs])
            tg = compute_metrics(g_sub, [t_gs[i] for i in idxs])
            acc["glob_mic8"] += tg["mic8"] - fg["mic8"]
            acc["glob_mac8"] += tg["mac8"] - fg["mac8"]
            acc["unfair_rec"] += tg["unfair_rec"] - fg["unfair_rec"]
            acc["clean_spec"] += tg["clean_spec"] - fg["clean_spec"]

            fp = compute_metrics(g_sub, [f_ps[i] for i in idxs])
            tp = compute_metrics(g_sub, [t_ps[i] for i in idxs])
            acc["percls_mic8"] += tp["mic8"] - fp["mic8"]
            acc["percls_mac8"] += tp["mac8"] - fp["mac8"]
            acc["lex9_mic"] += tp["mic9"] - fp["mic9"]
            acc["lex9_mac"] += tp["mac9"] - fp["mac9"]

        for m in metric_names:
            deltas[m].append(acc[m] / K)

    out = {}
    for m in metric_names:
        arr = sorted(deltas[m])
        lo = arr[int(0.025 * n_boot)]
        hi = arr[int(0.975 * n_boot)]
        mean = sum(arr) / n_boot
        p_pos = sum(1 for x in arr if x <= 0.0) / n_boot
        p_neg = sum(1 for x in arr if x >= 0.0) / n_boot
        pval = min(1.0, 2.0 * min(p_pos, p_neg))
        out[m] = {"mean_delta": mean, "ci95": [lo, hi], "p_two_sided": pval}
    return out


def format_row_md(name, steps, r):
    return (
        f"| {name} | {steps} | {r['val_top1']*100:.2f} / {r['test_top1']*100:.2f} | "
        f"{r['argmax']['mic8']*100:.2f} / {r['argmax']['mac8']*100:.2f} | "
        f"{r['glob_val_t']['mic8']*100:.2f} / {r['glob_val_t']['mac8']*100:.2f} | "
        f"{r['per_cls_val_t']['mic8']*100:.2f} / {r['per_cls_val_t']['mac8']*100:.2f} | "
        f"{r['per_cls_val_t']['mic9']*100:.2f} / {r['per_cls_val_t']['mac9']*100:.2f} | "
        f"{r['mac_pr_auc']*100:.2f}% | {r['glob_val_t']['unfair_rec']*100:.2f}% | {r['glob_val_t']['clean_spec']*100:.2f}% |"
    )


def mean_dicts(dicts):
    def avg(fn): return sum(fn(d) for d in dicts) / len(dicts)
    return {
        "val_top1": avg(lambda d: d["val_top1"]),
        "test_top1": avg(lambda d: d["test_top1"]),
        "mac_pr_auc": avg(lambda d: d["mac_pr_auc"]),
        "argmax": {"mic8": avg(lambda d: d["argmax"]["mic8"]), "mac8": avg(lambda d: d["argmax"]["mac8"])},
        "glob_val_t": {
            "mic8": avg(lambda d: d["glob_val_t"]["mic8"]),
            "mac8": avg(lambda d: d["glob_val_t"]["mac8"]),
            "unfair_rec": avg(lambda d: d["glob_val_t"]["unfair_rec"]),
            "clean_spec": avg(lambda d: d["glob_val_t"]["clean_spec"]),
        },
        "per_cls_val_t": {
            "mic8": avg(lambda d: d["per_cls_val_t"]["mic8"]),
            "mac8": avg(lambda d: d["per_cls_val_t"]["mac8"]),
            "mic9": avg(lambda d: d["per_cls_val_t"]["mic9"]),
            "mac9": avg(lambda d: d["per_cls_val_t"]["mac9"]),
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--n_boot", type=int, default=10000)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    summary = {}
    md_lines = ["# Quick-look results of this training run (published tables: scripts/make_all_tables.py)\n"]

    hdr = (
        "| Run / Model | Total Steps | Val / Test Top-1 | Argmax 8-cls (Mic/Mac) | Glob-ValT 8-cls | "
        "PerCls-ValT 8-cls | LexGLUE 9-cls (PerCls) | Mac PR-AUC | UnfairRec | CleanSpec |\n"
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    )

    # Zero-shot if present
    zs_v = os.path.join(args.pred_dir, "zeroshot-val.jsonl")
    zs_t = os.path.join(args.pred_dir, "zeroshot-test.jsonl")
    if os.path.exists(zs_v) and os.path.exists(zs_t):
        summary["zeroshot"] = eval_flat9_dict(zs_v, zs_t)

    # Check 20% benchmark (3 fixed subsets s0, s1, s2)
    tags20 = ["s0", "s1", "s2"]
    f20_pairs, t20_pairs = [], []
    f20_res, t20_res = [], []
    for tag in tags20:
        fv = os.path.join(args.pred_dir, f"flat20_{tag}-val.jsonl")
        ft = os.path.join(args.pred_dir, f"flat20_{tag}-test.jsonl")
        tv = os.path.join(args.pred_dir, f"skip20_{tag}-val.jsonl")
        tt = os.path.join(args.pred_dir, f"skip20_{tag}-test.jsonl")
        if all(os.path.exists(x) for x in (fv, ft, tv, tt)):
            f20_pairs.append((fv, ft)); t20_pairs.append((tv, tt))
            f20_res.append((tag, eval_flat9_dict(fv, ft)))
            t20_res.append((tag, eval_flat9_dict(tv, tt)))

    if f20_pairs:
        boot20 = paired_bootstrap_delta(f20_pairs, t20_pairs, n_boot=args.n_boot)
        summary["bench_20pct"] = {
            "total_steps": 148,
            "flat": {k: v for k, v in f20_res},
            "tree_skip": {k: v for k, v in t20_res},
            "flat_mean": mean_dicts([v for _, v in f20_res]),
            "tree_skip_mean": mean_dicts([v for _, v in t20_res]),
            "paired_bootstrap": boot20,
        }
        md_lines.append(f"\n## Module A: 20% Low-Resource ({len(f20_res)} fixed subset(s) found, Mirrored 72+76 = 148 Steps)\n")
        md_lines.append(hdr)
        if "zeroshot" in summary:
            md_lines.append(format_row_md("Zero-Shot Saul-7B", 0, summary["zeroshot"]))
        for tag, r in f20_res:
            md_lines.append(format_row_md(f"Flat->Flat 20% ({tag})", 148, r))
        md_lines.append(format_row_md("**Flat->Flat 20% MEAN**", 148, summary["bench_20pct"]["flat_mean"]))
        for tag, r in t20_res:
            md_lines.append(format_row_md(f"Tree->Skip 20% ({tag})", 148, r))
        md_lines.append(format_row_md("**Tree->Skip 20% MEAN**", 148, summary["bench_20pct"]["tree_skip_mean"]))
        md_lines.append("\n### Paired Bootstrap Delta (Tree->Skip minus Flat->Flat, 10,000 resamples)\n")
        md_lines.append("| Metric | Mean Delta (pp) | 95% CI (pp) | Two-Sided p |")
        md_lines.append("| :--- | :---: | :---: | :---: |")
        for m, st in boot20.items():
            md_lines.append(f"| {m} | {st['mean_delta']*100:+.2f} | [{st['ci95'][0]*100:+.2f}, {st['ci95'][1]*100:+.2f}] | {st['p_two_sided']:.4f} |")

    # Check 100% benchmark (3 seeds: 42, 43, 44)
    seeds100 = ["42", "43", "44"]
    f100_pairs, t100_pairs = [], []
    f100_res, t100_res = [], []
    for sd in seeds100:
        fv = os.path.join(args.pred_dir, f"flat100_seed{sd}-val.jsonl")
        ft = os.path.join(args.pred_dir, f"flat100_seed{sd}-test.jsonl")
        tv = os.path.join(args.pred_dir, f"skip100_seed{sd}-val.jsonl")
        tt = os.path.join(args.pred_dir, f"skip100_seed{sd}-test.jsonl")
        if all(os.path.exists(x) for x in (fv, ft, tv, tt)):
            f100_pairs.append((fv, ft)); t100_pairs.append((tv, tt))
            f100_res.append((sd, eval_flat9_dict(fv, ft)))
            t100_res.append((sd, eval_flat9_dict(tv, tt)))

    if f100_pairs:
        boot100 = paired_bootstrap_delta(f100_pairs, t100_pairs, n_boot=args.n_boot)
        summary["bench_100pct"] = {
            "total_steps": 650,
            "flat": {k: v for k, v in f100_res},
            "tree_skip": {k: v for k, v in t100_res},
            "flat_mean": mean_dicts([v for _, v in f100_res]),
            "tree_skip_mean": mean_dicts([v for _, v in t100_res]),
            "paired_bootstrap": boot100,
        }
        md_lines.append(f"\n## Module B: 100% Full-Data ({len(f100_res)} seed(s) found, Mirrored 280+370 = 650 Steps)\n")
        md_lines.append(hdr)
        if "zeroshot" in summary:
            md_lines.append(format_row_md("Zero-Shot Saul-7B", 0, summary["zeroshot"]))
        for sd, r in f100_res:
            md_lines.append(format_row_md(f"Flat->Flat 100% (seed {sd})", 650, r))
        md_lines.append(format_row_md("**Flat->Flat 100% MEAN**", 650, summary["bench_100pct"]["flat_mean"]))
        for sd, r in t100_res:
            md_lines.append(format_row_md(f"Tree->Skip 100% (seed {sd})", 650, r))
        md_lines.append(format_row_md("**Tree->Skip 100% MEAN**", 650, summary["bench_100pct"]["tree_skip_mean"]))
        md_lines.append("\n### Paired Bootstrap Delta (Tree->Skip minus Flat->Flat, 10,000 resamples)\n")
        md_lines.append("| Metric | Mean Delta (pp) | 95% CI (pp) | Two-Sided p |")
        md_lines.append("| :--- | :---: | :---: | :---: |")
        for m, st in boot100.items():
            md_lines.append(f"| {m} | {st['mean_delta']*100:+.2f} | [{st['ci95'][0]*100:+.2f}, {st['ci95'][1]*100:+.2f}] | {st['p_two_sided']:.4f} |")

    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
    with open(os.path.join(args.out_dir, "tables.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(md_lines) + "\n")
    print("\n".join(md_lines))


if __name__ == "__main__":
    main()
