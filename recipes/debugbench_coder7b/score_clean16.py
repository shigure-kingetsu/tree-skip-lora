#!/usr/bin/env python3
"""
Clean 16-Class DebugBench Scorer, Validation Gate Checker, and Paired Bootstrap Generator.
"""
import argparse, json, os, random

# 0=clean, 1=syntax[1..7], 2=reference[8..11], 3=logic[12..15]
IDX_TO_CAT = [0] + [1]*7 + [2]*4 + [3]*4


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def tie_safe_ap(y_true, y_score):
    buckets = {}
    for y, s in zip(y_true, y_score):
        buckets.setdefault(s, [0, 0])
        buckets[s][0] += y; buckets[s][1] += 1
    tot = sum(y_true)
    if tot == 0: return 0.0
    tp = seen = 0; ap = 0.0
    for s in sorted(buckets.keys(), reverse=True):
        pos_b, n_b = buckets[s]
        tp += pos_b; seen += n_b
        if pos_b > 0: ap += (pos_b / tot) * (tp / seen)
    return ap


def compute_metrics(rows):
    n = len(rows)
    g_idx = [ord(r["answer"]) - ord("A") for r in rows]
    p_idx = [ord(r["pred"]) - ord("A") for r in rows]
    top1 = sum(1 for g, p in zip(g_idx, p_idx) if g == p) / n
    cat4 = sum(1 for g, p in zip(g_idx, p_idx) if IDX_TO_CAT[g] == IDX_TO_CAT[p]) / n
    f1s = []
    tp15 = fp15 = fn15 = 0
    for c in range(16):
        tp = sum(1 for g, p in zip(g_idx, p_idx) if g == c and p == c)
        fp = sum(1 for g, p in zip(g_idx, p_idx) if g != c and p == c)
        fn = sum(1 for g, p in zip(g_idx, p_idx) if g == c and p != c)
        f1s.append(2*tp/(2*tp+fp+fn) if (2*tp+fp+fn) else 0.0)
        if c >= 1: tp15 += tp; fp15 += fp; fn15 += fn
    bug_tot = sum(1 for g in g_idx if g >= 1)
    bug_det = sum(1 for g, p in zip(g_idx, p_idx) if g >= 1 and p >= 1)
    cln_tot = sum(1 for g in g_idx if g == 0)
    cln_ok = sum(1 for g, p in zip(g_idx, p_idx) if g == 0 and p == 0)
    aps = [tie_safe_ap([1 if g == c else 0 for g in g_idx], [r["probs"][c] for r in rows]) for c in range(16)]
    return {
        "n": n, "top1": top1, "cat4_acc": cat4,
        "mac16": sum(f1s)/16.0, "mic15": 2*tp15/(2*tp15+fp15+fn15) if (2*tp15+fp15+fn15) else 0.0,
        "mac15": sum(f1s[1:])/15.0, "mac_pr_auc": sum(aps)/16.0,
        "bug_rec": bug_det/max(1, bug_tot), "clean_spec": cln_ok/max(1, cln_tot),
    }


def eval_gate(val_path, json_out=""):
    rows = load_jsonl(val_path)
    by_t = {}
    for r in rows:
        by_t.setdefault(r["task"], []).append(r)
    rep = {"val_path": val_path, "tasks": {}}
    print(f"\n=== VALIDATION-ONLY CLEAN-16 TREE GATE ({val_path}) ===")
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["single", "gate"])
    ap.add_argument("--pred", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--json_out", default="")
    args = ap.parse_args()
    if args.mode == "gate":
        eval_gate(args.pred, args.json_out)
    else:
        r = compute_metrics(load_jsonl(args.pred))
        print(f"\n=== {args.label} ===")
        print(
            f"  Top1={r['top1']*100:.2f}% | Cat4Acc={r['cat4_acc']*100:.2f}% | MacF1(16)={r['mac16']*100:.2f}% | "
            f"Bug15(Mic/Mac)={r['mic15']*100:.2f}/{r['mac15']*100:.2f} | MacPR-AUC={r['mac_pr_auc']*100:.2f}% | "
            f"BugRec={r['bug_rec']*100:.2f}% | ClnSpec={r['clean_spec']*100:.2f}%"
        )
        if args.json_out:
            os.makedirs(os.path.dirname(args.json_out), exist_ok=True)
            with open(args.json_out, "w", encoding="utf-8", newline="\n") as f:
                json.dump(r, f, indent=2); f.write("\n")


if __name__ == "__main__":
    main()
