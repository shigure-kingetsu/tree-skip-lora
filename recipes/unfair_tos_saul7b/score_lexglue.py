#!/usr/bin/env python3
"""
Unified LexGLUE UNFAIR-ToS scorer & validation-only single-step gate checker:
  - Multi-label aware Top-1 & L2 accuracy (correct iff pred in valid_answers).
  - Strict 8-class Unfair-Only Micro/Macro-F1 (Argmax, Global Val-T, Per-Class Val-T).
  - Official 9-class LexGLUE Micro/Macro-F1 (8 unfair + implicit Fair class).
  - Tie-safe Macro PR-AUC.
  - Validation-only L1 Gating Check: reports Recall, Precision, F1 vs. Always-No baseline (F1=0.00),
    enforcing L1 Recall >= 0.80 and L1 F1 >= 0.70 (or --min_rec / --min_f1).
"""
import argparse, json, os, sys


def tie_safe_ap(y_true, y_score):
    buckets = {}
    for y, s in zip(y_true, y_score):
        buckets.setdefault(s, [0, 0])
        buckets[s][0] += y
        buckets[s][1] += 1
    tot_pos = sum(y_true)
    if tot_pos == 0:
        return 0.0
    tp = seen = 0
    ap = 0.0
    for s in sorted(buckets.keys(), reverse=True):
        pos_b, n_b = buckets[s]
        tp += pos_b
        seen += n_b
        if pos_b > 0:
            ap += (pos_b / tot_pos) * (tp / seen)
    return ap


def compute_metrics(gold_sets, pred_sets):
    tp8 = fp8 = fn8 = 0
    f1s8 = []
    for c in range(8):
        tp = sum(1 for g, p in zip(gold_sets, pred_sets) if c in g and c in p)
        fp = sum(1 for g, p in zip(gold_sets, pred_sets) if c not in g and c in p)
        fn = sum(1 for g, p in zip(gold_sets, pred_sets) if c in g and c not in p)
        tp8 += tp; fp8 += fp; fn8 += fn
        f1s8.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    mic8 = 2 * tp8 / (2 * tp8 + fp8 + fn8) if (2 * tp8 + fp8 + fn8) else 0.0
    mac8 = sum(f1s8) / 8.0

    tp_f = sum(1 for g, p in zip(gold_sets, pred_sets) if not g and not p)
    fp_f = sum(1 for g, p in zip(gold_sets, pred_sets) if g and not p)
    fn_f = sum(1 for g, p in zip(gold_sets, pred_sets) if not g and p)
    f1_f = 2 * tp_f / (2 * tp_f + fp_f + fn_f) if (2 * tp_f + fp_f + fn_f) else 0.0
    tp9 = tp8 + tp_f; fp9 = fp8 + fp_f; fn9 = fn8 + fn_f
    mic9 = 2 * tp9 / (2 * tp9 + fp9 + fn9) if (2 * tp9 + fp9 + fn9) else 0.0
    mac9 = (sum(f1s8) + f1_f) / 9.0

    fair_tot = sum(1 for g in gold_sets if not g)
    unfair_tot = sum(1 for g in gold_sets if g)
    unfair_det = sum(1 for g, p in zip(gold_sets, pred_sets) if g and p)
    return {
        "mic8": mic8, "mac8": mac8, "mic9": mic9, "mac9": mac9,
        "clean_spec": tp_f / fair_tot if fair_tot else 0.0,
        "unfair_rec": unfair_det / unfair_tot if unfair_tot else 0.0,
    }


def tune_thresholds_on_val(vrows):
    vgold = [set(r["labels"]) for r in vrows]
    # Global Val-T
    best_tau, best_score = 0.5, -1.0
    for ti in range(10, 85, 5):
        tau = ti / 100.0
        vp = [{c for c in range(8) if r["probs"][c + 1] >= tau} for r in vrows]
        vm = compute_metrics(vgold, vp)
        sc = 0.5 * (vm["mic8"] + vm["mac8"])
        if sc > best_score:
            best_score, best_tau = sc, tau

    # Per-Class Val-T
    per_cls_thrs = []
    for c in range(8):
        bt, bf = 0.3, -1.0
        for ti in range(5, 90, 5):
            t = ti / 100.0
            tp = sum(1 for r, g in zip(vrows, vgold) if c in g and r["probs"][c + 1] >= t)
            fp = sum(1 for r, g in zip(vrows, vgold) if c not in g and r["probs"][c + 1] >= t)
            fn = sum(1 for r, g in zip(vrows, vgold) if c in g and r["probs"][c + 1] < t)
            f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
            if f1 > bf:
                bf, bt = f1, t
        per_cls_thrs.append(bt)
    return best_tau, per_cls_thrs


def eval_flat9_dict(val_path, test_path):
    vrows = [json.loads(l) for l in open(val_path, encoding="utf-8") if l.strip()]
    trows = [json.loads(l) for l in open(test_path, encoding="utf-8") if l.strip()]
    tgold = [set(r["labels"]) for r in trows]

    val_top1 = sum(1 for r in vrows if r["pred"] in (r.get("valid_answers") or [r["answer"]])) / len(vrows)
    test_top1 = sum(1 for r in trows if r["pred"] in (r.get("valid_answers") or [r["answer"]])) / len(trows)
    aps = [tie_safe_ap([1 if c in g else 0 for g in tgold], [r["probs"][c + 1] for r in trows]) for c in range(8)]
    mac_ap = sum(aps) / 8.0

    pred_arg = [set() if r["pred"] == "A" else {ord(r["pred"]) - ord("B")} for r in trows]
    m_arg = compute_metrics(tgold, pred_arg)

    glob_tau, per_thrs = tune_thresholds_on_val(vrows)
    pred_gt = [{c for c in range(8) if r["probs"][c + 1] >= glob_tau} for r in trows]
    m_gt = compute_metrics(tgold, pred_gt)

    pred_pt = [{c for c in range(8) if r["probs"][c + 1] >= per_thrs[c]} for r in trows]
    m_pt = compute_metrics(tgold, pred_pt)

    return {
        "val_top1": val_top1, "test_top1": test_top1, "mac_pr_auc": mac_ap,
        "glob_tau": glob_tau, "per_cls_thrs": per_thrs,
        "argmax": m_arg, "glob_val_t": m_gt, "per_cls_val_t": m_pt,
    }


def eval_tree_gate(val_path, min_rec=0.80, min_f1=0.70, enforce=False):
    rows = [json.loads(l) for l in open(val_path, encoding="utf-8") if l.strip()]
    by_task = {}
    for r in rows:
        by_task.setdefault(r["task"], []).append(r)

    gate_report = {"val_path": val_path, "min_rec": min_rec, "min_f1": min_f1, "nodes": {}, "passed": True}
    print(f"\n=== VALIDATION-ONLY TREE GATE CHECK ({val_path}) ===")
    for task in sorted(by_task):
        trs = by_task[task]
        if task.startswith("L1_"):
            tp = sum(1 for r in trs if r["answer"] == "A" and r["pred"] == "A")
            fp = sum(1 for r in trs if r["answer"] == "B" and r["pred"] == "A")
            fn = sum(1 for r in trs if r["answer"] == "A" and r["pred"] == "B")
            tn = sum(1 for r in trs if r["answer"] == "B" and r["pred"] == "B")
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            rec = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
            always_no_acc = (tn + fp) / len(trs)
            acc = (tp + tn) / len(trs)
            ap = tie_safe_ap([1 if r["answer"] == "A" else 0 for r in trs], [r["probs"][0] for r in trs])
            ok = (rec >= min_rec) and (f1 >= min_f1)
            if not ok:
                gate_report["passed"] = False
            gate_report["nodes"][task] = {
                "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "precision": prec, "recall": rec, "f1": f1, "pr_auc": ap,
                "acc": acc, "always_no_acc": always_no_acc, "always_no_f1": 0.0, "passed": ok,
            }
            status = "PASS" if ok else "FAIL"
            print(f"  [{status}] {task:21s} | Rec={rec*100:5.1f}% Prec={prec*100:5.1f}% F1={f1*100:5.1f}% (vs Always-No F1=0.0%, Acc={always_no_acc*100:5.1f}%->Model {acc*100:5.1f}%) | PR-AUC={ap*100:5.1f}%")
        else:
            ok_cnt = sum(1 for r in trs if r["pred"] in (r.get("valid_answers") or [r["answer"]]))
            acc = ok_cnt / len(trs)
            gate_report["nodes"][task] = {"correct": ok_cnt, "total": len(trs), "multi_label_acc": acc}
            print(f"  [INFO] {task:21s} | Multi-Label L2 Acc={acc*100:5.1f}% ({ok_cnt}/{len(trs)})")

    print(f"  --> Overall Stage-1 Validation Gate (Rec>={min_rec*100:.0f}%, F1>={min_f1*100:.0f}%): {'PASSED' if gate_report['passed'] else 'FAILED'}")
    if enforce and not gate_report["passed"]:
        print("  ABORTING (--strict_abort): Gate threshold not met on one or more L1 nodes.", flush=True)
    return gate_report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["flat", "gate"])
    ap.add_argument("--val", required=True)
    ap.add_argument("--test", default="")
    ap.add_argument("--label", default="")
    ap.add_argument("--json_out", default="")
    ap.add_argument("--min_rec", type=float, default=0.80)
    ap.add_argument("--min_f1", type=float, default=0.70)
    ap.add_argument("--strict_abort", action="store_true", help="Exit with code 2 if validation gate fails.")
    args = ap.parse_args()

    if args.mode == "flat":
        res = eval_flat9_dict(args.val, args.test)
        print(f"\n=== {args.label} ===")
        print(f"  ValT1={res['val_top1']*100:.2f}% | TestT1={res['test_top1']*100:.2f}% | MacPR-AUC={res['mac_pr_auc']*100:.2f}%")
        print(f"  Argmax 8-cls={res['argmax']['mic8']*100:.2f}/{res['argmax']['mac8']*100:.2f} | GlobValT({res['glob_tau']:.2f}) 8-cls={res['glob_val_t']['mic8']*100:.2f}/{res['glob_val_t']['mac8']*100:.2f} | PerClsValT 8-cls={res['per_cls_val_t']['mic8']*100:.2f}/{res['per_cls_val_t']['mac8']*100:.2f}")
        print(f"  Official 9-cls (PerCls)={res['per_cls_val_t']['mic9']*100:.2f}/{res['per_cls_val_t']['mac9']*100:.2f} | UnfairRec={res['glob_val_t']['unfair_rec']*100:.2f}% | CleanSpec={res['glob_val_t']['clean_spec']*100:.2f}%")
    else:
        res = eval_tree_gate(args.val, args.min_rec, args.min_f1, args.strict_abort)

    if args.json_out:
        out_dir = os.path.dirname(args.json_out)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(res, f, indent=2)
            f.write("\n")

    if args.mode == "gate" and args.strict_abort and not res["passed"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
