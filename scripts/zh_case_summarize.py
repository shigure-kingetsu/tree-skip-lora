#!/usr/bin/env python3
"""
Aggregate-only summary of the non-public Chinese case study.

The Chinese test items, training files and per-item predictions contain source
text and are NOT part of this repository. This script is shipped only so that
the way the published counts were produced is on record. It reads the private
files and writes one small JSON that contains counts, rates and SHA-256 hashes
and nothing else: no item ids, no text, no names of source works.

    python scripts/zh_case_summarize.py <private_dir> <out_json>

<private_dir> must contain (names as used on the training machine):
    dec15/merge4-test.jsonl, dec15/merge4-skip-train.jsonl, dec15/merge4-warmup-train.jsonl
    dec15/eval-merge4_r32-step-*.json          (Tree arm, six checkpoints)
    dec15/eval-huan_r32-step-*.json, dec15/huan-test.jsonl
    legal_rework/preds/zh_merge4_r32_flat_ctrl-step-0870.json   (Flat control, final step)
    legal_rework/logs/ablations.log            (records how the Flat Stage-1 sample was drawn)
    dec*/eval-*.json                           (earlier development evaluations)

scripts/make_all_tables.py renders artifacts/zh_case/zh_case_summary.json into
the zh_* tables. Those tables cannot be recomputed from the public repository.
"""
import glob
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict

import numpy as np

NO_PREFIX = "\u6ca1\u6709"                      # the "no such defect" options start with this word
SENT_MARK = "\u6240\u5728\u53e5\uff1a"           # prompt field that holds the sentence under test
N_BOOT, SEED = 10000, 20261212
SPECS = [0.99, 0.98, 0.975, 0.97, 0.9575, 0.95, 0.94, 0.935, 0.93, 0.92, 0.90]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def jl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def ap_tiesafe(y, s):
    order = np.argsort(-s, kind="stable")
    ys = y[order].astype(np.float64)
    ss = s[order]
    ends = np.r_[np.nonzero(np.diff(ss) != 0)[0], len(ss) - 1]
    ctp = np.cumsum(ys)[ends]
    posb = np.diff(np.r_[0.0, ctp])
    return float(np.cumsum(posb / ys.sum() * ctp / (ends + 1.0))[-1])


def main():
    B, OUT = sys.argv[1], sys.argv[2]
    used = {}

    def reg(rel):
        used[rel] = sha(os.path.join(B, rel))
        return os.path.join(B, rel)

    test = jl(reg("dec15/merge4-test.jsonl"))
    meta = {r["id"]: r for r in test}
    tree_rows = json.load(open(reg("dec15/eval-merge4_r32-step-0870.json"), encoding="utf-8"))["rows"]
    flat_rows = json.load(open(reg("legal_rework/preds/zh_merge4_r32_flat_ctrl-step-0870.json"), encoding="utf-8"))["rows"]
    assert [r["id"] for r in tree_rows] == [r["id"] for r in flat_rows] == [r["id"] for r in test]
    assert all(a["gold"] == b["gold"] == meta[a["id"]]["gold"] for a, b in zip(tree_rows, flat_rows))

    def clean_map(rows_list):
        cnt = defaultdict(Counter)
        for rows in rows_list:
            for r in rows:
                for k in r["probs"]:
                    if k.startswith(NO_PREFIX):
                        cnt[r["layer"]][k] += 1
        return {lay: c.most_common(1)[0][0] for lay, c in cnt.items()}

    CLEAN = clean_map([tree_rows, flat_rows])

    def arrays(rows, m=meta, clean=CLEAN):
        kind = np.array([m[r["id"]]["meta"].get("kind") for r in rows])
        layer = np.array([r["layer"].split("_")[0] for r in rows])
        co = [clean[r["layer"]] for r in rows]
        return {"kind": kind, "layer": layer,
                "det": np.array([r["pred"] != c for r, c in zip(rows, co)]),
                "exact": np.array([r["pred"] == r["gold"] for r in rows]),
                "score": np.array([1.0 - r["probs"][c] for r, c in zip(rows, co)])}

    T, F = arrays(tree_rows), arrays(flat_rows)
    real, rand = T["kind"] == "real_err", T["kind"] == "rand_clean"
    hard, syn = T["kind"] == "hard_clean", T["kind"] == "syn_err"
    allclean = rand | hard
    n = len(test)
    n_real, n_rand = int(real.sum()), int(rand.sum())

    def rec_at_spec(A, spec, neg_mask):
        neg = np.sort(A["score"][neg_mask])
        k = int(math.ceil(spec * len(neg) - 1e-9))
        thr = neg[k - 1] if k >= 1 else -1.0
        return int((A["score"][A["kind"] == "real_err"] > thr).sum()), thr

    def arm(A):
        y1 = np.r_[np.ones(n_real), np.zeros(n_rand)].astype(bool)
        s1 = np.r_[A["score"][real], A["score"][rand]]
        y2 = np.r_[np.ones(n_real), np.zeros(int(allclean.sum()))].astype(bool)
        s2 = np.r_[A["score"][real], A["score"][allclean]]
        return {"strict": int(A["exact"].sum()), "real_det": int(A["det"][real].sum()), "real_loc": int(A["exact"][real].sum()),
                "syn_loc": int(A["exact"][syn].sum()), "syn_det": int(A["det"][syn].sum()),
                "hard_clean_ok": int(A["exact"][hard].sum()), "rand_clean_ok": int(A["exact"][rand].sum()),
                "prauc_rand": ap_tiesafe(y1, s1), "prauc_all": ap_tiesafe(y2, s2)}

    out = {"note": "aggregate counts only; produced by scripts/zh_case_summarize.py from non-public files",
           "test": {"n": n, "n_real_err": n_real, "n_syn_err": int(syn.sum()), "n_hard_clean": int(hard.sum()), "n_rand_clean": n_rand},
           "arms": {"flat": arm(F), "tree": arm(T)}}

    def pair(mask, key):
        b = int((T[key][mask] & ~F[key][mask]).sum())
        c = int((F[key][mask] & ~T[key][mask]).sum())
        return [b, c, mcnemar(b, c)]

    out["mcnemar"] = {"strict": pair(np.ones(n, bool), "exact"), "real_det": pair(real, "det"),
                      "real_loc": pair(real, "exact"), "rand_clean": pair(rand, "exact")}
    # Tree thresholded to the Flat arm's random-clean specificity
    flat_spec = F["exact"][rand].mean()
    _, thr = rec_at_spec(T, flat_spec, rand)
    det_m = T["score"] > thr
    b = int((det_m[real] & ~F["det"][real]).sum())
    c = int((F["det"][real] & ~det_m[real]).sum())
    out["matched_at_flat_spec"] = {"flat_rand_clean_spec": float(flat_spec), "tree_det": int(det_m[real].sum()),
                                   "flat_det": int(F["det"][real].sum()), "b": b, "c": c, "p": mcnemar(b, c)}
    out["spec_sweep"] = {"spec_pct": [round(s * 100, 2) for s in SPECS],
                         "flat": [rec_at_spec(F, s, rand)[0] for s in SPECS],
                         "tree": [rec_at_spec(T, s, rand)[0] for s in SPECS]}
    out["flat_matched_det_at_9575"] = rec_at_spec(F, 0.9575, rand)[0]

    # item-level paired bootstrap (shown only to document how it differs from the exact tests)
    rs = np.random.RandomState(SEED)
    d_det, d_loc = [], []
    for _ in range(N_BOOT):
        idx = rs.randint(0, n, size=n, dtype=np.int64)
        r = real[idx]
        if r.sum():
            d_det.append(T["det"][idx][r].mean() - F["det"][idx][r].mean())
            d_loc.append(T["exact"][idx][r].mean() - F["exact"][idx][r].mean())

    def bs(v):
        a = np.sort(np.array(v))
        return float(a.mean()), float(min(1.0, 2 * min((a <= 0).mean(), (a >= 0).mean())))

    md, pd_ = bs(d_det)
    ml, pl = bs(d_loc)
    # with a k:0 split the percentile bootstrap p-value has a closed form: the difference is <= 0 only when none of
    # the k discordant items is drawn, so p = 2 * (1 - k/n)^n regardless of the Monte-Carlo stream
    def closed_form(pr):
        return 2.0 * (1.0 - pr[0] / n) ** n if pr[1] == 0 else None

    out["bootstrap"] = {"B": N_BOOT, "real_det_mean": md, "real_det_p": pd_, "real_loc_mean": ml, "real_loc_p": pl,
                        "real_det_p_closed_form": closed_form(out["mcnemar"]["real_det"]),
                        "real_loc_p_closed_form": closed_form(out["mcnemar"]["real_loc"])}

    out["per_category"] = {}
    for lay in ("del", "tiao", "bu", "yi"):
        m = T["layer"] == lay
        out["per_category"][lay] = {
            "n": int(m.sum()), "n_real": int((m & real).sum()), "n_rand_clean": int((m & rand).sum()),
            "tree": {"strict": int(T["exact"][m].sum()), "real_det": int(T["det"][m & real].sum()), "real_loc": int(T["exact"][m & real].sum()),
                     "rand_clean_ok": int(T["exact"][m & rand].sum())},
            "flat": {"strict": int(F["exact"][m].sum()), "real_det": int(F["det"][m & real].sum()), "real_loc": int(F["exact"][m & real].sum()),
                     "rand_clean_ok": int(F["exact"][m & rand].sum())}}

    # the six Tree checkpoints that were scored on the test set
    cks = []
    for p in sorted(glob.glob(os.path.join(B, "dec15", "eval-merge4_r32-step-*.json"))):
        rel = os.path.relpath(p, B).replace(os.sep, "/")
        used[rel] = sha(p)
        A = arrays(json.load(open(p, encoding="utf-8"))["rows"])
        cks.append({"step": int(re.search(r"step-(\d+)", p).group(1)), "strict": int(A["exact"].sum()),
                    "real_det": int(A["det"][real].sum()), "real_loc": int(A["exact"][real].sum()),
                    "rand_clean_ok": int(A["exact"][rand].sum()), "matched_det": rec_at_spec(A, 0.9575, rand)[0]})
    out["tree_checkpoints"] = cks

    # separate single-class "huan" model (no Flat control exists for it)
    htest = {r["id"]: r for r in jl(reg("dec15/huan-test.jsonl"))}
    hcks = []
    for p in sorted(glob.glob(os.path.join(B, "dec15", "eval-huan_r32-step-*.json"))):
        rel = os.path.relpath(p, B).replace(os.sep, "/")
        used[rel] = sha(p)
        rows = json.load(open(p, encoding="utf-8"))["rows"]
        cl = clean_map([rows])
        k = np.array([htest[r["id"]]["meta"].get("kind") for r in rows])
        ex = np.array([r["pred"] == r["gold"] for r in rows])
        dt = np.array([r["pred"] != cl[r["layer"]] for r in rows])
        rr = np.array(["real" in str(x) for x in k])
        hcks.append({"step": int(re.search(r"step-(\d+)", p).group(1)), "n": len(rows), "strict": int(ex.sum()),
                     "n_real": int(rr.sum()), "real_det": int(dt[rr].sum()), "real_loc": int(ex[rr].sum())})
    out["huan_checkpoints"] = hcks

    # how often the real test errors had already been scored during development
    real_ids_marker = "err_real_test"
    by_dir = {}                                 # keyed by development directory name (dec10 ... dec15); these are not dates
    for d in sorted(glob.glob(os.path.join(B, "dec*"))):
        cnt = 0
        for ef in glob.glob(os.path.join(d, "eval-*.json")):
            try:
                if real_ids_marker in open(ef, encoding="utf-8").read():
                    cnt += 1
            except OSError:
                pass
        if cnt:
            by_dir[os.path.basename(d)] = cnt
    out["test_reuse"] = {"eval_files_total": sum(by_dir.values()), "by_directory": by_dir}

    # training-data composition
    skip = jl(reg("dec15/merge4-skip-train.jsonl"))
    warm = jl(reg("dec15/merge4-warmup-train.jsonl"))
    comp = Counter()
    for r in skip:
        lay = r["layer"]
        if lay.endswith("_skip_loc"):
            comp["skip_loc"] += 1
        elif lay.endswith("_skip_dim"):
            comp["skip_dim"] += 1
        elif lay.startswith("rep"):
            comp["replay"] += 1
        elif lay[:2] in ("L1", "L2", "L3"):
            comp[lay[:2]] += 1
        else:
            comp["other"] += 1
    assert comp["other"] == 0, comp
    out["stage2_composition"] = {"skip_loc": comp["skip_loc"], "skip_dim": comp["skip_dim"],
                                 "tree_nodes": comp["L1"] + comp["L2"] + comp["L3"], "L1": comp["L1"], "L2": comp["L2"], "L3": comp["L3"],
                                 "replay": comp["replay"], "total": len(skip),
                                 "rows_with_kind_tree_replay": sum(1 for r in skip if r.get("kind") == "tree_replay")}
    assert out["stage2_composition"]["rows_with_kind_tree_replay"] == comp["replay"]
    wl = Counter(r["layer"][:2] for r in warm)
    out["tree_stage1"] = {"total": len(warm), "L1": wl["L1"], "L2": wl["L2"], "L3": wl["L3"]}
    m = None
    for line in open(reg("legal_rework/logs/ablations.log"), encoding="utf-8", errors="replace").read().replace("\r", "\n").split("\n"):
        m = m or re.match(r"Wrote merge4-flat-s1-(\d+)\.jsonl: (\d+) / (\d+) rows", line)
    out["flat_stage1_rows"] = int(m.group(2))
    assert int(m.group(3)) == len(skip)

    src_re = re.compile(r"([a-z]+:[A-Za-z0-9]+-\d+)")
    work_re = re.compile(r"([a-z]+:[A-Za-z0-9]+)-\d+")

    def src(s):
        mm = src_re.search(s)
        return mm.group(1) if mm else None

    def work(s):
        mm = work_re.search(s)
        return mm.group(1) if mm else None

    real_test = [r for r in test if r["meta"].get("kind") == "real_err"]
    t_src = {src(r["id"]) for r in real_test}
    t_work = {work(r["id"]) for r in real_test} - {None}
    tr_all = skip + warm
    out["real_pool"] = {"total": sum(1 for r in tr_all if "real" in r["id"]),
                        "skip_file": sum(1 for r in skip if "real" in r["id"]), "warmup_file": sum(1 for r in warm if "real" in r["id"]),
                        "test_docs": len(t_src), "test_docs_in_train": len(t_src & {src(r["id"]) for r in tr_all}),
                        "test_works": len(t_work), "test_works_also_in_train": len(t_work & {work(r["id"]) for r in tr_all})}

    def sent(r):
        mm = re.search(SENT_MARK + r"(.*)", r["messages"][0]["content"])
        return mm.group(1).strip() if mm else None

    train_sents = {sent(r) for r in tr_all}
    leak = Counter(r["meta"].get("kind") for r in test if sent(r) in train_sents)
    out["verbatim_hard_clean_overlap"] = leak.get("hard_clean", 0)
    out["verbatim_overlap_by_kind"] = dict(leak)
    out["private_inputs_sha256"] = dict(sorted(used.items()))

    os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
    body = json.dumps(out, indent=1, ensure_ascii=True) + "\n"
    assert all(ord(ch) < 128 for ch in body)
    with open(OUT, "w", encoding="ascii", newline="\n") as f:
        f.write(body)
    print("wrote", OUT, len(body), "bytes;", len(used), "private input files hashed")


if __name__ == "__main__":
    main()
