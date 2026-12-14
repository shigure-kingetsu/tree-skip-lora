# Tree-Skip LoRA

A two-stage LoRA curriculum for single-pass classifiers, tested against equal-budget flat fine-tuning.
Stage 1 trains the adapter on a small decision tree over the label set ("tree"); Stage 2 continues the same
adapter on the ordinary single-pass target ("skip"). At inference there is no tree: one prompt, one answer.

This repository contains the training recipes, the fixed data subsets, **the per-item predictions of every
run on the public benchmarks**, and one script that rebuilds every table from those files on a laptop.

[Chinese version](README_zh.md) | [Conclusions, one row each](CONCLUSIONS.md) | [How to build a tree](DIMENSION_KEY_SOP.md) | [All tables](tables/ALL_TABLES.md) | [Pre-registered protocol](prereg/) | [Round 3: adapter allocation by node](r3/README.md)

Technical report: *Tree-to-Skip LoRA versus Equal-Budget Flat Fine-Tuning: A Controlled
Evaluation on Three Public Benchmarks*, [`report/main.pdf`](report/main.pdf) (source and build in [`report/`](report/)).

---

## Bottom line

Tree-Skip is **not** a general replacement for flat fine-tuning. In our experiments:

- **One replicated gain.** On low-resource legal clause classification (UNFAIR-ToS, 20% of the training
  clauses, Saul-7B) Tree ranks unfair clauses better than equal-budget Flat: Macro PR-AUC 87.93 vs 85.18,
  +2.75 pp, ahead in 5/5 subsets (run-level p = 0.0062). It is also ahead of a flat control with the same
  Stage-1 class rebalancing by +1.95 pp (5/5 subsets, p = 0.0165), so rebalancing alone does not explain it.
- **But not at a matched operating point.** Unfair recall at Flat's clean specificity is +1.98 pp
  (3/5 subsets, p = 0.3264): no reliable gain. Hard-decision F1 shows no reliable difference either.
- **No detectable difference with enough data.** With 100% of the legal training set the two pre-registered
  metrics do not differ: Macro PR-AUC +0.46 pp (p = 0.5506), Global Val-T Micro-F1 +0.05 pp (p = 0.9623),
  three seeds. Several secondary hard-decision metrics are lower for Tree in 3/3 seeds (Argmax Micro-F1
  -1.21 pp, raw p = 0.0282, above its Bonferroni line).
- **No significant difference on closed-set intent routing.** CLINC150 5-shot with the labels listed in the
  prompt: All accuracy +0.70 pp in the pre-registered rerun (3/3 subsets, p = 0.0664), but -0.24 pp in an
  earlier run of the same configuration. The pre-registered control arm failed its criterion.
- **Behind without a label list.** CLINC150 5-shot with an open-vocabulary prompt: All accuracy -2.82 pp,
  behind in 3/3 subsets (run-level p = 0.0689; first-round runs, not pre-registered).
- **Slightly behind on code defects.** DebugBench Static-12: Macro-F1 -2.15 pp, behind in 3/3 seeds (raw
  p = 0.0473, above the Bonferroni line of its table; first-round runs, not pre-registered).
- **Cheaper Stage 1 when tree prompts are short.** Stage-1 wall-clock time is 26.7% to 65.2% lower than
  Flat's on four settings (Stage 1 + 2: 13.3% to 32.6% lower). It is 34.0% higher when the flat prompt is the
  shorter one.
- **Round 3 added only nulls for Tree->Skip.** On the Chinese task at four data sizes Tree is never reliably
  ahead (strict accuracy -0.44 pp at N = 1,600, 1/5 seeds, p = 0.4141), and a timestamped prediction that Tree
  is better calibrated failed in the opposite direction ([r3/](r3/README.md)).
- **Where a tree of adapters does matter (Round 3, public data, small backbones).** When nodes get their own
  LoRA adapters, a new node that is *similar* to the old ones wipes them out if it is trained into their
  shared adapter without replay (old-node drop +37.40 points more than for a different-logic node, 7/7 seeds,
  replicated on a second backbone); with scarce data a fork of the shared adapter learns such a node better
  than a fresh adapter, and only for similar nodes. See [Round 3](#round-3-which-nodes-should-share-an-adapter).

The Stage-1 "gate" (validation metrics of the tree nodes) did not predict any of this: every legal gate
failed, including the runs behind the one gain. An earlier version of this project claimed a gate threshold
and an out-of-distribution gain; both claims are withdrawn ([CONCLUSIONS.md](CONCLUSIONS.md)).

### Overview table

Tree->Skip versus equal-budget Flat->Flat on the main metric of every setting (copied from
[`tables/summary.md`](tables/summary.md)):

| Setting | Runs | Metric | Flat | Tree | Tree - Flat (pp) | runs with Tree ahead | run-level p | Reading |
|:---|---:|---:|---:|---:|---:|---:|---:|:---|
| Legal UNFAIR-ToS 20% (Saul-7B) | 5 subsets | Macro PR-AUC | 85.18 | 87.93 | +2.75 | 5/5 | 0.0062 | Tree ahead; also ahead of the rebalanced flat control by +1.95 pp (5/5, p = 0.0165); pre-registered criterion met |
| Legal UNFAIR-ToS 20% (Saul-7B) | 5 subsets | Unfair recall at Flat's clean specificity | 81.05 | 83.02 | +1.98 | 3/5 | 0.3264 | no reliable difference (second pre-registered primary metric) |
| Legal UNFAIR-ToS 100% (Saul-7B) | 3 seeds | Macro PR-AUC | 89.51 | 89.97 | +0.46 | 2/3 | 0.5506 | no difference |
| Legal UNFAIR-ToS 100% (Saul-7B) | 3 seeds | Global Val-T Micro-F1 | 80.55 | 80.60 | +0.05 | 1/3 | 0.9623 | no difference |
| CLINC150 5-shot, closed-set prompt (Qwen3.5-4B) | 3 subsets | All accuracy | 90.87 | 91.58 | +0.70 | 3/3 | 0.0664 | Tree ahead in 3/3 but not significant with n = 3; the archived v4 runs of the same configuration gave -0.24 pp; pre-registered control arm failed its criterion |
| CLINC150 5-shot, closed-set prompt (Qwen3.5-4B) | 3 subsets | OOS F1 | 84.87 | 85.66 | +0.79 | 2/3 | 0.2878 | no reliable difference |
| CLINC150 5-shot, open-set prompt (Qwen3.5-4B) | 3 subsets | All accuracy | 86.33 | 83.52 | -2.82 | 0/3 | 0.0689 | Tree behind in 3/3 |
| DebugBench Static-12 (Qwen2.5-Coder-7B) | 3 seeds | Macro-F1 (12 classes) | 80.88 | 78.73 | -2.15 | 0/3 | 0.0473 | Tree behind in 3/3: small, consistent negative (raw p < 0.05, above the Bonferroni line) |
| DebugBench Static-12 (Qwen2.5-Coder-7B) | 3 seeds | Macro PR-AUC | 87.94 | 85.67 | -2.27 | 0/3 | 0.0305 | Tree behind in 3/3: small, consistent negative (raw p < 0.05, above the Bonferroni line) |
| DebugBench 19-class (Qwen3.5-4B) | 1 run | Top-1 | 47.76 | 47.49 | -0.27 | n/a | n/a | single run, no difference (item bootstrap p = 0.8734) |
| Chinese case study, non-public (Qwen3.5-4B) | 1 run | real errors detected at Flat's random-clean specificity | 30/45 | 33/45 | +3 items | n/a | exact 0.3750 | no difference at matched specificity; not a single-factor comparison; test set reused during development |

Flat and Tree are means over the runs, in %. Run-level p is a two-sided paired t-test with the training run
as the unit. Nothing in this table is corrected for multiple comparisons; the families of pre-registered tests and
their Bonferroni lines are in [`tables/multiplicity.md`](tables/multiplicity.md).

---

## What is useful, and how far

Across all three rounds, three things helped. Each holds only under a condition.

| Where | Evidence | Condition and limit |
|:---|:---|:---|
| **Little data** | Legal 20%: Tree ranks unfair clauses better than Flat (Macro PR-AUC +2.75 pp, 5/5 subsets). A fork of a shared adapter learns a *similar* new node better than a fresh adapter after 40 steps (+8.44 AUC points on Qwen, +10.15 on SmolLM2; +16.05 for a reworded old node). | One dataset, a ranking metric only; no gain on the Chinese task at 100 or 400 rows. The fork advantage is gone at 400 rows (-0.16), does not exist for different-logic nodes, and does not replace data: a fork on 25 rows stays 10.35 points behind a fresh adapter on 100 rows. |
| **Speed** | Training cost: Stage 1 is 26.7% to 65.2% faster when tree prompts are shorter than the flat prompt. Learning speed: a forked similar node reaches 98.38 AUC after 40 steps where a fresh adapter has 89.95; at 150 steps they are level. | The time saving is only fewer tokens per step; Stage 1 is 34.0% slower when the flat prompt is the shorter one. Faster learning holds for similar nodes only. |
| **Finding bad data** | With one adapter per node group, mislabelled data for one node drops that node's accuracy by 89.82 to 92.07 points, while three unrelated nodes in the same adapter move by -0.36. | It comes from evaluating and replacing nodes one at a time, which a tree gives for free; we did not compare it with a flat model evaluated per class. |

What did not help: accuracy with enough data, calibration, open-vocabulary prompts and fine-grained code
defects. The main risk to manage: a similar node trained into a shared adapter without replay destroys its
neighbours (+37.40 points more old-node loss than a different-logic node), and even with replay a few points
are lost.

---

## Should I use it?

| Your situation | What we saw | Suggestion |
|:---|:---|:---|
| Few labelled examples, imbalanced multi-label detection, and you care about ranking (PR-AUC, review queues) | +2.75 pp Macro PR-AUC on one dataset and one backbone, 5/5 subsets; no reliable gain at a matched threshold | Worth an A/B test against Flat. Budget for at least three runs per arm; one run cannot show an effect of this size. |
| Plenty of labelled data | No difference on the pre-registered metrics | Use Flat, or use Tree only for the cheaper Stage 1 if your tree prompts are much shorter. |
| The final prompt lists the valid labels (closed set) and tree prompts are much shorter than the flat prompt | Accuracy not significantly different; Stage 1 + 2 time 32.6% lower on CLINC150 | Reasonable if training time matters; verify accuracy on your own validation set. |
| The final prompt does not list the labels (free-text output) | Tree behind by 2.82 pp, 3/3 subsets | Do not use it this way. |
| Fine-grained code-defect classes | Tree slightly behind in 3/3 seeds | Use Flat. |
| You hoped a Stage-1 gate would tell you in advance | It did not, in any benchmark | Treat the gate as a sanity check of the tree data, not as a go/no-go signal. |
| You keep one LoRA adapter per node group and add a new node | Similar nodes interfere; forks help only while data are scarce; replay is needed (Round 3, small backbones) | Give different-logic nodes their own adapter; train a similar node in a fork until mature, then merge with replay; evaluate every node after each change. |

---

## Round 3: which nodes should share an adapter

In practice a tree is often run as a tree of LoRA adapters: nodes that agree share one adapter, nodes with
different logic get their own, and an immature node is trained in a separate experimental adapter until it
is merged. Round 3 tested that allocation on public data (BLiMP grammar nodes, OLID as a different-logic
node; Qwen2.5-1.5B and SmolLM2-1.7B; 7 confirmatory seeds; three plans timestamped before their runs;
details and deviations in [r3/README.md](r3/README.md), all numbers in
[`tables/r3_nodes_prereg.md`](tables/r3_nodes_prereg.md)).

| Pre-registered claim | Result |
|:---|:---|
| A similar new node trained into the shared adapter without replay destroys the old nodes far more than a different-logic node | holds: +37.40 points (Qwen), +34.24 (SmolLM2), 7/7 seeds each |
| With replay the old nodes still lose a little | holds: +3.53 and +3.81 points, 7/7 |
| With few steps a fork of the shared adapter learns a similar node better than a fresh adapter, and the advantage depends on similarity | holds on both backbones (H2, H4); also for a paraphrased old node (+16.05) and with 25 rows relative to a different-logic node (+14.89) |
| Weight merging hurts a similar node's neighbours more than a different-logic node's | holds: +7.07 |
| 50 replay rows leave more forgetting than 400 | holds: +6.84 |
| A conflicting node hurts more than a same-meaning paraphrase node; merging hurts more than replay; the fork wins with only 25 rows; mislabelled paraphrase data lowers the node it restates | not supported (H5, H6, H9, H10, H12) |

Secondary, descriptive: the fork advantage shrinks to -0.16 with 400 rows, and a fork with 25 rows is
10.35 points behind a fresh adapter with 100 rows, so a fork does not replace data. Mislabelled data for one node
lowers that node's accuracy by 92.07 points in the shared adapter while three unrelated nodes move by -0.36:
per-node evaluation, which a tree gives for free, shows where bad data went. No flat model was evaluated per
class for comparison, so this is not claimed as an advantage over flat training.

---

## What the method is

```text
  Flat->Flat (control):  base --(S1 steps, flat prompts)--> adapter --(S2 steps, flat prompts)--> final
  Tree->Skip          :  base --(S1 steps, tree prompts)--> adapter --(S2 steps, flat prompts)--> final
```

- **Tree prompts** ask one node of a two-level decision tree at a time ("does this clause belong to group
  K1?", "which class inside K1?"). **Flat prompts** ask for the final label directly.
- Both arms run exactly the same number of optimizer steps, the same two-stage learning-rate schedule
  (warm-up, cosine decay, restart for Stage 2 at 0.4 to 0.5 times the Stage-1 rate), the same Stage-2 data
  and the same seeds. Only the final Stage-2 checkpoint is evaluated. Thresholds are tuned on validation.
- The deployed model is identical in form for both arms: a LoRA adapter answering the flat prompt in one
  pass. Tree-Skip changes training only.

A step-by-step guide to building the tree data is in [DIMENSION_KEY_SOP.md](DIMENSION_KEY_SOP.md).

### Training time

From the training logs, one RTX 3090 ([`tables/timing.md`](tables/timing.md), which also lists the mean
number of tokens per Stage-1 training row):

| Setting | Stage 1, Tree vs Flat | Stage 1 + 2 | Stage 1 + 2 + optional gate pass | Why |
|:---|---:|---:|---:|:---|
| Legal 20% (Saul-7B) | -40.7% | -19.8% | -3.3% | tree prompts average about 120 tokens per training row, flat prompts about 256 |
| Legal 100% (Saul-7B) | -40.9% | -17.6% | -13.8% | same |
| CLINC150 closed-set (Qwen3.5-4B) | -65.2% | -32.6% | -28.5% | the flat prompt lists all 151 labels (551 tokens vs 111) |
| DebugBench Static-12 (Coder-7B) | -26.7% | -13.3% | -12.4% | shorter tree prompts (about 322 tokens vs 480) |
| CLINC150 open-set (Qwen3.5-4B) | +34.0% | +16.8% | +40.7% | here the flat prompt is the shorter one (59 tokens vs 111) |

Both arms always run the same number of optimizer steps. The saving is fewer tokens per step, nothing more.

---

## Reproduce every table without a GPU

```bash
pip install -r requirements-tables.txt        # numpy only
python scripts/make_all_tables.py             # about 4 minutes on a laptop; writes tables/
python scripts/make_all_tables.py --check     # recompute and verify that tables/ is unchanged
python scripts/check_docs.py                  # every number quoted in the documents is in the tables
```

`make_all_tables.py` reads only the files under `artifacts/` (per-item predictions, per-run result files,
data manifests, filtered training logs), `subsets/` and `recipes/clinc150_qwen4b/domains.json`. For every
comparison it reports the per-run differences, a run-level paired t-test, a 10,000-resample item-level paired
bootstrap and the number of tests with its Bonferroni line; exact McNemar tests per run for legal 20%,
CLINC150, the 19-class DebugBench run and the Chinese case; and matched-specificity metrics where a score
exists. It also re-derives the 1,987 values stored in the 89 per-run result files
written on the training machine and stops if any of them does not match. The output is byte-identical on
Windows and Linux; `tables/INPUT_SHA256.txt` lists the SHA-256 of every input file.

## Reproduce the training runs (one 24 GB GPU)

```bash
pip install -r requirements.txt

# Legal UNFAIR-ToS: 5 subsets x 3 arms, seed block, 100% x 3 seeds, RebalFlat (R2-1, R2-2)
python recipes/unfair_tos_saul7b/build_r2_rebal.py --out_dir data/unfair_tos_r2 --subsets_dir subsets
MODE=r2_all MODEL_DIR=Equall/Saul-7B-Instruct-v1 DATA_DIR=data/unfair_tos_r2 bash recipes/unfair_tos_saul7b/run_r2_legal.sh

# CLINC150 closed-set: Flat, Tree, TreeOOS625 x 3 subsets, with the Stage-1 gate check (R2-3)
python recipes/clinc150_qwen4b/build_closed_datasets.py --out_dir data/clinc_closed --subsets_dir subsets \
    --domains_json recipes/clinc150_qwen4b/domains.json
RUN_MODE=all MODEL_DIR=Qwen/Qwen3.5-4B DATA_DIR=data/clinc_closed bash recipes/clinc150_qwen4b/run_closed.sh

# CLINC150 open-set (v4)
python recipes/clinc150_qwen4b/build_datasets.py --out_dir data/clinc150 --subsets_dir subsets \
    --domains_json recipes/clinc150_qwen4b/domains.json
MODEL_DIR=Qwen/Qwen3.5-4B DATA_DIR=data/clinc150 bash recipes/clinc150_qwen4b/run_all.sh

# DebugBench Static-12, three seeds (v4)
python recipes/debugbench_coder7b/build_static12.py --out_dir data/debugbench_static12 \
    --slug_splits_json subsets/debugbench_slug_splits.json
MODEL_DIR=Qwen/Qwen2.5-Coder-7B-Instruct DATA_DIR=data/debugbench_static12 bash recipes/debugbench_coder7b/run_static12.sh
```

Single-run diagnostics:

```bash
# Tree4 (legal, one group split in two): needs the first-round legal data
python recipes/unfair_tos_saul7b/build_datasets.py --out_dir data/unfair_tos --subsets_dir subsets
MODEL_DIR=Equall/Saul-7B-Instruct-v1 DATA_DIR=data/unfair_tos bash recipes/unfair_tos_saul7b/run_tree4_ablation.sh

# DebugBench Clean-16 gate probe (Stage 1 only; the script builds its own data)
MODEL_DIR=Qwen/Qwen2.5-Coder-7B-Instruct bash recipes/debugbench_coder7b/run_clean16_probe.sh

# DebugBench 19-class
python recipes/debugbench_qwen4b/build_datasets.py --out_dir data/debugbench --subsets_dir subsets
MODEL_DIR=Qwen/Qwen3.5-4B DATA_DIR=data/debugbench bash recipes/debugbench_qwen4b/run_all.sh
```

The Tree4 and Clean-16 run scripts were written after those runs, to record their settings. Their step
counts, learning rates and seeds match the logged runs; the batch settings and maximum length of the Clean-16
script are not printed in its log and could not be checked; neither script has been executed end to end as
shipped. Wall-clock times of the original runs are in [`tables/timing.md`](tables/timing.md) and
[`tables/timeline.md`](tables/timeline.md).

Reruns on a GPU are not bit-identical. In our own rerun of one CLINC150 configuration with the same data
files and seeds and, as far as the logs can show, the same settings, 174 to 325 of the 5,500 test predictions
changed and All accuracy moved by up to 0.95 pp
([`tables/clinc_closed_rerun.md`](tables/clinc_closed_rerun.md)). Expect that much variation.

The closed-set CLINC150 prompt is about 551 tokens long. `run_closed.sh` sets `MAX_LEN=768`; the training
script prints the number of truncated rows and warns when it is not zero.

---

## Results in more detail

All tables, with notes, are in [`tables/ALL_TABLES.md`](tables/ALL_TABLES.md). The main ones:

### Legal UNFAIR-ToS, 20% of the training clauses (pre-registered, R2-1)

Three arms, five fixed subsets, 148 optimizer steps each, 1,607 test clauses.

| Comparison | Metric | mean diff (pp) | subsets ahead | run-level p | item-bootstrap 95% CI | item-bootstrap p |
|:---|:---|---:|---:|---:|---:|---:|
| Tree - Flat | Macro PR-AUC | +2.75 | 5/5 | 0.0062 | [+0.93, +4.44] | 0.0026 |
| Tree - Flat | Unfair recall at Flat's clean specificity | +1.98 | 3/5 | 0.3264 | [-0.35, +4.22] | 0.1020 |
| Tree - RebalFlat | Macro PR-AUC | +1.95 | 5/5 | 0.0165 | [+0.30, +3.30] | 0.0206 |
| Tree - RebalFlat | Unfair recall at Flat's clean specificity | +1.98 | 4/5 | 0.1416 | [-0.53, +4.19] | 0.1318 |
| RebalFlat - Flat | Macro PR-AUC | +0.80 | 3/5 | 0.3803 | [-0.46, +2.10] | 0.2398 |
| RebalFlat - Flat | Unfair recall at Flat's clean specificity | +0.00 | 3/5 | 1.0000 | [-1.88, +2.16] | 0.9454 |

Six tests; the Bonferroni line is 0.0083. Only Tree - Flat on Macro PR-AUC is below it. The pre-registered
verdict rule (Tree vs RebalFlat, two metrics, line 0.025) is met through Macro PR-AUC. Details, per-subset
values, the seed-only block, exact McNemar tests per run and the full specificity curve:
[`legal20_primary`](tables/legal20_primary.md), [`legal20_tests`](tables/legal20_tests.md),
[`legal20_seeds`](tables/legal20_seeds.md), [`legal20_mcnemar`](tables/legal20_mcnemar.md),
[`legal20_spec_curve`](tables/legal20_spec_curve.md), [`legal20_secondary`](tables/legal20_secondary.md).

Stage-1 data: Tree and RebalFlat rows are built from unfair clauses 61.6% to 62.8% of the time, Flat rows
17.7% to 20.2% ([`legal_stage1_mix`](tables/legal_stage1_mix.md)). The five subsets overlap pairwise by 198
to 234 clauses and each has its own training seed. The Stage-1 gate failed in every legal Tree run
([`legal_gates`](tables/legal_gates.md)).

### Legal UNFAIR-ToS, 100% (pre-registered, R2-2)

Three seeds, 650 steps: no difference on either primary metric
([`legal100_primary`](tables/legal100_primary.md), [`legal100_secondary`](tables/legal100_secondary.md)).
The RebalFlat and Tree4 arms were run on one seed only and are diagnostics
([`legal100_seed42_diag`](tables/legal100_seed42_diag.md)).

### CLINC150 5-shot (151 classes, Qwen3.5-4B)

- **Closed-set prompt, pre-registered rerun (R2-3):** [`clinc_closed_runs`](tables/clinc_closed_runs.md),
  [`clinc_closed_tests`](tables/clinc_closed_tests.md). The archived first runs and the rerun side by side:
  [`clinc_closed_rerun`](tables/clinc_closed_rerun.md).
- **Open-set prompt (v4):** [`clinc_open_runs`](tables/clinc_open_runs.md),
  [`clinc_open_tests`](tables/clinc_open_tests.md).
- Gates and per-run exact tests: [`clinc_gates`](tables/clinc_gates.md),
  [`clinc_mcnemar`](tables/clinc_mcnemar.md).

The in-scope rows of the three 5-shot subsets are disjoint; their OOS rows are drawn from one 100-row pool
and overlap.

### DebugBench (code defect classes)

- **Static-12, three seeds (v4):** [`static12`](tables/static12.md), [`static12_boot`](tables/static12_boot.md), [`static12_runs`](tables/static12_runs.md).
- **19-class, one run; Clean-16, Stage 1 only:** [`debug19`](tables/debug19.md),
  [`debug_gates`](tables/debug_gates.md).

### Chinese case study (not reproducible from this repository)

A production-style study on Chinese text (Qwen3.5-4B) motivated the project. Its test items and per-item
predictions contain source text and are not released; only aggregate counts are shipped
(`artifacts/zh_case/zh_case_summary.json`, rendered in [`zh_case`](tables/zh_case.md),
[`zh_spec_curve`](tables/zh_spec_curve.md), [`zh_checkpoints`](tables/zh_checkpoints.md),
[`zh_composition`](tables/zh_composition.md)). At Flat's specificity Tree detects 33/45 real errors and Flat
30/45 (exact p = 0.3750). It is not a single-factor comparison, its test set was reused during development,
and its test errors are not out-of-distribution. Treat it as a case study, not as evidence.
Labeling disclosure: all test labels and harvested real production errors (n=45 across 4 classes, n=26 for
`huan`) are strictly two-model intersection annotations (`gemini-4-neon` intersected with
`gemini-4-hydrogen-low`) over synthetic or model-polished drafts (zero user private content; zero manual
human gold).

---

## Known limitations

- **Few runs.** Three to five runs per comparison. With three runs a paired t-test needs |t| > 4.30 to
  reach p < 0.05: the +0.70 pp on closed-set CLINC150, positive in all three runs, did not reach it.
- **One positive setting.** The only replicated gain is on one dataset with one backbone and one step
  budget, on a ranking metric.
- **Replicates are not independent.** The legal subsets overlap and each has its own seed; the CLINC150
  subsets share OOS rows.
- **Partly pre-registered.** Round 2 was pre-registered after the first-round results were known. The legal
  Flat and Tree runs on three of the five 20% subsets and on 100% seed 42 pre-date the protocol. The
  closed-set CLINC150 setting was itself introduced after the open-set result was known. Open-set CLINC150,
  DebugBench and the Chinese case were never pre-registered. The launch time of the first Round-2 process
  (CLINC150) was not logged: it lies within minutes of the protocol timestamp and the logs cannot show
  which came first ([`prereg/README.md`](prereg/README.md)).
- **Rerun noise is comparable to some effects** (see the CLINC150 rerun above).
- **No mechanism.** Nothing here explains why the legal gain occurs.
- **Unfinished runs:** [`tables/runs_incomplete.md`](tables/runs_incomplete.md).
- **Round 3 node experiments** use binary nodes, two public datasets, backbones of 1.5 to 1.7 billion
  parameters and short budgets; only H1-H4 were replicated on the second backbone; 17 tests are reported
  without multiplicity correction. OLID tree-versus-flat was stopped early by the experimenter
  ([r3/README.md](r3/README.md)).

## Repository layout

```text
recipes/     training, evaluation and scoring code per benchmark (the code that produced the runs)
subsets/     fixed subset index lists and problem splits (no dataset text)
artifacts/   per-item predictions, per-run result files, data manifests and filtered logs of every run
scripts/     make_all_tables.py, check_docs.py, filter_training_logs.py, zh_case_summarize.py
tables/      generated tables (Markdown and LaTeX), numbers.json, INPUT_SHA256.txt
prereg/      the Round-2 protocol and its RFC 3161 timestamps
r3/          Round 3: its ten timestamped plans, scripts, post-hoc analyses and README (predictions in artifacts/r3_*)
report/      the technical report (main.pdf, its LaTeX source and build script; tables read from tables/)
proof/       SHA-256 manifest of this repository with two RFC 3161 timestamps, VERIFY.sh and MAKE_PROOF.sh
```

## Data, models and licences

- Code in this repository: MIT ([LICENSE](LICENSE)). The licence covers the code and the files generated
  by it; it does not cover the datasets, the models, or the technical report.
- Technical report (`report/main.tex`, `report/main.pdf`): CC BY 4.0.
- Datasets are downloaded by the build scripts and are not redistributed here:
  `coastalcph/lex_glue` (`unfair_tos`, CC-BY-4.0), `clinc/clinc_oos` (`small`, CC-BY-3.0),
  `Rtian/DebugBench` (Apache-2.0). `subsets/` holds index lists and problem identifiers only.
- Backbones: `Equall/Saul-7B-Instruct-v1`, `Qwen/Qwen3.5-4B`, `Qwen/Qwen2.5-Coder-7B-Instruct`, under their
  own licences.
- Round 3: `nyu-mll/blimp` (CC BY 4.0), `christophsonntag/OLID`, `Qwen/Qwen2.5-1.5B-Instruct`,
  `HuggingFaceTB/SmolLM2-1.7B-Instruct` (Apache-2.0); not redistributed.
- `artifacts/` holds identifiers, labels, predictions and probabilities, and no dataset text
  ([artifacts/README.md](artifacts/README.md)).

## Provenance

`proof/` holds a SHA-256 manifest of every file in this repository and two independent RFC 3161 timestamps
of that manifest (DigiCert and Sectigo). `bash proof/VERIFY.sh` checks both on Linux, macOS and Git Bash.
`prereg/` holds the Round-2 protocol and its timestamps (2026-12-11 17:03 UTC), taken before any Round-2
result existed; [`prereg/README.md`](prereg/README.md) says what the logs can and cannot show about the
launch of the first Round-2 process. `r3/prereg/` holds the ten Round-3 plans, each with a DigiCert timestamp
taken before the runs it governs.

## Citation

```bibtex
@techreport{treeskip2026,
  title       = {Tree-to-Skip LoRA versus Equal-Budget Flat Fine-Tuning: A Controlled Evaluation on Three Public Benchmarks},
  author      = {Shigure Kingetsu},
  year        = {2026},
  type        = {Technical report},
  url         = {https://github.com/shigure-kingetsu/tree-skip-lora},
  note        = {Release v1.0.0; report/main.pdf of the repository}
}
```

Questions and corrections: please open an issue at `https://github.com/shigure-kingetsu/tree-skip-lora`.
