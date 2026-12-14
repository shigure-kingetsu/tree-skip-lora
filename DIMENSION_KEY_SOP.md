# How to build a Tree-Skip curriculum, and what our experiments do and do not tell you

A "dimension key" is one question about one aspect of the label ("which group does this belong to?",
"which class inside the group?"). A Tree-Skip curriculum trains on those questions first (Stage 1) and on
the final single-pass question afterwards (Stage 2).

This guide has three parts, and they have different standing:

1. **Procedure** - what we did, step by step. Reproducible from `recipes/`.
2. **Observations** - what the controlled comparisons showed. Every number is in `tables/` and every claim
   is a row of [CONCLUSIONS.md](CONCLUSIONS.md).
3. **Untested suggestions** - design choices we made without a controlled comparison. They may be wrong.

---

## 1. Procedure

**Step 1 - Write the flat task first.** One prompt that asks for the final label, with a closed list of
answer options (single letters, or the label names listed in the prompt). This is the Stage-2 target and the
only prompt used at inference.

**Step 2 - Group the labels into a two-level tree.**
- Level 1 (L1) decides the group. We used two forms: one multi-way question (CLINC150: 10 domains plus
  out-of-scope; DebugBench: clean / syntax / reference) and one yes/no question per group (UNFAIR-ToS:
  three groups of unfair clause types).
- Level 2 (L2) decides the class inside a group, given the group.

**Step 3 - Build the Stage-1 rows.** One row per node decision. For yes/no L1 questions on imbalanced data
we sampled three negatives per positive and included clauses of the other groups among the negatives. This
changes the class balance of Stage 1 a lot: in UNFAIR-ToS 61.6% to 62.8% of the tree rows come from unfair
clauses against 17.7% to 20.2% of the flat rows ([`legal_stage1_mix`](tables/legal_stage1_mix.md)).

**Step 4 - Train Stage 1** on the tree rows for S1 steps (5% warm-up, cosine decay to zero).

**Step 5 - Optionally evaluate the tree nodes on validation** (the "gate"). It costs one extra validation
pass and tells you whether the tree data are sane. It did not predict the final outcome in our experiments
(see "The gate did not separate these cases" below).

**Step 6 - Train Stage 2** from the Stage-1 adapter on the flat rows for S2 steps, with a fresh warm-up and
cosine schedule at 0.4 to 0.5 times the Stage-1 learning rate. No tree rows in Stage 2 for the public
benchmarks.

**Step 7 - Evaluate only the final checkpoint.** Tune any threshold on validation.

**The comparison that matters.** Train `Flat->Flat` with the same S1 and S2, the same schedule, the same
Stage-2 data and the same seed, replacing only the Stage-1 rows by flat rows. If your tree construction
changes the class balance (step 3), also train a rebalanced flat control: flat prompts for exactly the items
and multiplicities of the tree rows (`recipes/unfair_tos_saul7b/build_r2_rebal.py`). Without that control a
gain cannot be attributed to the tree format. Run at least three seeds or subsets per arm.

Settings we used:

| Benchmark | Backbone | LoRA | Steps S1 + S2 | Learning rate S1 -> S2 | Recipe |
|:---|:---|:---|:---|:---|:---|
| UNFAIR-ToS 20% | Saul-7B-Instruct-v1 | r=16 | 72 + 76 | 1e-4 -> 5e-5 | `recipes/unfair_tos_saul7b/` |
| UNFAIR-ToS 100% | Saul-7B-Instruct-v1 | r=16 | 280 + 370 | 1e-4 -> 5e-5 | `recipes/unfair_tos_saul7b/` |
| CLINC150 5-shot | Qwen3.5-4B | r=16 | 120 + 120 | 2e-4 -> 8e-5 | `recipes/clinc150_qwen4b/` |
| DebugBench Static-12 | Qwen2.5-Coder-7B-Instruct | r=16 | 120 + 120 | 1e-4 -> 5e-5 | `recipes/debugbench_coder7b/` |
| DebugBench 19-class | Qwen3.5-4B | r=16 | 60 + 60 | 1.5e-4 -> 6e-5 | `recipes/debugbench_qwen4b/` |

---

## 2. Observations

### Where Tree was ahead

One setting: UNFAIR-ToS with 20% of the training clauses. Macro PR-AUC +2.75 pp against Flat (5/5 subsets,
run-level p = 0.0062) and +1.95 pp against the rebalanced flat control (5/5 subsets, p = 0.0165). Unfair
recall at a matched clean specificity was not reliably different (+1.98 pp, p = 0.3264). See C1 to C4.

### Where it was not

| Setting | Observation | Conclusion row |
|:---|:---|:---|
| UNFAIR-ToS, 100% of the data | no difference on the pre-registered metrics | C5 |
| CLINC150, labels listed in the prompt | no significant difference; the sign changed between two runs of the same configuration | C7 |
| CLINC150, labels not listed in the prompt | Tree behind by 2.82 pp, 3/3 subsets | C9 |
| DebugBench Static-12 | Tree behind in 3/3 seeds (Macro-F1 -2.15 pp) | C10 |
| Duplicating the 50 out-of-scope rows to raise their share in Stage 1 | OOS recall +1.40 / -11.20 / -1.60 pp against Flat on the three subsets; All accuracy -0.10 pp on average | C8 |

### The gate did not separate these cases

- UNFAIR-ToS: by the criterion written in the run script (recall >= 80% and F1 >= 70% for every L1 node)
  no Tree run passed, including the 20% runs where Tree is ahead ([`legal_gates`](tables/legal_gates.md)).
- CLINC150: every gate passed, in the setting where Tree is behind and in the setting with no difference
  ([`clinc_gates`](tables/clinc_gates.md)).
- DebugBench: every tree run had at least one node below the recipe threshold
  ([`debug_gates`](tables/debug_gates.md)).

So the gate is a check of the Stage-1 data, not a predictor of Stage-2 benefit. An earlier version of this
guide stated a hard threshold of 85%; that rule is withdrawn (C6).

### Cost

Stage 1 is cheaper when tree prompts are shorter than the flat prompt and more expensive when they are
longer; the number of steps is the same ([`timing`](tables/timing.md), C13). In the CLINC150 closed-set
setting the flat prompt lists 151 labels and Tree's Stage 1 took 65.2% less time; in the open-set setting
the flat prompt is shorter and Tree's Stage 1 took 34.0% more.

---

## 3. Untested suggestions

None of the following was compared against an alternative under controlled conditions. They describe what
we did, not what is known to work.

- **Label wording.** We named groups and classes with everyday phrases rather than codes. We never trained
  a version with opaque names.
- **Tree depth and width.** All trees have two levels. Splitting one legal group into two (Tree4) was tried
  on a single seed and looked no better ([`legal100_seed42_diag`](tables/legal100_seed42_diag.md)); that is
  one run, not a result.
- **Multi-way versus yes/no L1.** The yes/no form was used only on UNFAIR-ToS and the multi-way form only on
  CLINC150 and DebugBench, so the two forms were never compared on the same task.
- **Negative sampling ratio.** Three negatives per positive was fixed in advance and never varied.
- **Learning-rate ratio between the stages.** 0.4 to 0.5, never varied.
- **Tasks that need counting or multi-step reasoning.** In the 19-class DebugBench setting, which includes
  "how many bugs" classes, both arms reached about 47% Top-1 ([`debug19`](tables/debug19.md)). That is one
  run per arm and says nothing specific about Tree-Skip.

If you test any of these properly, a table of per-run differences is worth more than a rule of thumb.
