# Round 3 (follow-up, 2026-12-12 and 2026-12-13 UTC)

Round 3 asked where a tree of LoRA adapters is useful at all. It has two parts:

1. **More Tree->Skip versus Flat->Flat comparisons** (the method of Rounds 1 and 2): the Chinese task at four
   data sizes, OLID, and a timestamped prediction that Tree is better calibrated. **All null or refuted.**
2. **Node-level adapter allocation** (how trees of adapters are used in practice: nodes that agree share an
   adapter, nodes with different logic get their own, an immature node lives in a separate experimental
   adapter until it is merged). Public data only (BLiMP + OLID), two small backbones, 7 confirmatory seeds,
   three plans timestamped before their confirmatory runs. **10 of 17 pre-registered hypotheses hold.**

Every number below is in [`tables/`](../tables/ALL_TABLES.md) and is recomputed by
`python scripts/make_all_tables.py` from `artifacts/r3_*`.

---

## Part 2 first: node-level adapter allocation

### Setup (from `prereg/PLAN_NODES.md`)

- Five BLiMP phenomena are five yes/no nodes ("does this sentence contain an error of type X?"). Per seed,
  four of them are the **old nodes**, trained into one main LoRA adapter A (r 16, 1,600 rows, 300 steps).
  The fifth is the **similar new node**. OLID "is this tweet offensive?" is the **different-logic new node**.
- Ways to add a new node: **SH** = fork of A trained on the new node only (a separate experimental adapter;
  the old nodes stay on A); **SHR** = A continued on the new node plus 400 replayed old rows (merged into the
  main adapter); **SEP** = a fresh adapter; **MG** = A and a fresh adapter merged by adding LoRA weights.
- Old-node drop = A's mean accuracy on the old nodes minus the adapter's (points). New-node score = AUC of
  p(Yes) x 100. Backbones Qwen2.5-1.5B-Instruct and SmolLM2-1.7B-Instruct.
- Decision rule fixed in each plan: predicted sign on at least 6 of the 7 seeds (1, 3-8) and paired
  t-test p < 0.05. Seed 2 was the pilot of each plan and is in no test.

### What holds ([`r3_nodes_prereg`](../tables/r3_nodes_prereg.md))

| Claim | Hyp. | Mean | Seeds | p |
|:---|:--|--:|--:|--:|
| Training a **similar** node into a shared adapter without replay destroys the old nodes far more than a different-logic node does (Qwen; SmolLM2) | H1, H1b | +37.40; +34.24 | 7/7; 7/7 | <0.0001; <0.0001 |
| With replay the damage is small but not zero (old-node drop, Qwen; SmolLM2) | H3, H3b | +3.53; +3.81 | 7/7; 7/7 | 0.0051; 0.0028 |
| Weight merging also hurts a similar node's neighbours more than a different-logic node's | H8 | +7.07 | 7/7 | 0.0033 |
| With a short budget (40 steps) a **fork** of the main adapter learns a similar node better than a fresh adapter (Qwen; SmolLM2) | H2, H2b | +8.44; +10.15 | 7/7; 7/7 | 0.0027; 0.0204 |
| The same for a node that restates an old node in new wording | H7 | +16.05 | 7/7 | 0.0125 |
| The fork advantage depends on similarity: it exists for the similar node, not for the different-logic node (40 steps; 25 training rows) | H4, H4b, H11 | +8.65; +10.12; +14.89 | 7/7 each | 0.0013; 0.0220; 0.0040 |
| 50 replay rows leave more forgetting than 400 | H13 | +6.84 | 7/7 | 0.0017 |

### What does not hold

| Hypothesis | Hyp. | Mean | Seeds | p |
|:---|:--|--:|--:|--:|
| A conflicting node does more damage than a same-meaning paraphrase node (the damage tracks how much the new node has to learn) | H5 | +13.67 | 3/7 | 0.1776 |
| The same with replay | H6 | +2.02 | 6/7 | 0.0671 |
| Merging weights hurts old nodes more than continued training with replay | H9 | +3.81 | 6/7 | 0.0532 |
| With only 25 rows the fork beats a fresh adapter on the similar node (right sign on every seed, spread too large) | H10 | +11.49 | 7/7 | 0.0645 |
| Mislabelled paraphrase data lowers the old node it restates | H12 | +2.82 | 6/7 | 0.0942 |

### Secondary observations ([`r3_nodes_secondary`](../tables/r3_nodes_secondary.md), descriptive)

- **The fork advantage disappears with data.** Similar node, fork minus fresh: +6.21 with 100 rows,
  -0.16 with 400 rows (150 steps). For the different-logic node it is -3.40 with 25 rows.
- **A fork does not replace data.** Fork with 25 rows minus fresh with 100 rows: -10.35 (0/7, p = 0.0015);
  minus fresh with 400 rows: -21.80 (0/7, p = 0.0020).
- **Bad data shows at the node that received it.** Mislabelled paraphrase data lowers that node's accuracy
  by 89.82 points in a separate adapter and 92.07 in the shared adapter (7/7, p < 0.0001), while the three
  unrelated old nodes in the same shared adapter move by -0.36 (3/7, p = 0.7449).
- **A little replay does most of the work.** 50 replay rows instead of none: -34.85 points of old-node drop
  (0/7, p < 0.0001).
- **Weight merging learns the new node worse than a fresh adapter** in all four merged cells (0/7 seeds
  ahead in each).

### What this means for building a tree of adapters

- Put a node with **different logic** in its own adapter: it gains nothing from a fork and costs little
  either way.
- A **similar** node is where both the benefit and the risk are: a fork learns it faster while data are
  scarce, but training it into the shared adapter without replay wipes out its neighbours, and even with
  replay a few points are lost. Keep it in a separate experimental adapter until it is mature, and merge
  with replay.
- Per-node evaluation, which a tree gives by construction, localises bad training data to the node that
  received it. **This was not compared with a flat model** evaluated per class, so no advantage over flat
  training is claimed.
- Scope: two backbones of 1.5 to 1.7 billion parameters, LoRA rank 16, binary nodes from two public
  datasets, short budgets (25 to 400 rows, 40 to 150 steps). Only H1-H4 were replicated on the second
  backbone. 17 tests with no multiplicity correction.

---

## Part 1: more Tree->Skip versus Flat->Flat comparisons (all null)

- **Chinese defect localisation** (non-public data, aggregates only, [`r3_zh`](../tables/r3_zh.md);
  `prereg/PLAN_R3*.md`). Strict accuracy Tree - Flat: -0.44 at N = 1,600 (1/5 seeds, p = 0.4141),
  -0.48 at N = 100, -0.68 at N = 400 (1/5, p = 0.1678), and -0.26 when both arms see the same 200 sentences
  per seed (3/5, p = 0.6841). Real-error PR-AUC does not differ either. At N = 100 Tree kept more random-clean
  sentences clean (+11.40, 5/5, p = 0.0356) and detected fewer real errors (-5.60). The pre-registered
  reading "Tree helps" is met by no design.
- **Calibration prediction** (`prereg/PREDICTION_CALIBRATION.md`, [`r3_calib`](../tables/r3_calib.md)).
  On legal 20% Tree had lower NLL and ECE than Flat on 5/5 subsets, so we timestamped the prediction that
  it would hold on new runs. It failed: on Chinese N = 1,600 Tree has the **higher** NLL (+0.0326, 0/4
  seeds lower, p = 0.0050) and ECE (+0.0081, p = 0.0042); at N = 400 and N = 100 it is not met either.
- **OLID tree versus flat** (`prereg/PLAN_OLID*.md`, [`r3_olid`](../tables/r3_olid.md)): round A was
  undertrained and stopped by its own rule; round B was stopped by the experimenter after 2 of 5 seeds
  (see deviations). No test.

## Deviations from the plans

- **OLID round B** was stopped although its stop rule had not triggered (Flat's mean Macro-F1 was just
  above the floor of 35): the arms were within 1-2 points and the GPU was needed for the Chinese runs.
- **Chinese N = 1,600, Tree seed 2**: the first attempt ran out of GPU memory in Stage 2 and evaluated the
  untrained base model; it was discarded and re-run. The calibration test uses the re-run.
- **PLAN_EXTRA pilot**: a bug in `run_extra.sh` (the initial adapter was not passed to the training
  process) was found and fixed on the pilot seed, before any confirmatory run.
- **PLAN_MORE, seed 7, cell SEP_compat_n25**: training failed while loading a kernel package (an online
  check of the package publisher failed). The same command was re-run once after the queue ended and
  succeeded; no setting was changed.
- `scripts/zh/train_r3.py` is shipped with its comments translated to English; the code is unchanged.

## Files

| Path | Content |
|:---|:---|
| `prereg/` | The ten timestamped plans of Round 3 (Markdown, RFC 3161 query and DigiCert token each). |
| `scripts/nodes/` | Data builders, run scripts, weight merging and scoring of Part 2, as run (paths of the training machine). |
| `scripts/zh/`, `scripts/olid/` | Data builders, training, run and scoring scripts of Part 1. The Chinese data are not released. |
| `scripts/posthoc/` | Calibration and other post-hoc analyses; `calib_new.py` and `../scripts/zh/score_r3_agg.py` wrote the aggregates in `artifacts/r3_zh/`. |
| `posthoc/` | Outputs of exploratory post-hoc analyses of the shipped legal predictions (selective risk, per-class differences, confusions, NLL split, Stage-2 loss). Not tests; not quoted in the documents. |
| `../artifacts/r3_nodes/` | Per-item predictions (item id, gold, prediction, probabilities; gzip) of every confirmatory node-level cell, and the node assignment per seed. |
| `../artifacts/r3_zh/`, `../artifacts/r3_olid/` | Aggregate JSON files of Part 1. |

### Timestamps

Each token below is a DigiCert RFC 3161 token over the SHA-256 of the Markdown file of the same name.

| Plan | DigiCert time | SHA-256 |
|:---|:---|:---|
| `PLAN_R3.md` | 2026-12-12 23:51:01 UTC | `3a3ab194202ed91a33a6290d3637b996e7be1bc30b5b58eeb0e450754207f56b` |
| `PLAN_OLID.md` | 2026-12-12 23:54:59 UTC | `9cb84ea6b1038e28d2ffa458d8592a7a1a2d55c37711fa918aacfa532cadf49d` |
| `PLAN_R3_ADDENDUM1.md` | 2026-12-13 00:16:57 UTC | `84068d598842189e2fd69810f2a72fbf31af363131b78198387a93295ac1f16f` |
| `PLAN_OLID_ADDENDUM1.md` | 2026-12-13 00:35:24 UTC | `eec45eee69cbe5fd6635494ff8b862df6c716e28d1b595e32a0f69a75050a508` |
| `PREDICTION_CALIBRATION.md` | 2026-12-13 00:56:28 UTC | `b226f220657a1fc2b4174caee999c59ae4f59ea1e7387bde74ec51f840e73c34` |
| `PLAN_R3_ADDENDUM2.md` | 2026-12-13 01:40:30 UTC | `1a76901cd83f2e691a486275e4f2b649dffd71f3718a2c0c412eec62a1d86f10` |
| `PLAN_R3_ADDENDUM3.md` | 2026-12-13 06:51:54 UTC | `09134b42c06567ec3adbde44754729a021eff728bba6685aaf66cd0b82259455` |
| `PLAN_NODES.md` | 2026-12-13 11:18:48 UTC | `1958239f17e3ff3de53c50f4533aa36404721a62b6eaf55c593dfe059a4ed9fa` |
| `PLAN_EXTRA.md` | 2026-12-13 15:15:16 UTC | `adf8b712a23bbe9e6735fce4091b7014ff4de77852761a32cd59db755ad29967` |
| `PLAN_MORE.md` | 2026-12-13 17:59:16 UTC | `778f61a53cb437b1c0f66197d2858725c8d28e221c6ed41bb610f7444c922a06` |

```bash
cd r3/prereg
sha256sum PLAN_NODES.md                                  # compare with the table
openssl ts -reply -in PLAN_NODES_digicert.tsr -text      # "Message data" is the same hash; "Time stamp" is the time above
```

### Data and models

BLiMP (`nyu-mll/blimp`, revision `877fba08`, CC BY 4.0), OLID (`christophsonntag/OLID`),
`Qwen/Qwen2.5-1.5B-Instruct`, `HuggingFaceTB/SmolLM2-1.7B-Instruct` (Apache-2.0). Only item ids, labels,
predictions and probabilities are shipped, no sentence or tweet text.
