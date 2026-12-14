# Conclusions (single source of truth)

Every statement about results in `README.md`, `README_zh.md`, `DIMENSION_KEY_SOP.md` and the technical
report must be one of the rows below, or weaker. Every number is copied from `tables/`, which is generated
by `python scripts/make_all_tables.py` from the per-item prediction files in `artifacts/`.
`python scripts/check_docs.py` fails if a number in the documents is not in the tables.

## How to read this file

- **Tree** = `Tree->Skip`: Stage 1 trains on tree-node prompts, Stage 2 on the flat target.
  **Flat** = `Flat->Flat`: both stages train on the flat target. Both arms run the same number of optimizer
  steps with the same learning-rate schedule, the same Stage-2 data and the same seed; only the final Stage-2
  checkpoint is evaluated; thresholds are tuned on the validation split only.
- **RebalFlat** = `RebalFlat->Flat`, a control arm: its Stage 1 uses flat prompts for exactly the clauses,
  with the same multiplicity, that Tree's Stage 1 uses. It differs from Tree only in the prompt format.
- **Run-level p** = two-sided paired t-test with the training run (a subset or a seed) as the unit. This is
  the primary inference.
- **Item bootstrap** = 10,000 paired resamples of the test items with the trained models held fixed. It
  measures test-set sampling error for the runs that exist, not run-to-run training variance.
- **Significant** is used only when the run-level p is below the Bonferroni line of its family in
  `tables/multiplicity.md`. A raw p below 0.05 is reported as a raw p, nothing more. The protocol fixed the
  primary metrics, the comparisons and the verdict rules but not how tests are grouped into families: the
  grouping by experiment was chosen at analysis time, so the table also gives the line for all twelve
  primary tests together (0.0042), which no test passes.
- pp = percentage points. "v4" = runs made before the Round-2 protocol; "R2" = runs made under the Round-2
  protocol (`prereg/PROTOCOL_R2_redacted.md`), which is timestamped 2026-12-11 17:03 UTC. Every R2 result
  is later than that timestamp; the launch time of the first R2 process was not logged and lies within
  minutes of it (see "Runs that were started and not finished, and post-hoc settings").

## Conclusions

| # | Conclusion | Numbers | Test | Replication | Scope and caveats | Evidence (`tables/`) |
|:--|:--|:--|:--|:--|:--|:--|
| C1 | In low-resource legal clause classification (UNFAIR-ToS, 20% of the training clauses, Saul-7B) Tree ranks unfair clauses better than equal-budget Flat. | Macro PR-AUC 87.93 vs 85.18: +2.75 pp; per subset +1.61, +2.95, +4.39, +1.64, +3.18. | Run-level t(4) = +5.28, p = 0.0062: below the Bonferroni line 0.0083 of the six R2-1 primary tests (significant by the rule above), above the line 0.0042 for all twelve R2 primary tests. 95% t-interval [+1.31, +4.20]. Item bootstrap [+0.93, +4.44], p = 0.0026. | 5/5 subsets. On the fixed subset s0, 3/3 training seeds (+1.49 pp, p = 0.0064). 4/4 of the run pairs trained entirely after the protocol was stamped. | One dataset, one backbone, 148 optimizer steps, a ranking metric. The five subsets overlap and each has its own training seed. Subsets s0-s2 of this comparison existed before the protocol. | `legal20_primary`, `legal20_tests`, `legal20_seeds` |
| C2 | That gain is not explained by Stage-1 class rebalancing alone. | Tree vs RebalFlat: +1.95 pp Macro PR-AUC; per subset +1.02, +3.13, +1.31, +3.18, +1.13. RebalFlat vs Flat: +0.80 pp. | Tree - RebalFlat: t(4) = +3.97, p = 0.0165: below the 0.025 line of the two tests of the pre-registered verdict rule, above the 0.0083 line of all six primary tests. Item bootstrap [+0.30, +3.30], p = 0.0206. RebalFlat - Flat: p = 0.3803. | 5/5 subsets. On the seed block 3/3 seeds, but smaller (+0.93 pp, p = 0.1043). | Same as C1. This is the pre-registered R2-1 verdict "supports tree structure"; it is met through Macro PR-AUC only (see C3). | `legal20_tests`, `legal20_seeds`, `legal_stage1_mix`, `prereg_verdicts` |
| C3 | At a matched operating point there is no reliable recall gain. | Unfair recall at Flat's clean specificity: Tree 83.02, RebalFlat 81.05, Flat 81.05. Tree - Flat +1.98 pp; Tree - RebalFlat +1.98 pp. | t(4) = +1.12, p = 0.3264 and t(4) = +1.83, p = 0.1416. Item bootstrap p = 0.1020 and 0.1318. | 3/5 and 4/5 subsets. | Second pre-registered primary metric of R2-1: not met. At each arm's own validation threshold Tree flags more clauses: unfair recall +4.07 pp (5/5 subsets, raw p = 0.0483, not significant after correction) with clean specificity -0.25 pp. | `legal20_primary`, `legal20_tests`, `legal20_secondary`, `legal20_spec_curve`, `legal20_mcnemar` |
| C4 | Hard-decision F1 on legal 20% shows no reliable difference. | Tree - Flat: Global Val-T Micro-F1 +1.26 pp (4/5, p = 0.0758); per-class Val-T Micro-F1 +0.44 pp (3/5, p = 0.5265); official 9-class Macro-F1 +0.70 pp (3/5, p = 0.4589); Argmax Micro-F1 +0.93 pp (3/5, p = 0.5640). | Run-level t; 42 secondary tests, Bonferroni line 0.0012. | Mixed signs across subsets. | Descriptive. | `legal20_secondary` |
| C5 | With all the training data (legal 100%) Tree and Flat are indistinguishable on the pre-registered metrics. | Macro PR-AUC +0.46 pp (per seed +1.34, -0.80, +0.84). Global Val-T Micro-F1 +0.05 pp (-1.43, -0.01, +1.58). | t(2) = +0.71, p = 0.5506 and t(2) = +0.05, p = 0.9623. | 2/3 and 1/3 seeds. | Pre-registered R2-2 verdict: null. Several secondary hard-decision metrics are lower for Tree in 3/3 seeds (Argmax Micro-F1 -1.21 pp, raw p = 0.0282; Test Top-1 -0.31 pp, p = 0.0820); none is below the Bonferroni line 0.0031. | `legal100_primary`, `legal100_secondary` |
| C6 | The Stage-1 validation gate did not predict whether Tree helps. | Legal: 0 of 7 Tree 20% runs and 0 of 3 100% runs pass the gate written in the run script (13 of 21 L1 nodes fail in the 20% runs), yet 20% is where the gain is. CLINC150: every gate passes, both in the open-set setting (Tree behind) and in the closed-set setting (no significant difference). DebugBench: every tree run has at least one node below the recipe threshold. | Counts. | All Tree runs. | The earlier rule "a gate of at least 85% is a precondition for a gain" is withdrawn. Gates are reported as diagnostics only; the legal gate uses recall and F1, the other benchmarks use accuracy. | `legal_gates`, `clinc_gates`, `debug_gates` |
| C7 | CLINC150 5-shot with the labels listed in the prompt (closed-set): no significant difference, and the sign of the overall-accuracy difference is not stable across reruns. | R2 runs (published script): All accuracy 91.58 vs 90.87: +0.70 pp (+1.07, +0.44, +0.60); OOS F1 +0.79 pp; in-scope accuracy +0.75 pp. Archived v4 runs of the same configuration: All accuracy -0.24 pp (+0.05, -0.04, -0.73); OOS recall -3.57 pp. | R2: t(2) = +3.68, p = 0.0664, above the line 0.0125: not significant; OOS F1 p = 0.2878. Item bootstrap [+0.36, +1.04], p < 0.0002. | R2 3/3 subsets, v4 1/3 subsets. | By the pre-registered R2-3 rule Tree is not shown to outperform Flat on overall accuracy (C8). Rerunning one configuration moved All accuracy by up to 0.95 pp and OOS recall by up to 4.00 pp and changed 174 to 325 of the 5,500 predictions. | `clinc_closed_runs`, `clinc_closed_tests`, `clinc_closed_rerun`, `clinc_closed_v4_tests`, `clinc_mcnemar` |
| C8 | Duplicating the 50 OOS rows in Tree's Stage 1 to match Flat's OOS share (TreeOOS625) did not help. | TreeOOS625 - Flat: OOS recall +1.40, -11.20, -1.60 pp; All accuracy +1.31, -1.76, +0.16 pp (mean -0.10 pp). | t(2) = -0.11, p = 0.9237. | All accuracy positive in 2/3 subsets; OOS recall within -1.0 pp in 1/3. | Pre-registered R2-3 criterion not met. | `clinc_closed_tests`, `prereg_verdicts` |
| C9 | CLINC150 5-shot without the labels in the prompt (open-set): Tree is behind in every subset. | All accuracy 83.52 vs 86.33: -2.82 pp (-1.85, -2.24, -4.36); OOS recall -9.93 pp. | t(2) = -3.61, p = 0.0689. Item bootstrap [-3.34, -2.30], p < 0.0002. | 0/3 subsets. | v4 runs, not pre-registered. Both arms emit many strings that are not labels (Flat 362 to 559 per run, Tree 596 to 706). Scoring such strings as OOS shrinks the gap to 90.81 vs 91.95. | `clinc_open_runs`, `clinc_open_tests` |
| C10 | DebugBench Static-12: a small disadvantage for Tree in all three seeds. | Macro-F1 78.73 vs 80.88: -2.15 pp (-1.66, -3.12, -1.67). Macro PR-AUC -2.27 pp (-2.63, -1.46, -2.73). Top-1 -0.87 pp. | t(2) = -4.43, p = 0.0473; t(2) = -5.60, p = 0.0305; Top-1 p = 0.1567. Bonferroni line 0.0050: none significant. Item bootstrap p = 0.1010 and 0.0502. | 0/3 seeds positive on all three metrics. | v4 runs, not pre-registered; 308 test programs. | `static12`, `static12_boot`, `static12_runs` |
| C11 | DebugBench 19-class and the Clean-16 probe carry no evidence about the method. | 19-class: Top-1 47.49 vs 47.76, one run per arm; exact McNemar test on Top-1 (48 items only Tree gets right, 50 only Flat), p = 0.9196. Clean-16: Stage 1 only, no Flat arm. | Exact McNemar. | 1 run. | The planned 19-class subsets s1 and s2 were not completed. | `debug19`, `debug_gates`, `runs_incomplete` |
| C12 | Chinese case study (non-public data): no difference at matched specificity. | Real errors detected at Flat's random-clean specificity: 33/45 vs 30/45 (4:1, exact p = 0.3750). At the raw operating points: 36/45 vs 30/45 (6:0, exact p = 0.0312) together with more false alarms (random-clean kept clean 374/400 vs 383/400; 3:12, p = 0.0352); exact localization 31/45 vs 27/45 (4:0, p = 0.1250). | Exact McNemar. | 1 run per arm. | Not a single-factor comparison: Stage 2 contains 800 tree-node rows and 430 replay rows, and Flat's Stage 1 is a sample of that file. The 45 real errors were scored by 117 evaluation files during development. Six Tree checkpoints were scored on the test set (31 to 37 detections) but only one Flat checkpoint. 1,798 training rows come from the same real-error pool, so the test errors are not out-of-distribution. A case study, not evidence. | `zh_case`, `zh_spec_curve`, `zh_checkpoints`, `zh_composition` |
| C13 | Tree's Stage 1 is cheaper whenever tree prompts are shorter than flat prompts. | Stage-1 time vs Flat: legal -40.7% (20%) and -40.9% (100%), CLINC150 closed-set -65.2%, Static-12 -26.7%. Stage 1 + 2: -19.8%, -17.6%, -32.6%, -13.3%. Including the optional gate pass: -3.3%, -13.8%, -28.5%, -12.4%. Open-set CLINC150, where the flat prompt is the shorter one: Stage 1 +34.0%. | Wall-clock seconds from the training logs, one RTX 3090. | 3 to 7 runs per cell. | Both arms run the same number of optimizer steps; the saving is fewer tokens per step, nothing else. | `timing` |
| C14 | Round 3, node-level adapters: a new node that is similar to the old nodes of a shared adapter interferes with them far more than a different-logic node. | Old-node drop without replay, similar minus different-logic node: +37.40 points (Qwen2.5-1.5B), +34.24 (SmolLM2-1.7B). After weight merging: +7.07. | Paired t over 7 seeds: p < 0.0001, p < 0.0001, p = 0.0033. | 7/7 seeds in all three; H1 replicated on the second backbone. | Pre-registered (PLAN_NODES H1, PLAN_EXTRA H1b and H8). BLiMP grammar nodes and OLID, binary nodes, LoRA rank 16, 150 steps. | `r3_nodes_prereg`, `r3_nodes_cells` |
| C15 | Training a similar node into the shared adapter with replay still costs the old nodes a little, and less replay costs more. | Old-node drop with 400 replay rows: +3.53 (Qwen), +3.81 (SmolLM2). 50 replay rows minus 400: +6.84. 50 replay rows minus none: -34.85. | p = 0.0051, p = 0.0028, p = 0.0017; the last is descriptive (p < 0.0001). | 7/7 seeds each. | Pre-registered (H3, H3b, H13). | `r3_nodes_prereg`, `r3_nodes_secondary` |
| C16 | With a short budget, a fork of the shared adapter learns a similar node better than a fresh adapter; the advantage depends on similarity and disappears with data. | Fork minus fresh, new-node AUC at 40 steps: +8.44 (Qwen), +10.15 (SmolLM2); paraphrase node: +16.05. Similar minus different-logic advantage: +8.65 and +10.12 at 40 steps, +14.89 with 25 rows. Secondary: +6.21 with 100 rows, -0.16 with 400 rows; fork with 25 rows minus fresh with 100 rows -10.35, with 400 rows -21.80. | p = 0.0027, 0.0204, 0.0125, 0.0013, 0.0220, 0.0040; secondary p = 0.0896, 0.3970, 0.0015, 0.0020. | 7/7 seeds for every pre-registered contrast. With 25 rows the fork-minus-fresh difference alone is positive on 7/7 seeds but not significant (+11.49, p = 0.0645, H10 not supported). | Pre-registered (H2, H2b, H7, H4, H4b, H11; H10 failed). A fork does not replace data. | `r3_nodes_prereg`, `r3_nodes_secondary` |
| C17 | Per-node evaluation localises mislabelled training data to the node that received it. | Paraphrase-node accuracy, clean minus mislabelled data: +89.82 points (separate adapter), +92.07 (shared adapter with replay); the three unrelated old nodes of the shared adapter: -0.36. | Descriptive: p < 0.0001, p < 0.0001, p = 0.7449. | 7/7, 7/7, 3/7 seeds. | Secondary contrasts of PLAN_MORE. The pre-registered H12 (mislabelled paraphrase data lowers the old node it restates) is not supported: +2.82, 6/7, p = 0.0942. No flat model was evaluated per class for comparison, so no advantage over flat training is claimed. | `r3_nodes_secondary`, `r3_nodes_prereg` |
| C18 | Not supported in Round 3: a conflicting node does more damage than a same-meaning paraphrase node, and weight merging hurts old nodes more than replay. | H5 +13.67 (3/7 seeds); H6 +2.02 (6/7); H9 +3.81 (6/7). | p = 0.1776, 0.0671, 0.0532. | - | Secondary: the paraphrase node alone, without replay, drops the three unrelated old nodes by +31.57 (6/7, p = 0.0071), so the damage tracks how much the new node has to learn rather than conflict itself. | `r3_nodes_prereg`, `r3_nodes_secondary` |
| C19 | Round 3, Chinese task (non-public data): Tree->Skip is not better than Flat->Flat at any of four designs. | Strict accuracy Tree - Flat: -0.44 (N = 1,600), -0.48 (N = 100), -0.68 (N = 400), -0.26 (same 200 sentences per seed). | p = 0.4141, 0.6667, 0.1678, 0.6841. | Tree ahead on 1/5, 3/5, 1/5, 3/5 seeds. | Pre-registered (PLAN_R3 and addenda). Aggregates only; the test set was used during earlier development. | `r3_zh` |
| C20 | The timestamped prediction "Tree is better calibrated than Flat" is refuted. | Chinese N = 1,600: Tree - Flat NLL +0.0326, ECE +0.0081 (higher, not lower). N = 400 and N = 100: not met. OLID: only 2 seeds, not testable. | p = 0.0050, p = 0.0042. | Tree lower on 0/4 seeds for both metrics at N = 1,600. | The source of the prediction (legal 20%: NLL and ECE lower on 5/5 subsets) was post hoc. | `r3_calib` |

## Pre-registered rules and outcomes

`tables/prereg_verdicts.md` puts each rule of the protocol (`prereg/PROTOCOL_R2_redacted.md`) next to the
observed numbers. In short:

- **R2-1 (legal 20%)**: "supports tree structure" is met, through Macro PR-AUC only (C1, C2); the second
  primary metric is not met (C3).
- **R2-2 (legal 100%)**: null (C5).
- **R2-3 (CLINC150 closed-set)**: the reproduction check failed on one of four values (the fresh Tree run on
  s0 scored 91.93, above the v4 range [89.85, 91.58]), so all three subsets were rerun with the published
  script and R2 supersedes v4; the OOS-ratio criterion is not met (C7, C8).

Not everything was new information when the protocol was stamped: the Flat and Tree runs on legal subsets
s0-s2 and on legal 100% seed 42 already existed. The RebalFlat arm, subsets s3-s4, the extra seeds and all
R2 CLINC150 runs did not.

## Statements in earlier versions that are withdrawn or corrected

| Earlier statement (v3 / v4 documents) | Status | What the data show | Evidence (`tables/`) |
|:--|:--|:--|:--|
| Chinese case: real-error detection +13.33 pp (p = 0.0042) and exact localization +8.89 pp (p = 0.0306), "genuine OOD generalization", "even at matched clean specificity". | Withdrawn. | C12. With a 6:0 or 4:0 split an item bootstrap necessarily returns p of 0.0049 and 0.0363; the exact tests give 0.0312 and 0.1250, and at matched specificity the difference is 33 vs 30 (p = 0.3750). | `zh_case`, `zh_spec_curve` |
| Chinese case: "zero Stage-2 replay", "strictly mirrored single-factor control", "13,947 skip rows", "4,800 flat skip rows". | Withdrawn. | The 13,947 Stage-2 rows are 9,517 flat localization rows, 3,200 dimension-judgement rows, 800 tree-node rows and 430 replay rows; Flat's Stage 1 is a 4,800-row sample of that file. | `zh_composition` |
| Chinese case: real-error PR-AUC "74.16 vs 71.64" (against random-clean negatives) and "70.62 vs 67.69" (against all clean). | Corrected. | Those values ranked positives first among tied scores. With the tie-safe definition used for the legal task: 73.39 vs 71.14 and 69.83 vs 67.17. | `zh_case` |
| Chinese case: Stage-1 gate "Pass (>90%)". | Withdrawn. | No validation gate output was kept for the Chinese runs; the statement cannot be checked. | - |
| "Gains require Stage-1 gates of at least 85%" and the three "exact conditions". | Withdrawn. | C6. It was a post-hoc partition of six results with direct counterexamples. | `legal_gates`, `clinc_gates`, `debug_gates` |
| `DIMENSION_KEY_SOP.md`: "5 Rules" and "four prerequisites", among them that labels must stay close to everyday concepts. | Withdrawn as rules. | None was tested with a control. The SOP now lists steps, observations and untested suggestions separately. | - |
| Legal 20% gate column "L2 87-100%; L1 Rec 85-96% (K3 prec weak)". | Corrected. | By the criterion in the run script (recall >= 80% and F1 >= 70%) every legal Tree run fails; K1 fails in 6 of the 7 Tree 20% runs. | `legal_gates` |
| `score_lexglue.py --enforce_gate` "enforces" the gate. | Corrected. | The flag only printed a warning and training went on. The gate is now reported as a diagnostic; `--strict_abort` stops the run when it fails. | `legal_gates` |
| Legal 20%: "unfair recall +5.63 pp (p < 0.0001) at unchanged clean specificity". | Corrected. | That p was an item bootstrap over the three v4 runs (+5.62 pp, run-level p = 0.1038). Over five subsets: +4.07 pp at each arm's own threshold (raw p = 0.0483), +1.98 pp at Flat's specificity (p = 0.3264). | `legal20_v4_3subsets`, `legal20_secondary`, `legal20_tests` |
| Legal 20%: "Global Val-T Micro-F1 +2.01 pp (p = 0.0500)" printed in bold as significant. | Withdrawn. | Over five subsets +1.26 pp, p = 0.0758; over the three v4 subsets the item-bootstrap p is 0.0552. | `legal20_secondary`, `legal20_v4_3subsets` |
| Legal 20%: "Macro PR-AUC +2.98 pp (p = 0.0170)". | Superseded by C1. | Three v4 subsets: +2.98 pp, run-level p = 0.0652 (item bootstrap p = 0.0166). Five subsets: +2.75 pp, run-level p = 0.0062. | `legal20_v4_3subsets`, `legal20_tests` |
| Legal 100%: "Macro PR-AUC still higher (+1.35 pp)", "hard F1 trails by -0.55 to -1.87 pp". | Superseded by C5. | Those were seed 42 only. Three seeds: Macro PR-AUC +0.46 pp, p = 0.5506. | `legal100_primary`, `legal100_secondary` |
| Tree4 (K3 split) "trails by -1.43 to -3.58 pp" and "confirmed" that K3 is inherently fuzzy. | Downgraded to a single-run observation. | One seed. Against Flat the eight hard-F1 columns range from -0.54 to -3.58 pp; no test is below the Bonferroni line 0.00096. No causal reading. | `legal100_seed42_diag`, `legal20_tree4_diag` |
| "429 s vs 738 s", "-42% Stage-1 time". | Corrected. | 433 s vs 731 s, -40.7%. | `timing` |
| CLINC150 closed-set: "in-scope accuracy +0.50 pp (p = 0.0012)", "cross-domain errors -13.5% (p = 0.0036)", "direct mechanistic evidence that the hierarchy was internalized". | Withdrawn. | Those p-values were item bootstraps over the archived v4 runs; the run-level p-values are 0.4453 and 0.3021, in-scope accuracy was lower for Tree on s2 (-0.56 pp), and OOS recall fell by 3.57 pp. No mechanism was tested. Superseded by C7. | `clinc_closed_v4_tests`, `clinc_closed_rerun` |
| Causal explanations without a control: "Flat spends 2x more steps memorizing hidden strings"; the legal 100% result "showing that" rebalancing "introduces prior-shift drift". | Withdrawn. | No run isolates either mechanism. The only controlled attribution in this project is the RebalFlat arm (C2). | `legal20_tests` |
| CLINC150 closed-set presented as reproducible from the repository. | Corrected. | The v4 repository had no closed-set run script, and the default `MAX_LEN` of 256 silently cut the 551-token prompt from the end. `recipes/clinc150_qwen4b/run_closed.sh` now fixes the settings (MICRO=4, ACCUM=8, MAX_LEN=768), `train_lora.py` reports truncated prompts, and the R2 runs were made with it. The v4 logs do not print these settings; they were reconstructed for Round 2, and the mean token counts and Stage-1 times of the two rounds agree. | `clinc_closed_rerun`, `run_ledger` |
| CLINC150 closed-set: "33% faster (36 min vs 54 min)". | Replaced by C13. | Stage 1 + 2: -32.6% (R2 runs). | `timing` |
| "3 strictly disjoint 5-shot subsets". | Corrected. | The in-scope rows are disjoint; the 50 OOS rows per subset overlap: 28, 27 and 28 shared rows pairwise, 15 shared by all three. | `clinc_closed_runs` |
| "Invalid outputs dropped from 706 to 1-4" with the closed-set prompt. | Corrected. | Closed-set invalid outputs per run: Tree 4, 1, 11 (v4) and 6, 1, 4 (R2); Flat 18, 4, 33 (v4) and 1, 7, 19 (R2). | `clinc_closed_rerun` |
| Open-set: "Tree hallucinates 600-700 invalid labels on OOS queries". | Corrected. | 596, 706, 646 are counts over all 5,500 test rows; on the 1,000 OOS rows Tree has 347, 456, 401 and Flat has 289, 397, 240. | `clinc_open_runs` |
| Open-set: "OOS recall -9.95 pp" read as a routing failure. | Corrected. | Mostly an output-format effect: if every invalid string is scored as OOS, OOS recall is 92.77 (Tree) vs 93.43 (Flat). | `clinc_open_runs` |
| "The Stage-1 tree alone reaches OOS F1 79.5% vs Flat 74.4%". | Withdrawn. | The two numbers come from different splits (validation vs test). On validation the Stage-1 L1 router has OOS F1 79.35, 79.59, 79.56 and the final Flat models 80.57, 72.32, 71.43. | `clinc_gates` |
| "L1 OOS F1 79.4%-79.6%". | Corrected. | 79.35 to 79.59. | `clinc_gates` |
| DebugBench Clean-16: "static three-way accuracy 91.1% (256/281)". | Corrected. | 256/311 = 82.3%; the 281 denominator had dropped the rows mispredicted as logic errors. | `debug_gates` |
| DebugBench Clean-16: "L2 logic 54.8% (46/94 of all L1 errors)". | Clarified. | Two different quantities: the L2 logic node is 46/84 = 54.8% correct; separately, 46 of the 94 L1 errors are logic/clean confusions. | `debug_gates` |
| Static-12: "statistically tied", "empirically confirming the gate-first boundary condition". | Withdrawn. | C10: a small disadvantage for Tree in all three seeds; no gate-dose experiment was run. | `static12` |
| "Every public benchmark reports 3 subsets or seeds with a 10,000-resample bootstrap", "tables auto-generated, zero manual transcription". | Corrected. | At that time legal 100% had one seed and several tables were not produced by the published scripts. Now every table comes from `scripts/make_all_tables.py`. | `ALL_TABLES` |
| Title and abstract: "Out-of-Distribution". | Removed. | No out-of-distribution test set exists in this project (C12). | - |
| Chinese README: tasks needing "mathematical proof" listed as an experimentally verified limit. | Removed. | No such experiment was run. | - |

## Runs that were started and not finished, and post-hoc settings

Everything that was run is reported; `tables/run_ledger.md` lists every training stage found in the logs.

- **Legal 100%, seed 43, Flat (v4)**: stopped after step 40 of 280. It was run again from scratch, to
  completion, in Round 2 (`tables/runs_incomplete.md`).
- **DebugBench 19-class, subset s1**: stopped during the Flat arm's Stage 2 (after step 20 of 60); subset s2
  was never started. The 19-class result is a single run (C11).
- **CLINC150 closed-set prompt**: introduced after the open-set result was known. It first appears as
  "PROBE 1" in the logs, about two hours after the open-set runs ended (`tables/timeline.md`). It is a
  post-hoc setting; its Round-2 rerun is pre-registered.
- **Archived v4 closed-set runs**: superseded by the R2 reruns under the pre-registered reproduction rule;
  kept in `artifacts/clinc_closed/` and in `tables/clinc_closed_rerun.md` for disclosure.
- **Tree4 (legal, K3 split)**: one seed only, by decision recorded in the protocol.
- **Chinese case study**: no retraining and no new test set; reported as a case study (C12).
- **Round 3, OLID tree versus flat**: round A (6 runs) was undertrained and stopped by the rule of its
  addendum; round B was stopped by the experimenter after 2 of 5 seeds although its stop rule had not
  triggered (`tables/r3_olid.md`). No test is reported.
- **Round 3, Chinese N = 1,600, Tree seed 2**: the first attempt evaluated an untrained model after a GPU
  memory failure; it was discarded and re-run.
- **Round 3, PLAN_MORE seed 7, cell SEP_compat_n25**: failed while loading a kernel package; the same
  command was re-run once and succeeded. Details of all Round-3 deviations: `r3/README.md`.
- **Round 2 itself** was designed after the v4 results had been audited. The protocol fixed arms, seeds,
  metrics, tests and verdict rules and is timestamped 2026-12-11 17:03:36 UTC.
- **Launch time of the first R2 process**: not logged. That process (CLINC150 R2-3: Flat and Tree on s0,
  then TreeOOS625 on s0-s2) ended at 21:50:13 UTC after 16,703 s of logged training and evaluation, so it
  was launched no later than 17:11:50 UTC. The logged time excludes model loading, so the launch may have
  preceded the timestamp by a few minutes; the logs cannot show which came first. Its first evaluation
  needed about an hour of training first, and every other R2 process, including all legal runs, was
  launched after 21:50 UTC (`tables/timeline.md`).

## What is not claimed

- No claim about why Tree ranks better in C1: no mechanism was tested. "Internalized hierarchy" is not a
  finding of this project.
- No claim beyond the listed datasets, the three backbones (Saul-7B, Qwen3.5-4B, Qwen2.5-Coder-7B), LoRA
  rank 16 (rank 32 in the Chinese case) and the step budgets used. C14-C18 are limited to binary nodes from
  BLiMP and OLID, Qwen2.5-1.5B and SmolLM2-1.7B, LoRA rank 16 and 25 to 400 training rows.
- No claim that a tree of adapters detects bad training data better than a flat model: C17 has no flat
  comparison.
- No claim about inference latency: both arms produce a single-pass classifier with the same prompt.
- No rule of thumb about gate thresholds, label wording or tree depth is supported by a controlled
  experiment here.
