# R3 plan (written before the first R3 run)

Question: on the Chinese defect-localisation task, in a low-data regime, does a Stage 1 made of tree-node
questions give a better final flat classifier than a Stage 1 made of the same number of additional flat
questions?

Data per seed s in 1..5 (random.Random(1000+s)): S2 = 1,600 rows sampled from the 9,517 `*_skip_loc` rows of
merge4-skip-train.jsonl; Flat Stage 1 = 1,600 other `*_skip_loc` rows; Tree Stage 1 = 1,600 rows sampled
from merge4-warmup-train.jsonl (tree-node rows only). Optional third arm FlatSame: Stage 1 = the S2 rows.

Training: chinese-decision-4b, LoRA r=32 alpha=64, MICRO=2 ACCUM=16, Stage 1: 1 epoch (50 steps) LR 1e-4,
seed s; Stage 2: 2 epochs (100 steps) LR 6e-5 from the Stage-1 adapter, seed s+1000. Final checkpoint only.

Evaluation: merge4-test.jsonl (1,005 rows; no test sentence occurs in training), dec-eval.py unchanged.

Primary metrics: (1) strict accuracy on the 1,005 rows; (2) PR-AUC of real-error detection
(45 real-error rows vs 400 random-clean rows, score = 1 - p(no-defect option), tie-safe).
Secondary: real errors detected / localised, false alarms on random-clean and hard-clean rows, detection at
Flat's random-clean specificity.

Test: two-sided paired t-test over the 5 seeds on Tree - Flat, with the per-seed differences shown.
Reading fixed in advance: "Tree helps" needs Tree ahead on >= 4/5 seeds and p < 0.05 on a primary metric;
"no difference" otherwise; all runs are reported whatever the outcome. The test set was used during earlier
development of this task; that caveat stays.
