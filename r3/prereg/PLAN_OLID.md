# OLID plan (written before the first OLID run)

Question: on a public task inside the claimed scope (limited labels, rare classes, a natural label hierarchy,
closed-set output) and with a general-purpose backbone, does a tree Stage 1 give a better final flat
classifier than equal-budget flat training, and than a flat control with the same example multiplicity?

Data: christophsonntag/OLID (13,240 training tweets, 860 test tweets, three label levels). Flat task: 5 classes
(not offensive; offensive untargeted; targeted at an individual / a group / something else). Fixed test file:
the 860 official test tweets plus 3,000 tweets held out from the training split with random.Random(0).
Training subsets of N tweets are sampled from the remaining pool with random.Random(100000*N + seed).

Arms (same number of rows and optimizer steps in both stages; Stage 2 identical: the N flat rows, 2 epochs, LR 5e-5):
- Tree: Stage 1 = one L1 row per tweet (offensive?), one L2 row per offensive tweet (targeted?), one L3 row
  per targeted tweet (target type).
- RebalFlat: Stage 1 = the flat 5-way prompt for exactly the tweets of the tree rows, same multiplicity.
- Flat: Stage 1 = the N flat rows cycled to the same row count.
Stage 1: 1 epoch, LR 1e-4. LoRA r=16 alpha=32, effective batch 32, final checkpoint only, no thresholds.
Backbone: Qwen2.5-1.5B-Instruct. Sizes N = 250, 500, 1000, 2000; seeds 1..5 at every size.

Primary metrics on the fixed test file: (1) Macro-F1 over the 5 classes (argmax); (2) Macro PR-AUC over the
4 offensive classes (class probability as score, tie-safe).
Test: two-sided paired t-test over the 5 seeds, per size, Tree - Flat and Tree - RebalFlat; per-seed
differences shown. Reading fixed in advance: "Tree helps at size N" needs Tree ahead of BOTH controls on
>= 4/5 seeds and p < 0.05 against both on at least one primary metric; with 4 sizes x 2 metrics x 2
comparisons = 16 tests the Bonferroni line 0.0031 is reported next to the raw p-values. Every run is reported.
