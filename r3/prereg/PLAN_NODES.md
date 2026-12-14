# Adapter allocation by node: pre-registration (written after the seed-2 pilot, before any other seed's result was seen)

Question. The tree method as used in practice assigns LoRA adapters by node meaning: nodes that agree share one adapter;
nodes with different logic get their own; a not-yet-mature node gets a separate "experimental" adapter that is later merged.
We test what happens when a new node is added to a trained shared adapter, on public data only.

Data. BLiMP (CC BY 4.0, HF nyu-mll/blimp @ 877fba08). Five phenomena (determiner-noun agreement, subject-verb agreement,
argument structure, filler-gap dependency, island effects). Each node is a yes/no question "does this sentence contain an
error of type X?" (positives: bad sentences of X; negatives: good sentences of X and bad sentences of other phenomena).
The different-logic node is OLID "is this tweet offensive?" (train/test from christophsonntag/OLID). Test: 400 items per
grammar node (200 held-out pairs per phenomenon), 860 OLID official test items. Base model Qwen2.5-1.5B-Instruct.
Seed s: the compatible new node is phenomenon (s-1) mod 5; the other four are the old nodes.

Procedure (run_nodes.sh). A = one LoRA (r16) on the four old nodes, 1,600 rows, 300 steps, LR 3e-4.
For each new node c in {compat, olid} and budget b in {40, 150} steps (LR 3e-4, 32 rows/step, 400 new rows):
SHR = continue A on new rows + 400 replayed old rows; SH = continue A on new rows only;
SEP = fresh LoRA on new rows only. "Fork" = SH used only for the new node while old nodes stay on A (old drop 0 by construction).
Old-node score = mean accuracy over the four old nodes; new-node score = AUC of p(Yes).

Seeds. Seed 2 is the pilot and is excluded from the tests below. Confirmatory seeds: 1, 3, 4, 5, 6, 7, 8 (n = 7).
Test: run-level paired t-test, two-sided. "Holds" = predicted sign in >= 6/7 seeds and p < 0.05.

Predictions.
H1 (similar nodes interfere more than different-logic nodes). Old-node drop of SH_compat_150 minus old-node drop of SH_olid_150 > 0.
H2 (the forked experimental adapter learns a similar node faster than a fresh adapter). New-node AUC SH_compat_40 minus SEP_compat_40 > 0.
H3 (merging costs old nodes even with replay). Old-node drop of SHR_compat_150 > 0.
H4 (fork advantage depends on similarity). [SH - SEP new-node AUC at 40 steps] for compat minus the same for olid > 0.
Reported regardless of outcome: all twelve cells per seed, as printed by score_nodes.py.
Stop-loss: if H1 and H2 both fail on the first three confirmatory seeds with the opposite sign on at least two, stop.
