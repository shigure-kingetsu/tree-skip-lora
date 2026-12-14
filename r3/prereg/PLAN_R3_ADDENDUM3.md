# R3 addendum 3: same labels, different question form (written after the N=100/400/1,600 Tree-vs-Flat results)

What the results so far say: with a Flat control that gets as many NEW flat examples as Tree gets tree questions
(PLAN_R3 design), Tree is not ahead on the Chinese task (N=100: strict -0.48 pp, 3/5 seeds; N=400: -0.68 pp, 1/5).
The legal 20% gain came from a different comparison: both arms used the SAME clauses, Flat repeated the flat prompt
and Tree asked tree questions about those clauses. That is the practical situation (a fixed set of labelled
sentences). This addendum tests exactly that on the Chinese task.

Design: per seed s in 1..5, random.Random(5000+s) picks K=200 sentences among the 1,947 that have both flat
localisation rows and tree rows. Stage 2 (both arms) = all flat rows of those sentences (about 380 rows). Tree
Stage 1 = all tree rows of the same sentences. FlatSame Stage 1 = the Stage-2 rows cycled to the Tree row count.
Stage 1: 4 epochs, LR 1e-4; Stage 2: 8 epochs, LR 6e-5 (about 50 + 100 optimizer steps). Final checkpoint only.
Metrics, test file, test and reading as in PLAN_R3.md ("Tree helps" = ahead on >= 4/5 seeds and p < 0.05 on a
primary metric: strict accuracy or real-error PR-AUC vs random-clean). Calibration (NLL, ECE) reported as secondary.
