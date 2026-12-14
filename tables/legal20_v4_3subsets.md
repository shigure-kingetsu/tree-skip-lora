### Legal 20%, the earlier three-subset analysis (v4 runs only, s0-s2): Tree - Flat in percentage points

| Metric | s0 | s1 | s2 | mean diff | wins | t(2) | run-level p | bootstrap 95% CI | bootstrap p |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Macro PR-AUC (8 unfair classes, tie-safe) | +1.61 | +2.95 | +4.39 | +2.98 | 3/3 | +3.72 | 0.0652 | [+0.58, +5.17] | 0.0166 |
| UnfairRec (Global Val-T operating point) | +8.14 | +1.74 | +6.98 | +5.62 | 3/3 | +2.86 | 0.1038 | [+3.29, +8.05] | <0.0002 |
| CleanSpec (Global Val-T operating point) | -0.56 | +0.28 | -0.14 | -0.14 | 1/3 | -0.58 | 0.6220 | [-0.52, +0.25] | 0.4830 |
| UnfairRec at Flat's clean specificity | +4.65 | +1.74 | +6.98 | +4.46 | 3/3 | +2.94 | 0.0986 | [+1.18, +6.93] | 0.0086 |
| UnfairRec at Flat's clean specificity (score = max class prob) | +4.65 | +1.74 | +6.40 | +4.26 | 3/3 | +3.14 | 0.0881 | [-2.78, +6.71] | 0.2440 |
| Global Val-T 8-class Micro-F1 | +2.57 | +1.56 | +1.87 | +2.00 | 3/3 | +6.69 | 0.0216 | [-0.03, +4.08] | 0.0552 |
| Test Top-1 (any gold label) | +0.19 | -0.19 | +1.12 | +0.37 | 2/3 | +0.96 | 0.4380 | [-0.02, +0.79] | 0.0758 |

- These three pairs of runs are a subset of the five-subset analysis above and are shown only to connect with the numbers published before Round 2.
- With the three subsets as replicates no run-level p-value is below the Bonferroni line for 7 tests (0.0071); the very small item-bootstrap p-values reflect test-set sampling error for these particular runs only.
