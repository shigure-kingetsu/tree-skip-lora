### Legal 20%: differences in percentage points on the two primary metrics (5 subsets)

| Metric | s0 | s1 | s2 | s3 | s4 | mean diff | wins | t(4) | run-level p | run-level 95% CI | bootstrap 95% CI | bootstrap p |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Tree - Flat (pp)** | | | | | | | | | | | | |
| Macro PR-AUC | +1.61 | +2.95 | +4.39 | +1.64 | +3.18 | +2.75 | 5/5 | +5.28 | 0.0062 | [+1.31, +4.20] | [+0.93, +4.44] | 0.0026 |
| UnfairRec@FlatSpec | +4.65 | +1.74 | +6.98 | -2.91 | -0.58 | +1.98 | 3/5 | +1.12 | 0.3264 | [-2.94, +6.89] | [-0.35, +4.22] | 0.1020 |
| **Tree - RebalFlat (pp)** | | | | | | | | | | | | |
| Macro PR-AUC | +1.02 | +3.13 | +1.31 | +3.18 | +1.13 | +1.95 | 5/5 | +3.97 | 0.0165 | [+0.59, +3.32] | [+0.30, +3.30] | 0.0206 |
| UnfairRec@FlatSpec | +2.33 | -0.58 | +5.81 | +1.74 | +0.58 | +1.98 | 4/5 | +1.83 | 0.1416 | [-1.03, +4.98] | [-0.53, +4.19] | 0.1318 |
| **RebalFlat - Flat (pp)** | | | | | | | | | | | | |
| Macro PR-AUC | +0.60 | -0.18 | +3.07 | -1.54 | +2.04 | +0.80 | 3/5 | +0.99 | 0.3803 | [-1.45, +3.05] | [-0.46, +2.10] | 0.2398 |
| UnfairRec@FlatSpec | +2.33 | +2.33 | +1.16 | -4.65 | -1.16 | +0.00 | 3/5 | +0.00 | 1.0000 | [-3.68, +3.68] | [-1.88, +2.16] | 0.9454 |

- UnfairRec@FlatSpec = unfair-clause recall at the Flat arm's clean specificity (defined under table legal20_primary).
- Run-level: two-sided paired t-test over the 5 per-subset differences (the pre-registered inference).
- Item bootstrap: 10,000 paired resamples of the 1,607 test clauses with the trained models held fixed; it quantifies test-set sampling error only.
- Six tests in this table: Bonferroni line 0.05 / 6 = 0.0083. The pre-registered verdict uses Tree - RebalFlat on the two primary metrics (2 tests, Bonferroni line 0.025).
- The five subsets overlap (see table legal_stage1_mix) and each subset has its own training seed, so subset and seed effects are not separated here; see table legal20_seeds for the seed-only block.
- Runs in which every arm was trained after the protocol was stamped (subsets s3, s4 and seeds 142, 242 on s0). Macro PR-AUC: Tree - Flat +1.64, +3.18, +1.25, +1.61 pp (4/4 positive); Tree - RebalFlat +3.18, +1.13, +1.44, +0.32 pp (4/4 positive). UnfairRec@FlatSpec: Tree - Flat -2.91, -0.58, +3.49, -1.74 pp (1/4 positive); Tree - RebalFlat +1.74, +0.58, +4.65, -2.33 pp (3/4 positive). Descriptive only.
