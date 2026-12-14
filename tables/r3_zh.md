### Round 3, Chinese defect localisation (non-public data): Tree Stage 1 versus Flat Stage 1, 5 seeds per design

| Metric | Flat | Tree | Tree - Flat | seeds Tree ahead | p |
|:---|---:|---:|---:|---:|---:|
| **N = 1,600, Flat Stage 1 = other rows** | | | | | |
| strict accuracy (%) | 89.45 | 89.01 | -0.44 | 1/5 | 0.4141 |
| real-error PR-AUC vs random clean | 64.56 | 65.51 | +0.95 | 3/5 | 0.3806 |
| real-error PR-AUC vs all clean | 58.05 | 60.23 | +2.17 | 4/5 | 0.1158 |
| real errors detected (of 45) | 31.00 | 31.80 | +0.80 | 2/5 | 0.5769 |
| random-clean kept clean (of 400) | 364.00 | 362.60 | -1.40 | 2/5 | 0.5205 |
| hard-clean kept clean | 259.60 | 257.20 | -2.40 | 2/5 | 0.3461 |
| **N = 100, Flat Stage 1 = other rows** | | | | | |
| strict accuracy (%) | 85.75 | 85.27 | -0.48 | 3/5 | 0.6667 |
| real-error PR-AUC vs random clean | 47.99 | 47.00 | -1.00 | 3/5 | 0.8606 |
| real-error PR-AUC vs all clean | 40.11 | 41.04 | +0.93 | 3/5 | 0.8659 |
| real errors detected (of 45) | 23.60 | 18.00 | -5.60 | 1/5 | 0.1165 |
| random-clean kept clean (of 400) | 369.20 | 380.60 | +11.40 | 5/5 | 0.0356 |
| hard-clean kept clean | 263.40 | 269.40 | +6.00 | 5/5 | 0.1234 |
| **N = 400, Flat Stage 1 = other rows** | | | | | |
| strict accuracy (%) | 88.94 | 88.26 | -0.68 | 1/5 | 0.1678 |
| real-error PR-AUC vs random clean | 55.66 | 55.68 | +0.03 | 3/5 | 0.9936 |
| real-error PR-AUC vs all clean | 46.92 | 49.10 | +2.18 | 3/5 | 0.5641 |
| real errors detected (of 45) | 24.20 | 26.60 | +2.40 | 3/5 | 0.2289 |
| random-clean kept clean (of 400) | 374.40 | 373.00 | -1.40 | 1/5 | 0.7847 |
| hard-clean kept clean | 264.00 | 268.60 | +4.60 | 3/5 | 0.3411 |
| **same 200 sentences per seed, Flat Stage 1 = the same rows again** | | | | | |
| strict accuracy (%) | 88.32 | 88.06 | -0.26 | 3/5 | 0.6841 |
| real-error PR-AUC vs random clean | 57.63 | 57.11 | -0.52 | 2/5 | 0.8368 |
| real-error PR-AUC vs all clean | 48.86 | 49.97 | +1.11 | 2/5 | 0.7444 |
| real errors detected (of 45) | 31.00 | 29.40 | -1.60 | 1/5 | 0.5895 |
| random-clean kept clean (of 400) | 365.40 | 368.00 | +2.60 | 3/5 | 0.7485 |
| hard-clean kept clean | 263.80 | 266.40 | +2.60 | 4/5 | 0.4762 |

- Aggregate numbers only: the test items contain source text and are not released, so this table cannot be recomputed from the public repository.
- Pre-registered reading (r3/prereg/PLAN_R3.md): Tree helps only if it is ahead on at least 4 of 5 seeds with p < 0.05 on strict accuracy or on real-error PR-AUC vs random clean. No design meets it.
- Count rows are means of counts over the 5 seeds. In the same-sentence design the Flat arm trains on the same rows twice (FlatSame of the plan addendum).
