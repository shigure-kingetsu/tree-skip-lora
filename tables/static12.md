### DebugBench Static-12 (Qwen2.5-Coder-7B, 3 training seeds): 3-seed means (%) and Tree - Flat differences (pp)

| Metric | zero-shot | Flat mean | Tree mean | seed 42 | seed 43 | seed 44 | mean diff | negative seeds | t(2) | run-level p |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Top-1 (12 classes) | 46.43 | 83.55 | 82.68 | -0.65 | -1.62 | -0.32 | -0.87 | 3/3 | -2.22 | 0.1567 |
| 3-category accuracy | 59.42 | 90.91 | 90.80 | +0.97 | -1.30 | +0.00 | -0.11 | 1/3 | -0.16 | 0.8845 |
| Macro-F1 (12 classes) | 27.84 | 80.88 | 78.73 | -1.66 | -3.12 | -1.67 | -2.15 | 3/3 | -4.43 | 0.0473 |
| Bug-only Micro-F1 (11) | 30.82 | 81.52 | 79.99 | -1.24 | -2.27 | -1.06 | -1.53 | 3/3 | -4.03 | 0.0564 |
| Bug-only Macro-F1 (11) | 24.75 | 80.24 | 77.84 | -1.88 | -3.37 | -1.95 | -2.40 | 3/3 | -4.93 | 0.0388 |
| Macro PR-AUC (12, tie-safe) | 45.01 | 87.94 | 85.67 | -2.63 | -1.46 | -2.73 | -2.27 | 3/3 | -5.60 | 0.0305 |
| Bug recall | 44.08 | 94.47 | 95.10 | +1.42 | -0.95 | +1.42 | +0.63 | 1/3 | +0.80 | 0.5076 |
| Clean specificity | 98.97 | 87.97 | 87.97 | -1.03 | +1.03 | +0.00 | -0.00 | 1/3 | -0.00 | 1.0000 |
| Cross-category bug error rate | 2.84 | 2.21 | 3.00 | -0.47 | +1.42 | +1.42 | +0.79 | 1/3 | +1.25 | 0.3377 |
| Bug recall at Flat's clean specificity | n/a | 94.94 | 95.42 | +0.95 | +0.00 | +0.47 | +0.47 | 0/3 | +1.73 | 0.2254 |

- Test n = 308 programs from 88 held-out problems; every arm: 120 + 120 = 240 optimizer steps, final checkpoint only; same training data for all three seeds.
- Run-level: two-sided paired t-test over the 3 per-seed differences (2 degrees of freedom); with n = 3, p < 0.05 requires |t| > 4.30.
- 10 metrics: Bonferroni line 0.05 / 10 = 0.0050. These runs predate the Round-2 protocol; nothing here was pre-registered.
- Bootstrap intervals for the same differences are in table static12_boot.
