### DebugBench Static-12: bootstrap of the 3-seed mean Tree - Flat difference (pp)

| Metric | mean diff | item bootstrap 95% CI | item bootstrap p | problem-clustered bootstrap 95% CI | problem-clustered bootstrap p |
|:---|---:|---:|---:|---:|---:|
| Top-1 (12 classes) | -0.87 | [-2.81, +0.97] | 0.3752 | [-2.75, +0.98] | 0.3890 |
| 3-category accuracy | -0.11 | [-1.52, +1.41] | 0.8940 | [-1.42, +1.36] | 0.9024 |
| Macro-F1 (12 classes) | -2.15 | [-4.86, +0.44] | 0.1010 | [-4.57, +0.40] | 0.0988 |
| Bug-only Micro-F1 (11) | -1.53 | [-3.96, +0.75] | 0.1926 | [-3.88, +0.75] | 0.1940 |
| Bug-only Macro-F1 (11) | -2.40 | [-5.30, +0.35] | 0.0866 | [-4.99, +0.33] | 0.0836 |
| Macro PR-AUC (12, tie-safe) | -2.27 | [-4.74, +0.00] | 0.0502 | [-4.89, +0.25] | 0.0890 |
| Bug recall | +0.63 | [-0.87, +2.17] | 0.4526 | [-0.91, +2.40] | 0.4904 |
| Clean specificity | -0.00 | [-2.08, +2.20] | 1.0000 | [-2.04, +2.17] | 1.0000 |
| Cross-category bug error rate | +0.79 | [-0.31, +1.93] | 0.1790 | [-0.31, +1.89] | 0.1766 |

- Item bootstrap: 10,000 paired resamples of the 308 test programs. Problem-clustered bootstrap: 10,000 paired resamples of the 88 problems (several buggy variants of one problem are not independent).
- Both hold the three pairs of trained models fixed, so they describe test-set sampling error for these runs and not run-to-run training variance; the run-level test in table static12 is the primary inference.
- 1 of the 10 metrics of table static12 has no bootstrap here (the matched-specificity bug recall).
