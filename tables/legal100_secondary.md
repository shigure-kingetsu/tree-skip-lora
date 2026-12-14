### Legal 100%: all metrics, 3-seed means (%) and Tree3 - Flat differences (pp)

| Metric | Flat mean | Tree3 mean | seed 42 | seed 43 | seed 44 | mean diff | run-level p | bootstrap p |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Macro PR-AUC (8 unfair classes, tie-safe) | 89.51 | 89.97 | +1.34 | -0.80 | +0.84 | +0.46 | 0.5506 | 0.5500 |
| UnfairRec at Flat's clean specificity | 85.47 | 84.50 | -0.58 | -1.74 | -0.58 | -0.97 | 0.1296 | 0.5872 |
| UnfairRec (Global Val-T operating point) | 84.88 | 85.08 | +1.16 | -3.49 | +2.91 | +0.19 | 0.9284 | 0.9192 |
| CleanSpec (Global Val-T operating point) | 98.14 | 98.10 | -0.14 | +0.21 | -0.21 | -0.05 | 0.7538 | 0.7882 |
| Global Val-T 8-class Micro-F1 | 80.55 | 80.60 | -1.43 | -0.01 | +1.58 | +0.05 | 0.9623 | 0.9610 |
| Global Val-T 8-class Macro-F1 | 82.35 | 81.82 | -1.87 | -1.07 | +1.36 | -0.52 | 0.6426 | 0.5218 |
| Per-class Val-T 8-class Micro-F1 | 81.28 | 80.22 | -0.55 | -0.99 | -1.65 | -1.06 | 0.0799 | 0.3152 |
| Per-class Val-T 8-class Macro-F1 | 82.90 | 82.05 | -0.73 | -1.27 | -0.55 | -0.85 | 0.0590 | 0.3428 |
| Official 9-class Micro-F1 (per-class Val-T) | 96.32 | 96.12 | +0.03 | -0.29 | -0.35 | -0.20 | 0.2233 | 0.2916 |
| Official 9-class Macro-F1 (per-class Val-T) | 84.61 | 83.84 | -0.64 | -1.16 | -0.51 | -0.77 | 0.0609 | 0.3392 |
| Argmax 8-class Micro-F1 | 79.42 | 78.21 | -1.40 | -0.80 | -1.44 | -1.21 | 0.0282 | 0.2654 |
| Argmax 8-class Macro-F1 | 81.73 | 80.37 | -0.88 | -0.94 | -2.25 | -1.36 | 0.0928 | 0.1870 |
| Test Top-1 (any gold label) | 96.72 | 96.41 | -0.19 | -0.25 | -0.50 | -0.31 | 0.0820 | 0.1342 |
| Validation Top-1 (any gold label) | 96.41 | 96.41 | -0.31 | +0.04 | +0.26 | -0.00 | 1.0000 | n/a |
| Unfair-vs-fair ROC-AUC (score 1 - p(Fair)) | 98.45 | 98.59 | +0.26 | -0.12 | +0.25 | +0.13 | 0.3982 | n/a |
| UnfairRec at Flat's clean specificity (score = max class prob) | 85.08 | 83.72 | +0.00 | -1.74 | -2.33 | -1.36 | 0.1917 | 0.4894 |

- 16 tests: Bonferroni line 0.05 / 16 = 0.0031.
