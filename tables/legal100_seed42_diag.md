### Legal 100%, seed 42 only: RebalFlat and Tree4 single-run diagnostics (%; differences in pp with item-bootstrap p)

| Metric | Flat | RebalFlat | Tree3 | Tree4 | Rebal-Flat (p) | Tree3-Rebal (p) | Tree4-Flat (p) | Tree4-Tree3 (p) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Macro PR-AUC | 89.89 | 88.63 | 91.24 | 90.37 | -1.26 (0.1808) | +2.60 (0.0032) | +0.48 (0.7692) | -0.87 (0.2570) |
| Global Val-T 8-class Micro-F1 | 81.54 | 78.45 | 80.11 | 80.11 | -3.09 (0.0368) | +1.66 (0.3258) | -1.43 (0.2836) | +0.00 (1.0000) |
| Global Val-T 8-class Macro-F1 | 83.49 | 80.93 | 81.62 | 81.99 | -2.56 (0.0834) | +0.69 (0.6690) | -1.50 (0.2322) | +0.37 (0.7866) |
| Per-class Val-T 8-class Micro-F1 | 81.87 | 77.87 | 81.32 | 78.29 | -4.00 (0.0104) | +3.45 (0.0316) | -3.58 (0.0342) | -3.03 (0.0204) |
| Per-class Val-T 8-class Macro-F1 | 83.66 | 80.81 | 82.93 | 80.90 | -2.85 (0.0538) | +2.12 (0.1666) | -2.76 (0.0596) | -2.03 (0.0804) |
| Official 9-class Micro-F1 | 96.33 | 95.77 | 96.36 | 95.79 | -0.56 (0.0374) | +0.59 (0.0394) | -0.54 (0.0956) | -0.56 (0.0376) |
| Official 9-class Macro-F1 | 85.27 | 82.72 | 84.63 | 82.79 | -2.55 (0.0538) | +1.92 (0.1634) | -2.48 (0.0604) | -1.84 (0.0784) |
| Argmax 8-class Micro-F1 | 79.77 | 76.42 | 78.36 | 78.01 | -3.35 (0.0276) | +1.94 (0.2580) | -1.76 (0.2842) | -0.36 (0.7644) |
| Argmax 8-class Macro-F1 | 81.83 | 79.40 | 80.95 | 80.83 | -2.43 (0.1526) | +1.55 (0.3268) | -1.00 (0.5114) | -0.12 (0.9036) |
| UnfairRec | 83.14 | 81.98 | 84.30 | 81.98 | -1.16 (0.6152) | +2.33 (0.2594) | -1.16 (0.6194) | -2.33 (0.1996) |
| CleanSpec | 98.40 | 98.40 | 98.26 | 98.26 | +0.00 (1.0000) | -0.14 (0.6564) | -0.14 (0.6636) | +0.00 (1.0000) |
| UnfairRec at Flat's clean specificity | 84.88 | 81.98 | 84.30 | 82.56 | -2.91 (0.2498) | +2.33 (0.6994) | -2.33 (0.5608) | -1.74 (0.9718) |
| Test Top-1 | 96.70 | 96.33 | 96.52 | 96.45 | -0.37 (0.1942) | +0.19 (0.6188) | -0.25 (0.4724) | -0.06 (0.8968) |

- Single training run per arm: there is no run-level replication, so the bootstrap p-values describe test-set sampling error for these particular models only.
- 13 metrics x 4 comparisons = 52 tests: Bonferroni line 0.05 / 52 = 0.00096.
- Tree4 (the K3 gate split into K3_liability and K4_bind) was run on one seed only and is a diagnostic observation, not a replicated result.
