### Legal 20%: unfair-clause recall (%) at fixed clean specificity, 5-subset means

| Clean specificity | Flat | RebalFlat | Tree | Tree-Flat (pp) | wins | p (t) | Tree-Rebal (pp) | wins | p (t) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| >= 99% | 71.16 | 72.56 | 75.58 | +4.42 | 5/5 | 0.0313 | +3.02 | 5/5 | 0.1369 |
| >= 98% | 78.72 | 79.77 | 81.86 | +3.14 | 3/5 | 0.1421 | +2.09 | 3/5 | 0.2658 |
| >= 97% | 83.72 | 84.19 | 85.70 | +1.98 | 2/5 | 0.2640 | +1.51 | 3/5 | 0.3121 |
| >= 96% | 86.86 | 87.67 | 88.60 | +1.74 | 4/5 | 0.2913 | +0.93 | 3/5 | 0.5162 |
| >= 95% | 89.77 | 90.23 | 91.28 | +1.51 | 4/5 | 0.0650 | +1.05 | 3/5 | 0.3602 |

- Score 1 - p(Fair); the threshold is the most permissive one that keeps the stated share of the 1,435 fair test clauses below it.
- The whole curve is reported so that no single operating point is selected after the fact; the pre-registered point is Flat's own specificity (table legal20_primary).
