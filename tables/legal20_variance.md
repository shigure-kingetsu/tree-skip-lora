### Legal 20%: run-to-run standard deviation (pp) by source

| Metric | Arm | SD over 3 seeds (subset s0 fixed) | SD over 5 subsets (subset and seed both change) |
|:---|---:|---:|---:|
| Macro PR-AUC | Flat->Flat | 1.09 | 2.10 |
| Macro PR-AUC | RebalFlat->Flat | 0.37 | 1.66 |
| Macro PR-AUC | Tree->Skip | 0.93 | 1.66 |
| UnfairRec at Flat's clean specificity | Flat->Flat | 2.20 | 1.87 |
| UnfairRec at Flat's clean specificity | RebalFlat->Flat | 0.89 | 3.41 |
| UnfairRec at Flat's clean specificity | Tree->Skip | 2.91 | 3.78 |
| Global Val-T 8-class Micro-F1 | Flat->Flat | 1.80 | 0.77 |
| Global Val-T 8-class Micro-F1 | RebalFlat->Flat | 1.57 | 1.91 |
| Global Val-T 8-class Micro-F1 | Tree->Skip | 1.74 | 1.76 |

- Sample standard deviations (n - 1 in the denominator) of the per-run metric values.
