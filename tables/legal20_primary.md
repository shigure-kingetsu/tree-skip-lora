### Legal UNFAIR-ToS 20% (Saul-7B): pre-registered primary metrics on 5 fixed subsets

| Arm | s0 | s1 | s2 | s3 | s4 | mean |
|:---|---:|---:|---:|---:|---:|---:|
| **Macro PR-AUC (8 unfair classes, tie-safe) (%), pre-registered primary metric** | | | | | | |
| Flat->Flat | 86.87 | 87.67 | 82.65 | 84.98 | 83.73 | 85.18 |
| RebalFlat->Flat | 87.46 | 87.49 | 85.72 | 83.45 | 85.77 | 85.98 |
| Tree->Skip | 88.48 | 90.61 | 87.03 | 86.62 | 86.91 | 87.93 |
| **UnfairRec at Flat's clean specificity (%), pre-registered primary metric** | | | | | | |
| Flat->Flat | 78.49 | 83.72 | 80.81 | 81.40 | 80.81 | 81.05 |
| RebalFlat->Flat | 80.81 | 86.05 | 81.98 | 76.74 | 79.65 | 81.05 |
| Tree->Skip | 83.14 | 85.47 | 87.79 | 78.49 | 80.23 | 83.02 |
| **Matching target: Flat's clean specificity under Global Val-T (%)** | | | | | | |
| Flat->Flat | 98.33 | 97.28 | 97.84 | 97.35 | 97.35 | 97.63 |

- Test n = 1,607 clauses (1,435 fair, 172 unfair); every arm: 72 + 76 = 148 optimizer steps, final checkpoint only.
- Subsets s0-s2 (Flat, Tree) were trained before the Round-2 protocol was stamped; RebalFlat on s0-s2 and all three arms on s3-s4 were trained after it. Training seeds: s0 42, s1 43, s2 44, s3 45, s4 46.
- UnfairRec at Flat's clean specificity: each arm's score 1 - p(Fair) is thresholded so that at least as many fair test clauses are cleared as the Flat arm of the same run clears under its Global Val-T threshold; recall is measured on the 172 unfair clauses.
