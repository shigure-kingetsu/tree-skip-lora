### Legal 20%: seed-variance block on the fixed subset s0 (3 training seeds)

| Arm / comparison | seed 42 | seed 142 | seed 242 | mean | SD | t(2) | run-level p | bootstrap p |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Macro PR-AUC (8 unfair classes, tie-safe) (%)** | | | | | | | | |
| Flat->Flat | 86.87 | 87.81 | 85.63 | 86.77 | 1.09 |  |  |  |
| RebalFlat->Flat | 87.46 | 87.62 | 86.92 | 87.33 | 0.37 |  |  |  |
| Tree->Skip | 88.48 | 89.06 | 87.24 | 88.26 | 0.93 |  |  |  |
| Tree - Flat (pp) | +1.61 | +1.25 | +1.61 | +1.49 | 0.21 | +12.41 | 0.0064 | 0.0602 |
| Tree - RebalFlat (pp) | +1.02 | +1.44 | +0.32 | +0.93 | 0.56 | +2.85 | 0.1043 | 0.1948 |
| RebalFlat - Flat (pp) | +0.60 | -0.19 | +1.29 | +0.57 | 0.74 | +1.32 | 0.3171 | 0.3980 |
| **UnfairRec at Flat's clean specificity (%)** | | | | | | | | |
| Flat->Flat | 78.49 | 82.56 | 81.98 | 81.01 | 2.20 |  |  |  |
| RebalFlat->Flat | 80.81 | 81.40 | 82.56 | 81.59 | 0.89 |  |  |  |
| Tree->Skip | 83.14 | 86.05 | 80.23 | 83.14 | 2.91 |  |  |  |
| Tree - Flat (pp) | +4.65 | +3.49 | -1.74 | +2.13 | 3.41 | +1.08 | 0.3917 | 0.3640 |
| Tree - RebalFlat (pp) | +2.33 | +4.65 | -2.33 | +1.55 | 3.55 | +0.76 | 0.5286 | 0.3544 |
| RebalFlat - Flat (pp) | +2.33 | -1.16 | +0.58 | +0.58 | 1.74 | +0.58 | 0.6220 | 1.0000 |
| **Global Val-T 8-class Micro-F1 (%)** | | | | | | | | |
| Flat->Flat | 76.40 | 80.00 | 78.40 | 78.27 | 1.80 |  |  |  |
| RebalFlat->Flat | 76.36 | 79.44 | 78.45 | 78.09 | 1.57 |  |  |  |
| Tree->Skip | 78.97 | 80.42 | 76.97 | 78.79 | 1.74 |  |  |  |
| Tree - Flat (pp) | +2.57 | +0.42 | -1.43 | +0.52 | 2.00 | +0.45 | 0.6972 | 0.6368 |
| Tree - RebalFlat (pp) | +2.61 | +0.98 | -1.49 | +0.70 | 2.06 | +0.59 | 0.6158 | 0.5148 |
| RebalFlat - Flat (pp) | -0.04 | -0.56 | +0.05 | -0.18 | 0.33 | -0.96 | 0.4394 | 0.8280 |
| **UnfairRec (Global Val-T operating point) (%)** | | | | | | | | |
| Flat->Flat | 78.49 | 82.56 | 81.98 | 81.01 | 2.20 |  |  |  |
| RebalFlat->Flat | 74.42 | 80.23 | 80.81 | 78.49 | 3.54 |  |  |  |
| Tree->Skip | 86.63 | 86.05 | 79.07 | 83.91 | 4.21 |  |  |  |
| Tree - Flat (pp) | +8.14 | +3.49 | -2.91 | +2.91 | 5.55 | +0.91 | 0.4598 | 0.0342 |
| Tree - RebalFlat (pp) | +12.21 | +5.81 | -1.74 | +5.43 | 6.98 | +1.35 | 0.3107 | <0.0002 |
| RebalFlat - Flat (pp) | -4.07 | -2.33 | -1.16 | -2.52 | 1.46 | -2.98 | 0.0964 | 0.0328 |

- Same 1,108 training clauses in every column; only the training seed changes (Stage 1 seed s, Stage 2 seed s + 1000).
- Seed 42: Flat and Tree are the v4 runs, RebalFlat is a Round-2 run. Seeds 142 and 242 are Round-2 runs for all arms.
- With n = 3 a paired t-test has 2 degrees of freedom; p-values here are reported for completeness and were not part of a pre-registered verdict rule.
