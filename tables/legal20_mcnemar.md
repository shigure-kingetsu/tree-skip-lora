### Legal 20%: exact McNemar tests per run on unfair-clause detection (172 unfair, 1,435 fair test clauses)

| Run | A vs B | detected A / B (own Val-T point) | A-only : B-only | exact p | detected A / B (Flat's specificity) | A-only : B-only | exact p | false alarms A / B (own point) | A-only : B-only | exact p |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| s0 | Tree vs Flat | 149 / 135 | 14:0 | 0.0001 | 143 / 135 | 9:1 | 0.0215 | 32 / 24 | 12:4 | 0.0768 |
| s0 | Tree vs RebalFlat | 149 / 128 | 21:0 | <0.0001 | 143 / 139 | 8:4 | 0.3877 | 32 / 14 | 20:2 | 0.0001 |
| s0 | RebalFlat vs Flat | 128 / 135 | 4:11 | 0.1185 | 139 / 135 | 7:3 | 0.3438 | 14 / 24 | 1:11 | 0.0063 |
| s1 | Tree vs Flat | 147 / 144 | 4:1 | 0.3750 | 147 / 144 | 4:1 | 0.3750 | 35 / 39 | 8:12 | 0.5034 |
| s1 | Tree vs RebalFlat | 147 / 148 | 3:4 | 1.0000 | 147 / 148 | 3:4 | 1.0000 | 35 / 39 | 9:13 | 0.5235 |
| s1 | RebalFlat vs Flat | 148 / 144 | 5:1 | 0.2188 | 148 / 144 | 5:1 | 0.2188 | 39 / 39 | 14:14 | 1.0000 |
| s2 | Tree vs Flat | 151 / 139 | 14:2 | 0.0042 | 151 / 139 | 14:2 | 0.0042 | 33 / 31 | 17:15 | 0.8601 |
| s2 | Tree vs RebalFlat | 151 / 147 | 8:4 | 0.3877 | 151 / 141 | 13:3 | 0.0213 | 33 / 42 | 9:18 | 0.1221 |
| s2 | RebalFlat vs Flat | 147 / 139 | 8:0 | 0.0078 | 141 / 139 | 5:3 | 0.7266 | 42 / 31 | 16:5 | 0.0266 |
| s3 | Tree vs Flat | 142 / 138 | 8:4 | 0.3877 | 135 / 140 | 4:9 | 0.2668 | 43 / 38 | 8:3 | 0.2266 |
| s3 | Tree vs RebalFlat | 142 / 136 | 9:3 | 0.1460 | 135 / 132 | 7:4 | 0.5488 | 43 / 42 | 12:11 | 1.0000 |
| s3 | RebalFlat vs Flat | 136 / 138 | 4:6 | 0.7539 | 132 / 140 | 3:11 | 0.0574 | 42 / 38 | 13:9 | 0.5235 |
| s4 | Tree vs Flat | 140 / 138 | 5:3 | 0.7266 | 138 / 139 | 3:4 | 1.0000 | 45 / 38 | 10:3 | 0.0923 |
| s4 | Tree vs RebalFlat | 140 / 136 | 7:3 | 0.3438 | 138 / 137 | 4:3 | 1.0000 | 45 / 35 | 17:7 | 0.0639 |
| s4 | RebalFlat vs Flat | 136 / 138 | 2:4 | 0.6875 | 137 / 139 | 3:5 | 0.7266 | 35 / 38 | 10:13 | 0.6776 |
| s0 seed 142 | Tree vs Flat | 148 / 142 | 9:3 | 0.1460 | 148 / 142 | 9:3 | 0.1460 | 27 / 25 | 13:11 | 0.8388 |
| s0 seed 142 | Tree vs RebalFlat | 148 / 138 | 13:3 | 0.0213 | 148 / 140 | 13:5 | 0.0963 | 27 / 23 | 11:7 | 0.4807 |
| s0 seed 142 | RebalFlat vs Flat | 138 / 142 | 3:7 | 0.3438 | 140 / 142 | 4:6 | 0.7539 | 23 / 25 | 3:5 | 0.7266 |
| s0 seed 242 | Tree vs Flat | 136 / 141 | 5:10 | 0.3018 | 138 / 141 | 5:8 | 0.5811 | 26 / 29 | 7:10 | 0.6291 |
| s0 seed 242 | Tree vs RebalFlat | 136 / 139 | 4:7 | 0.5488 | 138 / 142 | 3:7 | 0.3438 | 26 / 27 | 4:5 | 1.0000 |
| s0 seed 242 | RebalFlat vs Flat | 139 / 141 | 6:8 | 0.7905 | 142 / 141 | 8:7 | 1.0000 | 27 / 29 | 4:6 | 0.7539 |

- Own Val-T point: a clause is flagged when any unfair class reaches that arm's validation-tuned global threshold.
- Flat's specificity: both arms thresholded on 1 - p(Fair) at the clean specificity of that run's Flat arm (so the Flat arm is compared at its own specificity).
- 21 runs x comparisons, 3 exact tests each: these per-run tests are descriptive and are not corrected for multiplicity; the run-level t-test in table legal20_tests is the primary inference.
