### DebugBench Static-12: every run (%)

| Arm | Seed | Val Top-1 | Top-1 | 3-cat acc | Macro-F1 (12) | Bug Micro-F1 | Bug Macro-F1 | Macro PR-AUC | Bug recall | Clean spec | Cross-cat err |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Flat->Flat | seed 42 | 80.71 | 84.09 | 90.26 | 82.14 | 82.74 | 81.70 | 88.37 | 94.31 | 86.60 | 2.37 |
| Tree->Skip | seed 42 | 82.32 | 83.44 | 91.23 | 80.49 | 81.50 | 79.82 | 85.74 | 95.73 | 85.57 | 1.90 |
| Flat->Flat | seed 43 | 81.99 | 82.79 | 91.56 | 79.15 | 80.00 | 78.26 | 87.32 | 95.73 | 87.63 | 2.37 |
| Tree->Skip | seed 43 | 82.32 | 81.17 | 90.26 | 76.03 | 77.73 | 74.88 | 85.86 | 94.79 | 88.66 | 3.79 |
| Flat->Flat | seed 44 | 82.64 | 83.77 | 90.91 | 81.35 | 81.82 | 80.75 | 88.13 | 93.36 | 89.69 | 1.90 |
| Tree->Skip | seed 44 | 82.32 | 83.44 | 90.91 | 79.68 | 80.76 | 78.81 | 85.40 | 94.79 | 89.69 | 3.32 |

- Programs: 1,502 train, 311 validation, 308 test (clean + 7 syntax + 4 reference classes).
