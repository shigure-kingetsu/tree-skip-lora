### Legal UNFAIR-ToS 100% (5,532 training clauses): Flat vs Tree3 on 3 training seeds

| Arm / comparison | seed 42 | seed 43 | seed 44 | mean | wins | t(2) | run-level p | bootstrap 95% CI, p |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Macro PR-AUC (8 unfair classes, tie-safe) (%), pre-registered primary metric** | | | | | | | | |
| Flat->Flat | 89.89 | 89.45 | 89.20 | 89.51 |  |  |  |  |
| Tree3->Skip | 91.24 | 88.64 | 90.04 | 89.97 |  |  |  |  |
| Tree3 - Flat (pp) | +1.34 | -0.80 | +0.84 | +0.46 | 2/3 | +0.71 | 0.5506 | [-0.90, +1.73], p=0.5500 |
| **Global Val-T 8-class Micro-F1 (%), pre-registered primary metric** | | | | | | | | |
| Flat->Flat | 81.54 | 79.68 | 80.43 | 80.55 |  |  |  |  |
| Tree3->Skip | 80.11 | 79.67 | 82.01 | 80.60 |  |  |  |  |
| Tree3 - Flat (pp) | -1.43 | -0.01 | +1.58 | +0.05 | 1/3 | +0.05 | 0.9623 | [-1.81, +1.90], p=0.9610 |

- Every arm: 280 + 370 = 650 optimizer steps, final checkpoint only. Seed 42 runs are v4; seeds 43 and 44 are Round-2 runs.
- Two primary tests: Bonferroni line 0.025. Pre-registered rule: Tree3 beats Flat only if 3/3 seeds are positive and run-level p < 0.05.
