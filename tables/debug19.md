### DebugBench 19-class with bug counting (Qwen3.5-4B, 25% subset s0, one training run per arm; %)

| Metric | zero-shot | Flat | Tree | Tree - Flat (pp) | item bootstrap 95% CI, p |
|:---|---:|---:|---:|---:|---:|
| Top-1 (19 classes) | 20.49 | 47.76 | 47.49 | -0.27 | [-2.99, +2.31], p=0.8734 |
| 5-category accuracy | 27.54 | 71.91 | 70.28 | -1.63 | [-4.07, +0.68], p=0.1848 |
| Macro-F1 (19 classes) | 10.19 | 45.88 | 45.96 | +0.08 | [-3.26, +3.33], p=0.9604 |
| Bug-only Micro-F1 (18) | 13.43 | 44.68 | 44.16 | -0.52 | [-3.43, +2.31], p=0.7292 |
| Bug-only Macro-F1 (18) | 8.93 | 44.86 | 44.84 | -0.02 | [-3.53, +3.37], p=0.9932 |
| Macro PR-AUC (19, tie-safe) | 19.04 | 48.87 | 47.49 | -1.38 | [-3.36, +1.23], p=0.3574 |
| Bug recall | 45.16 | 90.31 | 91.72 | +1.41 | [+0.00, +2.80], p=0.0506 |
| Clean specificity | 90.72 | 77.32 | 76.29 | -1.03 | [-8.51, +6.02], p=0.8830 |
| Cross-category bug error rate | 27.19 | 19.22 | 22.34 | +3.12 | [+0.77, +5.57], p=0.0126 |

- Test n = 737; every arm: 60 + 60 = 120 optimizer steps. One run per arm: no run-level replication. Validation Top-1: Flat 48.40, Tree 48.12.
- Top-1 exact McNemar: Tree-only correct 48, Flat-only correct 50, p = 0.9196.
- Subsets s1 and s2 were planned; s1 was stopped during the Flat arm's Stage 2 and s2 was never started (see table runs_incomplete).
