### CLINC150 5-shot, open-set prompt (labels not listed in the prompt; v4 runs): every run (%)

| Arm | Subset | All acc | OOS F1 | In-scope acc | In-scope Macro-F1 | OOS recall | OOS precision | Cross-domain err | Invalid outputs |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Flat->Flat | s0 | 86.07 | 75.43 | 90.98 | 92.72 | 64.00 | 91.82 | 1.09 | 492 |
| Flat->Flat | s1 | 85.09 | 68.64 | 92.16 | 93.22 | 53.30 | 96.38 | 1.31 | 559 |
| Flat->Flat | s2 | 87.84 | 79.01 | 91.71 | 92.97 | 70.40 | 90.03 | 1.04 | 362 |
| Flat->Flat | mean | 86.33 | 74.36 | 91.61 | 92.97 | 62.57 | 92.74 | 1.15 | 471.0 |
| Tree->Skip | s0 | 84.22 | 72.32 | 90.13 | 91.82 | 57.60 | 97.13 | 1.29 | 596 |
| Tree->Skip | s1 | 82.85 | 64.09 | 90.60 | 92.51 | 48.00 | 96.39 | 1.09 | 706 |
| Tree->Skip | s2 | 83.47 | 67.79 | 90.40 | 92.08 | 52.30 | 96.32 | 1.22 | 646 |
| Tree->Skip | mean | 83.52 | 68.06 | 90.38 | 92.14 | 52.63 | 96.61 | 1.20 | 649.3 |

- Zero-shot Qwen3.5-4B with the same open prompt: All accuracy 21.69, in-scope accuracy 6.71, OOS recall 89.10, OOS precision 20.73, OOS F1 33.63.
- Invalid outputs on the 1,000 OOS rows only: Flat 289 / 397 / 240, Tree 347 / 456 / 401 (s0 / s1 / s2).
- Reading every invalid string as an OOS prediction (same model outputs, different scoring): All accuracy Flat 91.95 vs Tree 90.81; OOS recall Flat 93.43 vs Tree 92.77 (3-subset means).
