### CLINC150 5-shot, closed-set prompt (Round-2 runs with the published run_closed.sh): every run (%)

| Arm | Subset | All acc | OOS F1 | In-scope acc | In-scope Macro-F1 | OOS recall | OOS precision | Cross-domain err | Invalid outputs |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Flat->Flat | s0 | 90.85 | 85.14 | 93.67 | 92.15 | 78.20 | 93.43 | 1.87 | 1 |
| Flat->Flat | s1 | 91.56 | 86.93 | 94.18 | 92.61 | 79.80 | 95.45 | 2.00 | 7 |
| Flat->Flat | s2 | 90.20 | 82.53 | 94.18 | 92.05 | 72.30 | 96.14 | 1.80 | 19 |
| Flat->Flat | mean | 90.87 | 84.87 | 94.01 | 92.27 | 76.77 | 95.01 | 1.89 | 9.0 |
| Tree->Skip (3.23% OOS in Stage 1) | s0 | 91.93 | 85.98 | 95.11 | 93.37 | 77.60 | 96.40 | 1.80 | 6 |
| Tree->Skip (3.23% OOS in Stage 1) | s1 | 92.00 | 86.74 | 94.71 | 93.16 | 79.80 | 95.00 | 1.38 | 1 |
| Tree->Skip (3.23% OOS in Stage 1) | s2 | 90.80 | 84.26 | 94.44 | 92.35 | 74.40 | 97.13 | 1.80 | 4 |
| Tree->Skip (3.23% OOS in Stage 1) | mean | 91.58 | 85.66 | 94.76 | 92.96 | 77.27 | 96.18 | 1.66 | 3.7 |
| TreeOOS625->Skip (6.25% OOS in Stage 1) | s0 | 92.16 | 87.14 | 94.96 | 93.30 | 79.60 | 96.25 | 1.73 | 2 |
| TreeOOS625->Skip (6.25% OOS in Stage 1) | s1 | 89.80 | 80.90 | 94.51 | 91.85 | 68.60 | 98.56 | 1.80 | 14 |
| TreeOOS625->Skip (6.25% OOS in Stage 1) | s2 | 90.36 | 81.92 | 94.73 | 92.32 | 70.70 | 97.38 | 1.40 | 7 |
| TreeOOS625->Skip (6.25% OOS in Stage 1) | mean | 90.78 | 83.32 | 94.73 | 92.49 | 72.97 | 97.40 | 1.64 | 7.7 |

- Test n = 5,500 (4,500 in-scope + 1,000 out-of-scope). Every arm: 120 + 120 = 240 optimizer steps, final checkpoint only. Seeds: s0 42, s1 43, s2 44.
- Pre-registered primary metrics: All accuracy and OOS F1.
- The three 5-shot subsets (800 training rows each) share no in-scope training utterance, but their 50 OOS training rows are drawn independently from the same 100-row pool: s0&s1 share 28 rows, s0&s2 share 27 rows, s1&s2 share 28 rows, s0&s1&s2 share 15 rows.
- Invalid outputs = generated strings that are not one of the 151 labels (count over all 5,500 test rows).
