### CLINC150: Stage-1 validation gate of every Tree run (%), with the validation OOS F1 of the final Stage-2 models for a like-for-like comparison

| Tree run | Subset | L1 11-way acc | L1 OOS recall | L1 OOS precision | L1 OOS F1 | L2 15-way acc | gate (>= 85% both) | final Flat model: val OOS F1 | final Tree model: val OOS F1 |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| open v4, Tree | s0 | 96.26 | 73.00 | 86.90 | 79.35 | 97.67 | PASSED | 80.57 | 85.28 |
| open v4, Tree | s1 | 94.94 | 78.00 | 81.25 | 79.59 | 97.40 | PASSED | 72.32 | 76.44 |
| open v4, Tree | s2 | 95.23 | 72.00 | 88.89 | 79.56 | 97.40 | PASSED | 71.43 | 78.31 |
| closed R2, Tree (3.23% OOS) | s0 | 95.23 | 74.00 | 84.09 | 78.72 | 97.13 | PASSED | 81.25 | 85.17 |
| closed R2, Tree (3.23% OOS) | s1 | 94.97 | 77.00 | 75.49 | 76.24 | 97.57 | PASSED | 83.18 | 83.78 |
| closed R2, Tree (3.23% OOS) | s2 | 94.00 | 75.00 | 72.82 | 73.89 | 97.53 | PASSED | 83.41 | 86.60 |
| closed R2, TreeOOS625 (6.25% OOS) | s0 | 95.10 | 76.00 | 80.00 | 77.95 | 97.57 | PASSED | 81.25 | 85.85 |
| closed R2, TreeOOS625 (6.25% OOS) | s1 | 95.35 | 76.00 | 80.00 | 77.95 | 97.70 | PASSED | 83.18 | 85.42 |
| closed R2, TreeOOS625 (6.25% OOS) | s2 | 95.16 | 77.00 | 80.21 | 78.57 | 97.77 | PASSED | 83.41 | 87.00 |

- Gate rows are measured on the tree validation file (3,100 L1 rows incl. 100 OOS; 3,000 L2 rows given the gold domain).
- The two right-hand columns are the Stage-2 final models on the flat validation file (3,000 in-scope + 100 OOS): this, not a test-set number, is the fair comparison for the L1 OOS F1 of the Stage-1 tree.
- The archived v4 closed-set runs did not run a gate check; the Round-2 reruns do.
