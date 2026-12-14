### CLINC150 closed-set: the archived v4 runs and the Round-2 reruns of the same configuration (v4 -> R2, %)

| Arm | Metric | s0 | s1 | s2 | mean |
|:---|---:|---:|---:|---:|---:|
| Flat->Flat | All accuracy | 91.53 -> 90.85 (-0.67) | 91.22 -> 91.56 (+0.35) | 90.58 -> 90.20 (-0.38) | 91.11 -> 90.87 (-0.24) |
| Flat->Flat | In-scope accuracy | 94.18 -> 93.67 (-0.51) | 93.60 -> 94.18 (+0.58) | 94.73 -> 94.18 (-0.56) | 94.17 -> 94.01 (-0.16) |
| Flat->Flat | OOS recall | 79.60 -> 78.20 (-1.40) | 80.50 -> 79.80 (-0.70) | 71.90 -> 72.30 (+0.40) | 77.33 -> 76.77 (-0.57) |
| Flat->Flat | OOS F1 | 86.19 -> 85.14 (-1.06) | 86.84 -> 86.93 (+0.09) | 82.64 -> 82.53 (-0.11) | 85.23 -> 84.87 (-0.36) |
| Flat->Flat | invalid outputs (count of 5,500) | 18 -> 1 | 4 -> 7 | 33 -> 19 | 18.3 -> 9.0 |
| Flat->Flat | test items predicted differently by the two runs | 325 | 255 | 279 | 286.3 |
| Tree->Skip | All accuracy | 91.58 -> 91.93 (+0.35) | 91.18 -> 92.00 (+0.82) | 89.85 -> 90.80 (+0.95) | 90.87 -> 91.58 (+0.70) |
| Tree->Skip | In-scope accuracy | 95.33 -> 95.11 (-0.22) | 94.51 -> 94.71 (+0.20) | 94.18 -> 94.44 (+0.27) | 94.67 -> 94.76 (+0.08) |
| Tree->Skip | OOS recall | 74.70 -> 77.60 (+2.90) | 76.20 -> 79.80 (+3.60) | 70.40 -> 74.40 (+4.00) | 73.77 -> 77.27 (+3.50) |
| Tree->Skip | OOS F1 | 84.55 -> 85.98 (+1.43) | 84.71 -> 86.74 (+2.03) | 81.62 -> 84.26 (+2.64) | 83.63 -> 85.66 (+2.03) |
| Tree->Skip | invalid outputs (count of 5,500) | 4 -> 6 | 1 -> 1 | 11 -> 4 | 5.3 -> 3.7 |
| Tree->Skip | test items predicted differently by the two runs | 174 | 213 | 272 | 219.7 |
| Tree - Flat (pp) | All accuracy | +0.05 -> +1.07 | -0.04 -> +0.44 | -0.73 -> +0.60 | -0.24 -> +0.70 |
| Tree - Flat (pp) | In-scope accuracy | +1.16 -> +1.44 | +0.91 -> +0.53 | -0.56 -> +0.27 | +0.50 -> +0.75 |
| Tree - Flat (pp) | OOS recall | -4.90 -> -0.60 | -4.30 -> +0.00 | -1.50 -> +2.10 | -3.57 -> +0.50 |
| Tree - Flat (pp) | OOS F1 | -1.64 -> +0.84 | -2.13 -> -0.19 | -1.02 -> +1.72 | -1.60 -> +0.79 |

- Both rounds use byte-identical Flat and Tree training files and validation/test files (9 of the 9 files listed in both data manifests have identical SHA-256) and the same seeds. The Round-2 logs print MICRO=4, ACCUM=8, MAX_LEN=768; the v4 logs do not print these three settings. They were reconstructed for Round 2; the mean token counts and Stage-1 times of the two rounds agree (table timing). The differences in the upper rows are therefore rerun-to-rerun variation of what is, as far as the logs can show, one configuration.
- Round 2 supersedes v4 for the closed-set comparison by the pre-registered reproduction rule (see table prereg_verdicts); v4 is kept here for disclosure.
- Exploratory, not pre-registered: averaging the Tree - Flat difference of the two rounds within each subset gives All accuracy +0.23 pp (per subset +0.56, +0.20, -0.06; t(2) = +1.28, p = 0.3280).
