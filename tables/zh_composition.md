### Chinese case study: what the two stages were trained on

| Item | Rows |
|:---|---:|
| flat localization rows (*_skip_loc; the test format) | 9517 |
| dimension-judgement rows (*_skip_dim) | 3200 |
| tree-node rows (L1 / L2 / L3) | 800 (548 / 206 / 46) |
| rows tagged kind = tree_replay | 430 |
| total Stage-2 rows (both arms) | 13947 |
| Flat control Stage 1: rows sampled from the Stage-2 file | 4800 |
| Tree Stage 1: tree warm-up rows (L1 / L2 / L3) | 4800 (3190 / 1392 / 218) |
| training rows drawn from the real-error pool (Stage-2 file / warm-up file) | 1798 (1523 / 275) |
| source documents of the real test errors that also occur in training | 1 of 21 |
| hard-clean test sentences that occur verbatim in training | 8 |

- Both arms share the Stage-2 file, which itself contains tree-node rows and replay rows; the Flat control's Stage 1 is a sample of that file. The comparison is therefore not a single-factor tree-vs-flat contrast and Stage 2 is not replay-free.
- Real training errors and real test errors come from the same three source works, so the real-error test rows are not out-of-distribution.
