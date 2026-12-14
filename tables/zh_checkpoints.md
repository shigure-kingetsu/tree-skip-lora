### Chinese case study: the six Tree checkpoints that were scored on the test set

| Tree checkpoint (step) | strict correct | real errors detected | real errors localized | random-clean kept clean | real errors detected at >= 95.75% specificity |
|:---|---:|---:|---:|---:|---:|
| 145 | 881/1005 | 36/45 | 31/45 | 356/400 | 30/45 |
| 290 | 920/1005 | 31/45 | 26/45 | 374/400 | 30/45 |
| 435 | 921/1005 | 37/45 | 33/45 | 368/400 | 32/45 |
| 580 | 923/1005 | 32/45 | 28/45 | 376/400 | 32/45 |
| 725 | 927/1005 | 33/45 | 29/45 | 378/400 | 33/45 |
| 870 | 921/1005 | 36/45 | 31/45 | 374/400 | 33/45 |
| Flat control (final step only) | 923/1005 | 30/45 | 27/45 | 383/400 | 31/45 |

- The Flat control was trained once and scored only at its final step; the Tree configuration was scored at six checkpoints.
- Across the six checkpoints of the one Tree run, real-error detection ranges from 31 to 37 of 45; the final-step comparison is 36 against 30.
- A separate single-class model (huan; its own test set of 232 items, 26 of them real errors; no Flat control) was scored at 6 checkpoints (steps 48 to 288): 15, 16, 15, 8, 12, 12 of 26 real errors detected.
- The 45 real test errors were scored by 117 evaluation files during development (per development directory: dec10 24, dec11 30, dec12 39, dec13 6, dec14 6, dec15 12; these are directory names, not dates).
