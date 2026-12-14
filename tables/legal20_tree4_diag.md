### Legal 20%, subset s0 seed 42 only: Tree4 single-run diagnostic (%; differences in pp with item-bootstrap p)

| Metric | Flat | Tree3 | Tree4 | Tree4-Flat (p) | Tree4-Tree3 (p) |
|:---|---:|---:|---:|---:|---:|
| Macro PR-AUC | 86.87 | 88.48 | 85.53 | -1.34 (0.5694) | -2.95 (0.0416) |
| Global Val-T 8-class Micro-F1 | 76.40 | 78.97 | 76.39 | -0.01 (0.9922) | -2.58 (0.0872) |
| Global Val-T 8-class Macro-F1 | 79.27 | 80.24 | 79.53 | +0.26 (0.8828) | -0.71 (0.6680) |
| Per-class Val-T 8-class Micro-F1 | 77.62 | 78.82 | 77.93 | +0.31 (0.8642) | -0.89 (0.6150) |
| Per-class Val-T 8-class Macro-F1 | 80.07 | 80.91 | 80.59 | +0.52 (0.7450) | -0.32 (0.8446) |
| Official 9-class Micro-F1 | 95.77 | 96.05 | 95.64 | -0.12 (0.7312) | -0.41 (0.1926) |
| Official 9-class Macro-F1 | 82.06 | 82.84 | 82.51 | +0.45 (0.7526) | -0.33 (0.8200) |
| Argmax 8-class Micro-F1 | 76.19 | 77.59 | 76.62 | +0.43 (0.7728) | -0.97 (0.3960) |
| Argmax 8-class Macro-F1 | 79.41 | 79.73 | 79.36 | -0.05 (0.9830) | -0.38 (0.7234) |
| UnfairRec | 78.49 | 86.63 | 84.88 | +6.40 (0.0002) | -1.74 (0.4548) |
| CleanSpec | 98.33 | 97.77 | 97.56 | -0.77 (0.0056) | -0.21 (0.4964) |
| UnfairRec at Flat's clean specificity | 78.49 | 83.14 | 80.23 | +1.74 (0.7434) | -2.91 (0.2770) |
| Test Top-1 | 96.14 | 96.33 | 96.02 | -0.12 (0.7656) | -0.31 (0.2426) |

- Single training run per arm; see the note under table legal100_seed42_diag.
