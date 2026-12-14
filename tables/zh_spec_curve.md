### Chinese case study: real errors detected (of 45) at matched random-clean specificity

| Arm | >= 99.0% | >= 98.0% | >= 97.5% | >= 97.0% | >= 95.75% | >= 95.0% | >= 94.0% | >= 93.5% | >= 93.0% | >= 92.0% | >= 90.0% |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Flat | 22 | 29 | 29 | 29 | 31 | 31 | 31 | 31 | 35 | 35 | 35 |
| Tree | 20 | 28 | 30 | 31 | 33 | 35 | 35 | 36 | 36 | 36 | 37 |
| Tree - Flat | -2 | -1 | +1 | +2 | +2 | +4 | +4 | +5 | +1 | +1 | +2 |

- Negatives: the 400 random-clean test sentences; score 1 - p(no-defect option).
- Both arms are thresholded on that score here. At Flat's own specificity (95.75%) the thresholded Flat arm detects 31, while Flat's actual decisions, which define that specificity, detect 30 (table zh_case); the paired test in table zh_case uses the actual Flat decisions.
