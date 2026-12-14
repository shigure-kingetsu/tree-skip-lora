### Legal 20%: secondary metrics, 5-subset means (%) and mean differences (pp)

| Metric | Flat | RebalFlat | Tree | Tree-Flat | wins | p (t) | p (boot) | Tree-Rebal | wins | p (t) | p (boot) | Rebal-Flat | wins | p (t) | p (boot) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| UnfairRec (Global Val-T operating point) | 80.70 | 80.81 | 84.77 | +4.07 | 5/5 | 0.0483 | <0.0002 | +3.95 | 4/5 | 0.1427 | 0.0002 | +0.12 | 2/5 | 0.9427 | 0.9012 |
| CleanSpec (Global Val-T operating point) | 97.63 | 97.60 | 97.38 | -0.25 | 1/5 | 0.1707 | 0.0898 | -0.22 | 2/5 | 0.5456 | 0.1556 | -0.03 | 2/5 | 0.9146 | 0.8434 |
| Global Val-T 8-class Micro-F1 | 76.59 | 76.92 | 77.85 | +1.26 | 4/5 | 0.0758 | 0.1000 | +0.93 | 3/5 | 0.1867 | 0.2312 | +0.33 | 2/5 | 0.5770 | 0.6084 |
| Global Val-T 8-class Macro-F1 | 78.72 | 79.09 | 79.73 | +1.02 | 4/5 | 0.1619 | 0.2504 | +0.64 | 3/5 | 0.3932 | 0.3696 | +0.38 | 2/5 | 0.6853 | 0.6648 |
| Per-class Val-T 8-class Micro-F1 | 76.78 | 77.19 | 77.21 | +0.44 | 3/5 | 0.5265 | 0.6130 | +0.02 | 3/5 | 0.9806 | 0.9828 | +0.42 | 4/5 | 0.4672 | 0.5008 |
| Per-class Val-T 8-class Macro-F1 | 78.83 | 79.16 | 79.61 | +0.78 | 3/5 | 0.4580 | 0.4220 | +0.45 | 4/5 | 0.5693 | 0.5710 | +0.33 | 3/5 | 0.7552 | 0.6846 |
| Official 9-class Micro-F1 (per-class Val-T) | 95.38 | 95.43 | 95.40 | +0.02 | 2/5 | 0.8732 | 0.9016 | -0.03 | 3/5 | 0.8402 | 0.8730 | +0.05 | 4/5 | 0.5789 | 0.6930 |
| Official 9-class Macro-F1 (per-class Val-T) | 80.93 | 81.23 | 81.63 | +0.70 | 3/5 | 0.4589 | 0.4232 | +0.40 | 4/5 | 0.5726 | 0.5710 | +0.30 | 3/5 | 0.7537 | 0.6852 |
| Argmax 8-class Micro-F1 | 75.49 | 75.35 | 76.42 | +0.93 | 3/5 | 0.5640 | 0.2658 | +1.07 | 4/5 | 0.3834 | 0.1946 | -0.14 | 3/5 | 0.8813 | 0.8236 |
| Argmax 8-class Macro-F1 | 77.98 | 78.04 | 78.72 | +0.74 | 2/5 | 0.6711 | 0.4496 | +0.68 | 3/5 | 0.3932 | 0.4004 | +0.06 | 2/5 | 0.9655 | 0.9318 |
| Test Top-1 (any gold label) | 95.79 | 95.83 | 95.98 | +0.19 | 3/5 | 0.4987 | 0.2552 | +0.15 | 3/5 | 0.5259 | 0.3692 | +0.04 | 3/5 | 0.8410 | 0.7936 |
| Validation Top-1 (any gold label) | 95.42 | 95.62 | 95.54 | +0.12 | 2/5 | 0.3766 | n/a | -0.08 | 2/5 | 0.7135 | n/a | +0.20 | 4/5 | 0.0635 | n/a |
| Unfair-vs-fair ROC-AUC (score 1 - p(Fair)) | 97.33 | 97.27 | 98.05 | +0.71 | 5/5 | 0.0261 | n/a | +0.78 | 4/5 | 0.0382 | n/a | -0.06 | 3/5 | 0.8424 | n/a |
| UnfairRec at Flat's clean specificity (score = max class prob) | 80.81 | 81.16 | 82.91 | +2.09 | 3/5 | 0.2525 | 0.5144 | +1.74 | 4/5 | 0.1841 | 0.3884 | +0.35 | 3/5 | 0.7695 | 0.7978 |

- 14 secondary metrics x 3 comparisons = 42 run-level tests: Bonferroni line 0.05 / 42 = 0.0012. These are descriptive; none is a pre-registered primary test.
- Thresholds (Global Val-T, per-class Val-T) are tuned on the validation split only. Argmax uses no threshold.
