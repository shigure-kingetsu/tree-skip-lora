### Chinese case study (non-public data): final checkpoints, counts on the 1,005-item test set

| Arm | strict correct | real errors detected | real errors localized | synthetic errors localized | hard-clean kept clean | random-clean kept clean | real-error PR-AUC vs random / all clean (%) |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Flat->Flat control | 923/1005 | 30/45 | 27/45 | 247/280 | 266/280 | 383/400 | 71.14 / 67.17 |
| Tree->Skip | 921/1005 | 36/45 | 31/45 | 249/280 | 267/280 | 374/400 | 73.39 / 69.83 |
| Tree-only : Flat-only (exact p) | 21:23 (0.8804) | 6:0 (0.0312) | 4:0 (0.1250) |  |  | 3:12 (0.0352) |  |

- Aggregate counts only: the test items and per-item predictions contain source text and are not released, so this table cannot be recomputed from the public repository.
- With the Tree arm thresholded to the Flat arm's random-clean specificity: Tree 33/45 vs Flat 30/45 real errors detected; Tree-only 4, Flat-only 1, exact p = 0.3750.
- PR-AUC uses the same tie-safe average precision as the legal benchmark.
- With a k:0 split of discordant pairs an item-level percentile bootstrap returns p = 2 x (1 - k/n)^n whatever the data: 0.0049 for the 6:0 detection split and 0.0363 for the 4:0 localization split (Monte-Carlo estimates with 10,000 resamples: 0.0026 and 0.0334). These are several times smaller than the exact tests above, which are the appropriate ones for counts this small.
