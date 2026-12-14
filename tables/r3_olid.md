### Round 3: OLID three-level tree versus flat, 250 training rows (round B, stopped by the experimenter after 2 of 5 seeds)

| Run | Macro-F1 | Macro PR-AUC (offensive types) | rare-class F1 | accuracy |
|:---|---:|---:|---:|---:|
| flat seed 1 | 37.39 | 24.39 | 12.31 | 69.12 |
| flat seed 2 | 33.34 | 19.21 | 10.59 | 63.50 |
| rebal seed 1 | 38.75 | 25.19 | 17.12 | 69.59 |
| rebal seed 2 | 35.49 | 22.43 | 13.00 | 69.35 |
| tree seed 1 | 39.16 | 25.09 | 16.17 | 67.69 |
| tree seed 2 | 33.30 | 22.68 | 11.99 | 68.13 |

- Deviation from the plan: the stop rule of addendum 1 (stop if Flat's Macro-F1 at N = 250 is still below 35 after the first 6 runs) did NOT trigger, because Flat's mean was just above 35. OLID was stopped anyway, by the experimenter, because the three arms were within 1-2 points, finishing would have taken about 7 more GPU hours and the GPU was needed for the Chinese runs. No test is reported for 2 seeds.
- Round A (6 undertrained runs, Macro-F1 22-23, all arms near the majority-class baseline) is described in addendum 1 and is not shipped.
