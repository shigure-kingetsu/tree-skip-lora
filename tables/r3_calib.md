### Round 3: the timestamped calibration prediction (Tree has lower NLL and ECE than Flat on at least 4 of 5 seeds)

| Setting | metric | seeds Tree lower | Tree - Flat | p | status |
|:---|---:|---:|---:|---:|---:|
| **source of the prediction (post-hoc, shipped predictions)** | | | | | |
| Legal 20%, 5 subsets | NLL | 5/5 | -0.0456 | 0.0038 | source |
| Legal 20%, 5 subsets | ECE | 5/5 | -0.0075 | 0.0197 | source |
| Legal 100%, 3 seeds | NLL | 3/3 | -0.0197 | 0.2303 | source |
| Legal 100%, 3 seeds | ECE | 3/3 | -0.0032 | 0.2192 | source |
| DebugBench Static-12, 3 seeds | NLL | 2/3 | -0.0193 | 0.2042 | source |
| DebugBench Static-12, 3 seeds | ECE | 3/3 | -0.0095 | 0.1170 | source |
| **test of the timestamped prediction (runs not seen when it was registered)** | | | | | |
| Chinese N = 1,600, seeds 2-5 | NLL | 0/4 | +0.0326 | 0.0050 | not met |
| Chinese N = 1,600, seeds 2-5 | ECE | 0/4 | +0.0081 | 0.0042 | not met |
| Chinese N = 400, seeds 1-5 | NLL | 2/5 | +0.0481 | 0.5404 | not met |
| Chinese N = 400, seeds 1-5 | ECE | 1/5 | +0.0080 | 0.0528 | not met |
| Chinese N = 100, seeds 1-5 | NLL | 3/5 | -0.0775 | 0.7197 | not met |
| Chinese N = 100, seeds 1-5 | ECE | 2/5 | +0.0047 | 0.6807 | not met |
| OLID N = 250, seeds 1-2 (round B stopped) | NLL | 2/2 | -1.2949 | 0.2016 | not testable (2 seeds) |
| OLID N = 250, seeds 1-2 (round B stopped) | ECE | 1/2 | -0.0222 | 0.5595 | not testable (2 seeds) |

- NLL of the gold option and ECE with 15 equal-width bins on the top-class probability, as in r3/scripts/calib_all.py.
- Chinese N = 1,600 seed 1 was seen before the prediction was registered and is excluded, as the prediction states; seed 2 is the re-run after an invalid first attempt.
- On Chinese N = 1,600 the prediction fails in the opposite direction: Tree has the higher NLL and ECE on every tested seed.
