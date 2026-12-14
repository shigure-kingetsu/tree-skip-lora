# Prediction registered before the results it is tested on (calibration)

Source of the hypothesis: post-hoc analysis of the shipped predictions (calib_all.py, calib_all.json): on legal 20%
Tree had lower test NLL, Brier score, ECE (15 bins) and a lower share of errors made with p >= 0.9 than Flat on 5/5
subsets and than RebalFlat on 5/5 subsets, while accuracy did not differ; the same direction held on legal 100%
(3/3 seeds for NLL, ECE, overconfident errors), DebugBench Static-12 (ECE 3/3) and DebugBench 19-class (1 run).

Prediction, to be tested on runs whose results are not yet known at the time of this timestamp:
1. Chinese R3 (N=1,600, seeds 2-5; and the N=400 and N=100 sweeps, seeds 1-5): Tree has lower test NLL and lower ECE
   than Flat on >= 4 of 5 seeds in each size; run-level paired t-test, one test per metric per size.
2. OLID round B (every size with 5 seeds): Tree has lower test NLL and ECE than Flat on >= 4/5 seeds.
3. Accuracy is NOT predicted to differ.
Metrics are computed by calib_r3.py / calib_olid.py exactly as in calib_all.py (NLL of the gold option, ECE with
15 equal-width bins on the top-class probability, share of wrong top-1 predictions with p >= 0.9).
Already seen at this time: Chinese R3 seed 1 (both arms) and OLID round A (six undertrained runs, excluded). These
are excluded from the test of this prediction.
