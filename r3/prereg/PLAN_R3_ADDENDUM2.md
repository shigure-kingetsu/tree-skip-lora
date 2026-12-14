# R3 addendum 2 (written after Chinese N=1,600 seeds 1 and 3; before any N=100 / N=400 result)

Seen: N=1,600 strict Tree-Flat +13 (seed 1) and -1 (seed 3) items; seed 2 Tree invalid (Stage-2 OOM).
Changes, fixed before any small-N result exists:
1. Equal optimizer steps at every size, so that only the amount of data changes: Stage 1 about 50 steps, Stage 2
   about 100 steps (as at N=1,600). N=400: Stage 1 4 epochs (52 steps), Stage 2 8 epochs (104 steps).
   N=100: Stage 1 13 epochs (52 steps), Stage 2 25 epochs (100 steps). LRs unchanged (1e-4, 6e-5).
2. Order: N=100 seeds 1-5, N=400 seeds 1-5, then N=1,600 seeds 4-5 and the seed-2 Tree rerun. FlatSame is dropped
   for lack of GPU time.
3. The calibration prediction (PREDICTION_CALIBRATION.md) is unchanged; its test on N=1,600 seed 3 came out against it
   (Tree NLL 0.380 vs Flat 0.356) and is reported as such.
Reading per size as in PLAN_R3.md.
