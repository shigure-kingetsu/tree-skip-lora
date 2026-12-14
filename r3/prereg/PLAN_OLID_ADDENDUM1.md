# OLID addendum 1 (after 6 runs at N=250, seeds 1-2)

Stopped: every arm was barely above the majority-class baseline (accuracy 69-70% vs 68% "not offensive"; Macro-F1
22-23; F1 of the two rarest classes 0). With 1 + 2 epochs the N=250 runs had about 13 + 16 optimizer steps: the
models were undertrained, so the comparison measured nothing. These six runs are kept in preds/ (round A) and reported.

Change (applies to all arms equally): Stage 1 = max(60, 2 epochs) steps at LR 2e-4; Stage 2 = max(60, 3 epochs)
steps at LR 1e-4; everything else as in PLAN_OLID.md. New predictions go to preds_b/. Stop rule fixed now: if after
the first 6 runs of round B the Flat arm's Macro-F1 at N=250 is still below 35, stop OLID and move on.
