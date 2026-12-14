# R3 addendum 1 (written after seeing ONE result: tree_seed1 = 894/1005 strict at N=1,600)

Observation that triggers it: with 1,600 Stage-2 rows the task is already near its ceiling (full data: 921/1005),
so N=1,600 is not a low-data regime for this backbone. Added before any further result is known:
same design, smaller data. N1 = N2 = N for N in {100, 400}; arms Tree and Flat (Flat's Stage 1 = N other flat
rows); seeds 1..5; build_r3.py with N1=N2=N (same sampler, random.Random(1000+seed)); Stage 1: 1 epoch LR 1e-4,
Stage 2: 2 epochs LR 6e-5; same metrics, test and reading as PLAN_R3.md, applied per size.
Queue order: the five Tree/Flat pairs at N=1,600, then this sweep, then the FlatSame arm at N=1,600.
