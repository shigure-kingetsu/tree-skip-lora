### Training stages that were started but did not finish (all logs)

| Log | Stage header in the log | Training file | Seed | Status |
|:---|---:|---:|---:|---:|
| legal_rework/logs/modB.log | [Flat->Flat 100_seed43] Stage 1 (280 steps, LR=1e-4, seed=43) | flat100-train.jsonl | 43 | stopped after step 40 of 280 |
| debug_rework_v1/logs/debug25.log | [Flat->Flat 25_s1] Stage 2 (60 steps, LR=6e-5, INIT=s1/final) | flat25_s1-train.jsonl | 1043 | stopped after step 20 of 60 |

- 122 training stages appear in the shipped logs; 120 finished and 2 did not.
- The stopped 100% seed-43 Flat run (v4) was later run to completion from scratch in Round 2 (rework_r2/legal). The 19-class subsets s1 and s2 were never completed: the 19-class result is a single run.
