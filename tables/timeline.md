### Start and end markers written by the run scripts (UTC)

| Run group | Marker | Time (UTC) |
|:---|---:|---:|
| legal_rework | START_MOD_A | Thu Dec 10 07:37:15 UTC 2026 |
| legal_rework | END_MOD_A | Thu Dec 10 10:53:36 UTC 2026 |
| legal_rework | START_MOD_B | Thu Dec 10 10:57:40 UTC 2026 |
| legal_rework | START_ABLATIONS | Thu Dec 10 14:45:05 UTC 2026 |
| clinc_rework | START_CLINC150 | Thu Dec 10 18:53:43 UTC 2026 |
| clinc_rework | END_CLINC150 | Thu Dec 10 20:22:31 UTC 2026 |
| debug_rework_v1 | START_DEBUG25 | Thu Dec 10 20:29:21 UTC 2026 |
| debug_clean16 | START_PROBES | Thu Dec 10 22:32:51 UTC 2026 |
| debug_clean16 | END_PROBES | Fri Dec 11 01:05:50 UTC 2026 |
| clinc_closed | START_CLINC_CLOSED_S1S2 | Fri Dec 11 01:15:01 UTC 2026 |
| clinc_closed | END_CLINC_CLOSED_S1S2 | Fri Dec 11 04:56:01 UTC 2026 |
| debug_static12 | START_STATIC12 | Fri Dec 11 05:01:13 UTC 2026 |
| debug_static12 | END_STATIC12 | Fri Dec 11 12:30:12 UTC 2026 |
| rework_r2 (autochain) | AUTOCHAIN_START waiting for PID 46061 (CLINC r2_repro_oos) | 2026-12-11 19:33:12 UTC |
| rework_r2 (autochain) | PID 46061 finished! Checking CLINC s0 repro & completing s1/s2 via RUN_MODE=all... | 2026-12-11 21:50:13 UTC |
| rework_r2 (autochain) | CLINC_ALL_CLOSED_COMPLETE! Swapping coder7b -> saul7b... | 2026-12-12 01:54:58 UTC |
| rework_r2 (autochain) | Building Legal R2 datasets (s3, s4, RebalFlat 20% & 100%)... | 2026-12-12 01:56:58 UTC |
| rework_r2 (autochain) | Launching Legal R2-1 & R2-2 (MODE=r2_delta, CLEAN_ADAPTERS=1)... | 2026-12-12 01:57:00 UTC |
| rework_r2 (autochain) | ALL_R2_STAGES_COMPLETE! | 2026-12-12 18:50:42 UTC |

- The closed-set CLINC150 setting starts as 'PROBE 1' in debug_clean16/logs/probes.log, after the open-set run group had ended: it is a post-hoc setting.
- The Round-2 protocol is timestamped 2026-12-11 17:03:36 UTC (DigiCert; the Sectigo token is two seconds later).
- The launch time of the first Round-2 process (CLINC150 R2-3: Flat and Tree on s0, then TreeOOS625 on s0-s2; 'PID 46061' above) was not logged. It ended at 2026-12-11 21:50:13 UTC and its log holds 10 training stages and 14 evaluation passes with 16,703 s of logged time, so it was launched no later than 2026-12-11 17:11:50 UTC, 494 s after the timestamp. The time needed to load the model before each training and evaluation process is not part of the logged time, so the launch may have preceded the timestamp by a few minutes: the logs cannot show which came first.
- The first evaluation pass of that process ended at least 3,573 s after its launch. For any Round-2 result to have existed at the time of the timestamp, that process would need more than 68 minutes of unlogged time.
- Every other Round-2 process was launched after that one had ended (rows above): the remaining CLINC150 subsets on 2026-12-11 at 21:50 UTC and the legal runs on 2026-12-12 at 01:57 UTC.
