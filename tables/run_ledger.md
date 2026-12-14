### Ledger of every training stage found in the logs

| Round | Benchmark | Arm | Stage | Training file | rows | truncated rows | mean tokens | steps | LR | seed | seconds |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v4 | Legal 20% (Saul-7B) | Flat | 1 | flat20_s0-train.jsonl | 1228 | 0 | 256.7 | 72 | 0.0001 | 42 | 735.8 |
| v4 | Legal 20% (Saul-7B) | Flat | 2 | flat20_s0-train.jsonl | 1228 | 0 | 256.7 | 76 | 5e-05 | 1042 | 774.3 |
| v4 | Legal 20% (Saul-7B) | Tree | 1 | tree20_s0-train.jsonl | 1126 | 0 | 121.2 | 72 | 0.0001 | 42 | 431.6 |
| v4 | Legal 20% (Saul-7B) | Tree | 2 | flat20_s0-train.jsonl | 1228 | 0 | 256.7 | 76 | 5e-05 | 1042 | 774.3 |
| v4 | Legal 20% (Saul-7B) | Flat | 1 | flat20_s1-train.jsonl | 1228 | 1 | 256.7 | 72 | 0.0001 | 43 | 731.9 |
| v4 | Legal 20% (Saul-7B) | Flat | 2 | flat20_s1-train.jsonl | 1228 | 1 | 256.7 | 76 | 5e-05 | 1043 | 771.2 |
| v4 | Legal 20% (Saul-7B) | Tree | 1 | tree20_s1-train.jsonl | 1126 | 0 | 120.6 | 72 | 0.0001 | 43 | 429.1 |
| v4 | Legal 20% (Saul-7B) | Tree | 2 | flat20_s1-train.jsonl | 1228 | 1 | 256.7 | 76 | 5e-05 | 1043 | 771.0 |
| v4 | Legal 20% (Saul-7B) | Flat | 1 | flat20_s2-train.jsonl | 1228 | 0 | 255.7 | 72 | 0.0001 | 44 | 725.1 |
| v4 | Legal 20% (Saul-7B) | Flat | 2 | flat20_s2-train.jsonl | 1228 | 0 | 255.7 | 76 | 5e-05 | 1044 | 765.0 |
| v4 | Legal 20% (Saul-7B) | Tree | 1 | tree20_s2-train.jsonl | 1126 | 0 | 120.9 | 72 | 0.0001 | 44 | 429.0 |
| v4 | Legal 20% (Saul-7B) | Tree | 2 | flat20_s2-train.jsonl | 1228 | 0 | 255.7 | 76 | 5e-05 | 1044 | 765.7 |
| v4 | Legal 100% (Saul-7B) | Flat | 1 | flat100-train.jsonl | 5954 | 1 | 255.7 | 280 | 0.0001 | 42 | 2819.3 |
| v4 | Legal 100% (Saul-7B) | Flat | 2 | flat100-train.jsonl | 5954 | 1 | 255.7 | 370 | 5e-05 | 1042 | 3726.7 |
| v4 | Legal 100% (Saul-7B) | Tree | 1 | tree100-train.jsonl | 4535 | 0 | 120.3 | 280 | 0.0001 | 42 | 1661.5 |
| v4 | Legal 100% (Saul-7B) | Tree | 2 | flat100-train.jsonl | 5954 | 1 | 255.7 | 370 | 5e-05 | 1042 | 3717.7 |
| v4 | Legal 100% (Saul-7B) | Flat | 1 | flat100-train.jsonl | 5954 | 1 | 255.7 | 280 | 0.0001 | 43 | STOPPED at step 40 |
| v4 | Legal Tree4 20% s0 (Saul-7B) | Tree4 | 1 | tree4_20_s0-train.jsonl | 1106 | 0 | 116.3 | 72 | 0.0001 | 42 | 428.7 |
| v4 | Legal Tree4 20% s0 (Saul-7B) | Tree4 | 2 | flat20_s0-train.jsonl | 1228 | 0 | 256.7 | 76 | 5e-05 | 1042 | 773.0 |
| v4 | Legal Tree4 100% (Saul-7B) | Tree4 | 1 | tree4_100-train.jsonl | 4433 | 0 | 114.8 | 280 | 0.0001 | 42 | 1619.6 |
| v4 | Legal Tree4 100% (Saul-7B) | Tree4 | 2 | flat100-train.jsonl | 5954 | 1 | 255.7 | 370 | 5e-05 | 1042 | 3737.6 |
| v4 | CLINC150 open-set, v4 (Qwen3.5-4B) | Flat | 1 | flat5_s0-train.jsonl | 800 |  | 59.3 | 120 | 0.0002 | 42 | 283.7 |
| v4 | CLINC150 open-set, v4 (Qwen3.5-4B) | Flat | 2 | flat5_s0-train.jsonl | 800 |  | 59.3 | 120 | 8e-05 | 1042 | 280.7 |
| v4 | CLINC150 open-set, v4 (Qwen3.5-4B) | Tree | 1 | tree5_s0-train.jsonl | 1550 |  | 111.2 | 120 | 0.0002 | 42 | 376.2 |
| v4 | CLINC150 open-set, v4 (Qwen3.5-4B) | Tree | 2 | flat5_s0-train.jsonl | 800 |  | 59.3 | 120 | 8e-05 | 1042 | 281.7 |
| v4 | CLINC150 open-set, v4 (Qwen3.5-4B) | Flat | 1 | flat5_s1-train.jsonl | 800 |  | 59.4 | 120 | 0.0002 | 43 | 281.0 |
| v4 | CLINC150 open-set, v4 (Qwen3.5-4B) | Flat | 2 | flat5_s1-train.jsonl | 800 |  | 59.4 | 120 | 8e-05 | 1043 | 287.6 |
| v4 | CLINC150 open-set, v4 (Qwen3.5-4B) | Tree | 1 | tree5_s1-train.jsonl | 1550 |  | 111.3 | 120 | 0.0002 | 43 | 375.9 |
| v4 | CLINC150 open-set, v4 (Qwen3.5-4B) | Tree | 2 | flat5_s1-train.jsonl | 800 |  | 59.4 | 120 | 8e-05 | 1043 | 276.6 |
| v4 | CLINC150 open-set, v4 (Qwen3.5-4B) | Flat | 1 | flat5_s2-train.jsonl | 800 |  | 59.2 | 120 | 0.0002 | 44 | 278.9 |
| v4 | CLINC150 open-set, v4 (Qwen3.5-4B) | Flat | 2 | flat5_s2-train.jsonl | 800 |  | 59.2 | 120 | 8e-05 | 1044 | 275.9 |
| v4 | CLINC150 open-set, v4 (Qwen3.5-4B) | Tree | 1 | tree5_s2-train.jsonl | 1550 |  | 111.1 | 120 | 0.0002 | 44 | 378.0 |
| v4 | CLINC150 open-set, v4 (Qwen3.5-4B) | Tree | 2 | flat5_s2-train.jsonl | 800 |  | 59.2 | 120 | 8e-05 | 1044 | 282.4 |
| v4 | DebugBench 19-class 25% (Qwen3.5-4B) | Flat | 1 | flat25_s0-train.jsonl | 803 | 96 | 708.8 | 60 | 0.00015 | 42 | 1183.3 |
| v4 | DebugBench 19-class 25% (Qwen3.5-4B) | Flat | 2 | flat25_s0-train.jsonl | 803 | 96 | 708.8 | 60 | 6e-05 | 1042 | 1184.4 |
| v4 | DebugBench 19-class 25% (Qwen3.5-4B) | Tree | 1 | tree25_s0-train.jsonl | 1483 | 18 | 443.2 | 60 | 0.00015 | 42 | 822.2 |
| v4 | DebugBench 19-class 25% (Qwen3.5-4B) | Tree | 2 | flat25_s0-train.jsonl | 803 | 96 | 708.8 | 60 | 6e-05 | 1042 | 1186.9 |
| v4 | DebugBench 19-class 25% (Qwen3.5-4B) | Flat | 1 | flat25_s1-train.jsonl | 794 | 50 | 682.3 | 60 | 0.00015 | 43 | 1156.1 |
| v4 | DebugBench 19-class 25% (Qwen3.5-4B) | Flat | 2 | flat25_s1-train.jsonl | 794 | 50 | 682.3 | 60 | 6e-05 | 1043 | STOPPED at step 20 |
| v4 | CLINC150 closed-set, v4 archived (Qwen3.5-4B) | Flat | 1 | flat5_s0-train.jsonl | 800 |  | 551.3 | 120 | 0.0002 | 42 | 1633.8 |
| v4 | CLINC150 closed-set, v4 archived (Qwen3.5-4B) | Flat | 2 | flat5_s0-train.jsonl | 800 |  | 551.3 | 120 | 8e-05 | 1042 | 1633.0 |
| v4 | CLINC150 closed-set, v4 archived (Qwen3.5-4B) | Tree | 1 | tree5_s0-train.jsonl | 1550 |  | 111.2 | 120 | 0.0002 | 42 | 544.1 |
| v4 | CLINC150 closed-set, v4 archived (Qwen3.5-4B) | Tree | 2 | flat5_s0-train.jsonl | 800 |  | 551.3 | 120 | 8e-05 | 1042 | 1629.6 |
| v4 | DebugBench Clean-16 probe (Coder-7B) | Tree | 1 | tree100-train.jsonl | 3374 | 35 | 414.0 | 140 | 0.0001 | 42 | 2430.6 |
| v4 | CLINC150 closed-set, v4 archived (Qwen3.5-4B) | Flat | 1 | flat5_s1-train.jsonl | 800 |  | 551.4 | 120 | 0.0002 | 43 | 1630.2 |
| v4 | CLINC150 closed-set, v4 archived (Qwen3.5-4B) | Flat | 2 | flat5_s1-train.jsonl | 800 |  | 551.4 | 120 | 8e-05 | 1043 | 1631.1 |
| v4 | CLINC150 closed-set, v4 archived (Qwen3.5-4B) | Tree | 1 | tree5_s1-train.jsonl | 1550 |  | 111.3 | 120 | 0.0002 | 43 | 553.5 |
| v4 | CLINC150 closed-set, v4 archived (Qwen3.5-4B) | Tree | 2 | flat5_s1-train.jsonl | 800 |  | 551.4 | 120 | 8e-05 | 1043 | 1631.1 |
| v4 | CLINC150 closed-set, v4 archived (Qwen3.5-4B) | Flat | 1 | flat5_s2-train.jsonl | 800 |  | 551.2 | 120 | 0.0002 | 44 | 1630.4 |
| v4 | CLINC150 closed-set, v4 archived (Qwen3.5-4B) | Flat | 2 | flat5_s2-train.jsonl | 800 |  | 551.2 | 120 | 8e-05 | 1044 | 1631.3 |
| v4 | CLINC150 closed-set, v4 archived (Qwen3.5-4B) | Tree | 1 | tree5_s2-train.jsonl | 1550 |  | 111.1 | 120 | 0.0002 | 44 | 561.5 |
| v4 | CLINC150 closed-set, v4 archived (Qwen3.5-4B) | Tree | 2 | flat5_s2-train.jsonl | 800 |  | 551.2 | 120 | 8e-05 | 1044 | 1631.2 |
| v4 | DebugBench Static-12 (Coder-7B) | Flat | 1 | flat100-train.jsonl | 1502 | 21 | 480.0 | 120 | 0.0001 | 42 | 2326.5 |
| v4 | DebugBench Static-12 (Coder-7B) | Flat | 2 | flat100-train.jsonl | 1502 | 21 | 480.0 | 120 | 5e-05 | 1042 | 2329.8 |
| v4 | DebugBench Static-12 (Coder-7B) | Tree | 1 | tree100-train.jsonl | 2528 | 11 | 322.3 | 120 | 0.0001 | 42 | 1705.9 |
| v4 | DebugBench Static-12 (Coder-7B) | Tree | 2 | flat100-train.jsonl | 1502 | 21 | 480.0 | 120 | 5e-05 | 1042 | 2324.9 |
| v4 | DebugBench Static-12 (Coder-7B) | Flat | 1 | flat100-train.jsonl | 1502 | 21 | 480.0 | 120 | 0.0001 | 43 | 2322.9 |
| v4 | DebugBench Static-12 (Coder-7B) | Flat | 2 | flat100-train.jsonl | 1502 | 21 | 480.0 | 120 | 5e-05 | 1043 | 2303.7 |
| v4 | DebugBench Static-12 (Coder-7B) | Tree | 1 | tree100-train.jsonl | 2528 | 11 | 322.3 | 120 | 0.0001 | 43 | 1696.4 |
| v4 | DebugBench Static-12 (Coder-7B) | Tree | 2 | flat100-train.jsonl | 1502 | 21 | 480.0 | 120 | 5e-05 | 1043 | 2304.5 |
| v4 | DebugBench Static-12 (Coder-7B) | Flat | 1 | flat100-train.jsonl | 1502 | 21 | 480.0 | 120 | 0.0001 | 44 | 2316.2 |
| v4 | DebugBench Static-12 (Coder-7B) | Flat | 2 | flat100-train.jsonl | 1502 | 21 | 480.0 | 120 | 5e-05 | 1044 | 2321.8 |
| v4 | DebugBench Static-12 (Coder-7B) | Tree | 1 | tree100-train.jsonl | 2528 | 11 | 322.3 | 120 | 0.0001 | 44 | 1701.3 |
| v4 | DebugBench Static-12 (Coder-7B) | Tree | 2 | flat100-train.jsonl | 1502 | 21 | 480.0 | 120 | 5e-05 | 1044 | 2332.0 |
| R2 | CLINC150 closed-set, R2 (Qwen3.5-4B) | Flat | 1 | flat5_s0-train.jsonl | 800 | 0 | 551.3 | 120 | 0.0002 | 42 | 1635.9 |
| R2 | CLINC150 closed-set, R2 (Qwen3.5-4B) | Flat | 2 | flat5_s0-train.jsonl | 800 | 0 | 551.3 | 120 | 8e-05 | 1042 | 1637.2 |
| R2 | CLINC150 closed-set, R2 (Qwen3.5-4B) | Tree | 1 | tree5_s0-train.jsonl | 1550 | 0 | 111.2 | 120 | 0.0002 | 42 | 581.1 |
| R2 | CLINC150 closed-set, R2 (Qwen3.5-4B) | Tree | 2 | flat5_s0-train.jsonl | 800 | 0 | 551.3 | 120 | 8e-05 | 1042 | 1636.4 |
| R2 | CLINC150 closed-set, R2 (Qwen3.5-4B) | TreeOOS625 | 1 | tree5_oos625_s0-train.jsonl | 1600 | 0 | 111.3 | 120 | 0.0002 | 42 | 555.2 |
| R2 | CLINC150 closed-set, R2 (Qwen3.5-4B) | TreeOOS625 | 2 | flat5_s0-train.jsonl | 800 | 0 | 551.3 | 120 | 8e-05 | 1042 | 1635.8 |
| R2 | CLINC150 closed-set, R2 (Qwen3.5-4B) | TreeOOS625 | 1 | tree5_oos625_s1-train.jsonl | 1600 | 0 | 111.4 | 120 | 0.0002 | 43 | 548.3 |
| R2 | CLINC150 closed-set, R2 (Qwen3.5-4B) | TreeOOS625 | 2 | flat5_s1-train.jsonl | 800 | 0 | 551.4 | 120 | 8e-05 | 1043 | 1633.8 |
| R2 | CLINC150 closed-set, R2 (Qwen3.5-4B) | TreeOOS625 | 1 | tree5_oos625_s2-train.jsonl | 1600 | 0 | 111.2 | 120 | 0.0002 | 44 | 547.4 |
| R2 | CLINC150 closed-set, R2 (Qwen3.5-4B) | TreeOOS625 | 2 | flat5_s2-train.jsonl | 800 | 0 | 551.2 | 120 | 8e-05 | 1044 | 1634.3 |
| R2 | CLINC150 closed-set, R2 (Qwen3.5-4B) | Flat | 1 | flat5_s1-train.jsonl | 800 | 0 | 551.4 | 120 | 0.0002 | 43 | 1633.3 |
| R2 | CLINC150 closed-set, R2 (Qwen3.5-4B) | Flat | 2 | flat5_s1-train.jsonl | 800 | 0 | 551.4 | 120 | 8e-05 | 1043 | 1633.9 |
| R2 | CLINC150 closed-set, R2 (Qwen3.5-4B) | Tree | 1 | tree5_s1-train.jsonl | 1550 | 0 | 111.3 | 120 | 0.0002 | 43 | 561.8 |
| R2 | CLINC150 closed-set, R2 (Qwen3.5-4B) | Tree | 2 | flat5_s1-train.jsonl | 800 | 0 | 551.4 | 120 | 8e-05 | 1043 | 1635.2 |
| R2 | CLINC150 closed-set, R2 (Qwen3.5-4B) | Flat | 1 | flat5_s2-train.jsonl | 800 | 0 | 551.2 | 120 | 0.0002 | 44 | 1635.8 |
| R2 | CLINC150 closed-set, R2 (Qwen3.5-4B) | Flat | 2 | flat5_s2-train.jsonl | 800 | 0 | 551.2 | 120 | 8e-05 | 1044 | 1637.0 |
| R2 | CLINC150 closed-set, R2 (Qwen3.5-4B) | Tree | 1 | tree5_s2-train.jsonl | 1550 | 0 | 111.1 | 120 | 0.0002 | 44 | 561.7 |
| R2 | CLINC150 closed-set, R2 (Qwen3.5-4B) | Tree | 2 | flat5_s2-train.jsonl | 800 | 0 | 551.2 | 120 | 8e-05 | 1044 | 1637.6 |
| R2 | Legal 20% (Saul-7B) | RebalFlat | 1 | rebalflat20_s0-train.jsonl | 1126 | 0 | 262.1 | 72 | 0.0001 | 42 | 751.2 |
| R2 | Legal 20% (Saul-7B) | RebalFlat | 2 | flat20_s0-train.jsonl | 1228 | 0 | 256.7 | 76 | 5e-05 | 1042 | 774.1 |
| R2 | Legal 20% (Saul-7B) | RebalFlat | 1 | rebalflat20_s1-train.jsonl | 1126 | 0 | 261.5 | 72 | 0.0001 | 43 | 744.9 |
| R2 | Legal 20% (Saul-7B) | RebalFlat | 2 | flat20_s1-train.jsonl | 1228 | 1 | 256.7 | 76 | 5e-05 | 1043 | 771.8 |
| R2 | Legal 20% (Saul-7B) | RebalFlat | 1 | rebalflat20_s2-train.jsonl | 1126 | 0 | 261.8 | 72 | 0.0001 | 44 | 744.9 |
| R2 | Legal 20% (Saul-7B) | RebalFlat | 2 | flat20_s2-train.jsonl | 1228 | 0 | 255.7 | 76 | 5e-05 | 1044 | 766.1 |
| R2 | Legal 20% (Saul-7B) | Flat | 1 | flat20_s3-train.jsonl | 1228 | 0 | 256.4 | 72 | 0.0001 | 45 | 731.0 |
| R2 | Legal 20% (Saul-7B) | Flat | 2 | flat20_s3-train.jsonl | 1228 | 0 | 256.4 | 76 | 5e-05 | 1045 | 769.1 |
| R2 | Legal 20% (Saul-7B) | RebalFlat | 1 | rebalflat20_s3-train.jsonl | 1126 | 0 | 261.8 | 72 | 0.0001 | 45 | 748.3 |
| R2 | Legal 20% (Saul-7B) | RebalFlat | 2 | flat20_s3-train.jsonl | 1228 | 0 | 256.4 | 76 | 5e-05 | 1045 | 769.5 |
| R2 | Legal 20% (Saul-7B) | Tree | 1 | tree20_s3-train.jsonl | 1126 | 0 | 120.9 | 72 | 0.0001 | 45 | 436.0 |
| R2 | Legal 20% (Saul-7B) | Tree | 2 | flat20_s3-train.jsonl | 1228 | 0 | 256.4 | 76 | 5e-05 | 1045 | 769.4 |
| R2 | Legal 20% (Saul-7B) | Flat | 1 | flat20_s4-train.jsonl | 1228 | 0 | 255.3 | 72 | 0.0001 | 46 | 725.3 |
| R2 | Legal 20% (Saul-7B) | Flat | 2 | flat20_s4-train.jsonl | 1228 | 0 | 255.3 | 76 | 5e-05 | 1046 | 765.9 |
| R2 | Legal 20% (Saul-7B) | RebalFlat | 1 | rebalflat20_s4-train.jsonl | 1126 | 0 | 260.7 | 72 | 0.0001 | 46 | 752.1 |
| R2 | Legal 20% (Saul-7B) | RebalFlat | 2 | flat20_s4-train.jsonl | 1228 | 0 | 255.3 | 76 | 5e-05 | 1046 | 766.2 |
| R2 | Legal 20% (Saul-7B) | Tree | 1 | tree20_s4-train.jsonl | 1126 | 0 | 119.8 | 72 | 0.0001 | 46 | 431.8 |
| R2 | Legal 20% (Saul-7B) | Tree | 2 | flat20_s4-train.jsonl | 1228 | 0 | 255.3 | 76 | 5e-05 | 1046 | 768.9 |
| R2 | Legal 20% (Saul-7B) | Flat | 1 | flat20_s0-train.jsonl | 1228 | 0 | 256.7 | 72 | 0.0001 | 142 | 734.3 |
| R2 | Legal 20% (Saul-7B) | Flat | 2 | flat20_s0-train.jsonl | 1228 | 0 | 256.7 | 76 | 5e-05 | 1142 | 775.1 |
| R2 | Legal 20% (Saul-7B) | RebalFlat | 1 | rebalflat20_s0-train.jsonl | 1126 | 0 | 262.1 | 72 | 0.0001 | 142 | 753.4 |
| R2 | Legal 20% (Saul-7B) | RebalFlat | 2 | flat20_s0-train.jsonl | 1228 | 0 | 256.7 | 76 | 5e-05 | 1142 | 776.3 |
| R2 | Legal 20% (Saul-7B) | Tree | 1 | tree20_s0-train.jsonl | 1126 | 0 | 121.2 | 72 | 0.0001 | 142 | 437.6 |
| R2 | Legal 20% (Saul-7B) | Tree | 2 | flat20_s0-train.jsonl | 1228 | 0 | 256.7 | 76 | 5e-05 | 1142 | 776.4 |
| R2 | Legal 20% (Saul-7B) | Flat | 1 | flat20_s0-train.jsonl | 1228 | 0 | 256.7 | 72 | 0.0001 | 242 | 732.9 |
| R2 | Legal 20% (Saul-7B) | Flat | 2 | flat20_s0-train.jsonl | 1228 | 0 | 256.7 | 76 | 5e-05 | 1242 | 775.1 |
| R2 | Legal 20% (Saul-7B) | RebalFlat | 1 | rebalflat20_s0-train.jsonl | 1126 | 0 | 262.1 | 72 | 0.0001 | 242 | 750.0 |
| R2 | Legal 20% (Saul-7B) | RebalFlat | 2 | flat20_s0-train.jsonl | 1228 | 0 | 256.7 | 76 | 5e-05 | 1242 | 773.7 |
| R2 | Legal 20% (Saul-7B) | Tree | 1 | tree20_s0-train.jsonl | 1126 | 0 | 121.2 | 72 | 0.0001 | 242 | 437.1 |
| R2 | Legal 20% (Saul-7B) | Tree | 2 | flat20_s0-train.jsonl | 1228 | 0 | 256.7 | 76 | 5e-05 | 1242 | 773.9 |
| R2 | Legal 100% (Saul-7B) | RebalFlat | 1 | rebalflat100-train.jsonl | 4535 | 0 | 261.5 | 280 | 0.0001 | 42 | 2920.3 |
| R2 | Legal 100% (Saul-7B) | RebalFlat | 2 | flat100-train.jsonl | 5954 | 1 | 255.7 | 370 | 5e-05 | 1042 | 3736.4 |
| R2 | Legal 100% (Saul-7B) | Flat | 1 | flat100-train.jsonl | 5954 | 1 | 255.7 | 280 | 0.0001 | 43 | 2827.7 |
| R2 | Legal 100% (Saul-7B) | Flat | 2 | flat100-train.jsonl | 5954 | 1 | 255.7 | 370 | 5e-05 | 1043 | 3738.9 |
| R2 | Legal 100% (Saul-7B) | Tree | 1 | tree100-train.jsonl | 4535 | 0 | 120.3 | 280 | 0.0001 | 43 | 1676.8 |
| R2 | Legal 100% (Saul-7B) | Tree | 2 | flat100-train.jsonl | 5954 | 1 | 255.7 | 370 | 5e-05 | 1043 | 3750.9 |
| R2 | Legal 100% (Saul-7B) | Flat | 1 | flat100-train.jsonl | 5954 | 1 | 255.7 | 280 | 0.0001 | 44 | 2830.9 |
| R2 | Legal 100% (Saul-7B) | Flat | 2 | flat100-train.jsonl | 5954 | 1 | 255.7 | 370 | 5e-05 | 1044 | 3739.6 |
| R2 | Legal 100% (Saul-7B) | Tree | 1 | tree100-train.jsonl | 4535 | 0 | 120.3 | 280 | 0.0001 | 44 | 1672.0 |
| R2 | Legal 100% (Saul-7B) | Tree | 2 | flat100-train.jsonl | 5954 | 1 | 255.7 | 370 | 5e-05 | 1044 | 3738.6 |

- 'truncated rows' is blank where the training script of that run did not print a truncation count (the v4 CLINC150 runs).
- Arm of a Stage-2 row is the arm whose Stage-1 adapter it continues from.
