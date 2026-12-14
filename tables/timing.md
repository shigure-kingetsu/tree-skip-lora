### Training wall-clock time on one RTX 3090, from the training logs (seconds; means over completed runs)

| Arm | runs | Stage 1 mean tokens | Stage 1 (s) | Stage 1 range (s) | Stage 2 (s) | Stage 1 + 2 (s) | gate eval (s) | Stage 1 vs Flat | Stage 1 + 2 vs Flat | Stage 1 + 2 + gate vs Flat |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Legal 20% (Saul-7B)** | | | | | | | | | | |
| Flat | 7 | 256.3 | 731 | 725-736 | 771 | 1502 | 0 | ref | ref | ref |
| RebalFlat | 7 | 261.7 | 749 | 745-753 | 771 | 1520 | 0 | +2.5% | +1.2% | +1.2% |
| Tree | 7 | 120.8 | 433 | 429-438 | 771 | 1205 | 248 | -40.7% | -19.8% | -3.3% |
| **Legal 100% (Saul-7B)** | | | | | | | | | | |
| Flat | 3 | 255.7 | 2826 | 2819-2831 | 3735 | 6561 | 0 | ref | ref | ref |
| RebalFlat | 1 | 261.5 | 2920 | 2920-2920 | 3736 | 6657 | 0 | +3.3% | +1.5% | +1.5% |
| Tree | 3 | 120.3 | 1670 | 1662-1677 | 3736 | 5406 | 248 | -40.9% | -17.6% | -13.8% |
| **CLINC150 closed-set, R2 (Qwen3.5-4B)** | | | | | | | | | | |
| Flat | 3 | 551.3 | 1635 | 1633-1636 | 1636 | 3271 | 0 | ref | ref | ref |
| Tree | 3 | 111.2 | 568 | 562-581 | 1636 | 2205 | 134 | -65.2% | -32.6% | -28.5% |
| TreeOOS625 | 3 | 111.3 | 550 | 547-555 | 1635 | 2185 | 134 | -66.3% | -33.2% | -29.1% |
| **CLINC150 closed-set, v4 archived (Qwen3.5-4B)** | | | | | | | | | | |
| Flat | 3 | 551.3 | 1631 | 1630-1634 | 1632 | 3263 | 0 | ref | ref | ref |
| Tree | 3 | 111.2 | 553 | 544-562 | 1631 | 2184 | n/a | -66.1% | -33.1% | -33.1% |
| **CLINC150 open-set, v4 (Qwen3.5-4B)** | | | | | | | | | | |
| Flat | 3 | 59.3 | 281 | 279-284 | 281 | 563 | 0 | ref | ref | ref |
| Tree | 3 | 111.2 | 377 | 376-378 | 280 | 657 | 134 | +34.0% | +16.8% | +40.7% |
| **DebugBench Static-12 (Coder-7B)** | | | | | | | | | | |
| Flat | 3 | 480.0 | 2322 | 2316-2326 | 2318 | 4640 | 0 | ref | ref | ref |
| Tree | 3 | 322.3 | 1701 | 1696-1706 | 2320 | 4022 | 44 | -26.7% | -13.3% | -12.4% |
| **DebugBench 19-class 25% (Qwen3.5-4B)** | | | | | | | | | | |
| Flat | 1 | 708.8 | 1183 | 1183-1183 | 1184 | 2368 | 0 | ref | ref | ref |
| Tree | 1 | 443.2 | 822 | 822-822 | 1187 | 2009 | 119 | -30.5% | -15.1% | -10.1% |
| **Legal Tree4 20% s0 (Saul-7B)** | | | | | | | | | | |
| Tree4 | 1 | 116.3 | 429 | 429-429 | 773 | 1202 | 309 | -41.3% | -20.0% | +0.6% |
| **Legal Tree4 100% (Saul-7B)** | | | | | | | | | | |
| Tree4 | 1 | 114.8 | 1620 | 1620-1620 | 3738 | 5357 | 309 | -42.7% | -18.3% | -13.6% |
| **DebugBench Clean-16 probe (Coder-7B)** | | | | | | | | | | |
| Tree | 1 | 414.0 | 2431 | 2431-2431 | n/a | n/a | 74 | n/a | n/a | n/a |

- Seconds are the 'Saved ... in N s' figures of the training script (training only; model loading and test-set evaluation are identical for all arms and excluded).
- Gate eval = the optional Stage-1 validation pass that only tree arms run.
- Both arms always run the same number of optimizer steps with the same batch size; the time difference comes from prompt length, not from fewer steps. 'Stage 1 mean tokens' is the mean number of tokens per Stage-1 training row, as printed in the '[train]' log lines.
- Tree4 rows use the Flat arm of the same benchmark as reference. The Clean-16 probe has no Flat arm.
- Only runs whose two stages both finished are averaged (the Clean-16 probe is Stage 1 only by design); the archived v4 closed-set runs ran no gate pass.
