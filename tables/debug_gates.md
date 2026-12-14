### DebugBench: Stage-1 validation accuracy of every tree node (correct/total = %)

| Tree run | L1 category | L2 syntax | L2 reference | L2 logic | L2 multiple |
|:---|---:|---:|---:|---:|---:|
| 19-class, 25% s0 (Qwen3.5-4B, 5-way L1) | 492/719 = 68.4 | 73/106 = 68.9 | 92/102 = 90.2 | 40/84 = 47.6 | 168/324 = 51.9 |
| Clean-16 probe, Stage 1 only (Coder-7B, 4-way L1) | 301/395 = 76.2 | 81/106 = 76.4 | 90/102 = 88.2 | 46/84 = 54.8 |  |
| Static-12 seed 42 (Coder-7B, 3-way L1) | 279/311 = 89.7 | 77/106 = 72.6 | 91/102 = 89.2 |  |  |
| Static-12 seed 43 (Coder-7B, 3-way L1) | 281/311 = 90.4 | 78/106 = 73.6 | 90/102 = 88.2 |  |  |
| Static-12 seed 44 (Coder-7B, 3-way L1) | 279/311 = 89.7 | 81/106 = 76.4 | 91/102 = 89.2 |  |  |

- The DebugBench recipes check accuracy >= 85% per node; by that rule every DebugBench tree run has at least one failing node (Static-12: L2 syntax in all three seeds).
- Clean-16 L1: 94 errors on 395 validation rows, of which 46 are logic/clean confusions.
- Clean-16 L1 restricted to rows whose gold category is clean, syntax or reference: 256/311 = 82.3% correct. (Dropping the rows that were mispredicted as logic gives 256/281 = 91.1%; that denominator removes errors and is not an accuracy.)
- Clean-16 is a Stage-1 gate probe only: no Stage 2 and no Flat arm were trained for it.
