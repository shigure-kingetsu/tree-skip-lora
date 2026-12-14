### Round 3: secondary node-level contrasts (reported, not part of the pre-registered decisions)

| Plan | Base model | Contrast | per-seed differences (seeds 1, 3-8) | mean | seeds > 0 | p |
|:---|---:|---:|---:|---:|---:|---:|
| PLAN_NODES | Qwen2.5-1.5B | new-node AUC, different-logic node, 40 steps: fork - fresh | -0.3, -0.0, +0.3, +0.6, +0.7, -2.2, -0.5 | -0.21 | 3/7 | 0.5785 |
| PLAN_NODES | Qwen2.5-1.5B | new-node AUC, different-logic node, 150 steps: fork - fresh | -0.7, +0.8, -2.1, +0.2, -1.2, -0.2, +0.6 | -0.40 | 3/7 | 0.3544 |
| PLAN_NODES | Qwen2.5-1.5B | new-node AUC, similar node, 150 steps: fork - fresh | +0.0, -0.1, +0.1, +0.1, +0.2, -0.4, -1.1 | -0.16 | 4/7 | 0.3970 |
| PLAN_NODES | Qwen2.5-1.5B | old-node drop with replay, 40 steps: different-logic - similar node | -1.3, -1.5, -1.8, -3.6, -6.2, -2.3, +0.1 | -2.38 | 1/7 | 0.0211 |
| PLAN_NODES | Qwen2.5-1.5B | old-node drop with replay, 150 steps: different-logic - similar node | -2.4, -0.5, -5.3, -2.3, -1.9, -0.9, -2.4 | -2.23 | 0/7 | 0.0090 |
| PLAN_EXTRA | Qwen2.5-1.5B | drop of the 3 unrelated old nodes, paraphrase node without replay (150 steps) | +46.8, +9.0, +52.3, +45.2, +45.3, -0.1, +22.7 | +31.57 | 6/7 | 0.0071 |
| PLAN_EXTRA | Qwen2.5-1.5B | paraphrase-node AUC at 150 steps: fork - fresh | +0.0, +0.7, -0.8, -0.2, +0.0, +2.0, -0.8 | +0.12 | 4/7 | 0.7574 |
| PLAN_EXTRA | Qwen2.5-1.5B | new-node AUC, similar node, 40 steps: merged - fresh | -9.3, -16.7, -3.1, -20.5, -1.5, -18.2, -31.3 | -14.36 | 0/7 | 0.0111 |
| PLAN_EXTRA | Qwen2.5-1.5B | new-node AUC, similar node, 150 steps: merged - fresh | -0.7, -23.0, -2.7, -8.7, -3.0, -1.8, -23.0 | -8.99 | 0/7 | 0.0529 |
| PLAN_EXTRA | Qwen2.5-1.5B | new-node AUC, different-logic node, 40 steps: merged - fresh | -4.4, -3.3, -1.4, -1.9, -4.8, -5.3, -3.5 | -3.52 | 0/7 | 0.0007 |
| PLAN_EXTRA | Qwen2.5-1.5B | new-node AUC, different-logic node, 150 steps: merged - fresh | -3.3, -1.6, -0.5, -0.8, -3.7, -5.1, -1.8 | -2.40 | 0/7 | 0.0096 |
| PLAN_EXTRA | Qwen2.5-1.5B | old-node drop, similar node, 40 steps: merged - shared with replay | -1.1, -1.1, -3.9, -4.1, -4.2, -2.8, -1.3 | -2.64 | 0/7 | 0.0031 |
| PLAN_MORE | Qwen2.5-1.5B | new-node AUC, similar node, 100 rows: fork - fresh | +1.2, +8.2, +2.8, +22.3, +0.7, -1.2, +9.4 | +6.21 | 6/7 | 0.0896 |
| PLAN_MORE | Qwen2.5-1.5B | new-node AUC, similar node, 400 rows (= the 150-step cells): fork - fresh | +0.0, -0.1, +0.1, +0.1, +0.2, -0.4, -1.1 | -0.16 | 4/7 | 0.3970 |
| PLAN_MORE | Qwen2.5-1.5B | new-node AUC, different-logic node, 25 rows: fork - fresh | -6.2, -1.6, -23.1, -5.7, +13.9, +2.9, -4.2 | -3.40 | 2/7 | 0.4493 |
| PLAN_MORE | Qwen2.5-1.5B | new-node AUC, similar node: fork with 25 rows - fresh with 100 rows | -12.6, -18.4, -13.2, -7.7, -3.2, -7.0, -10.2 | -10.35 | 0/7 | 0.0015 |
| PLAN_MORE | Qwen2.5-1.5B | new-node AUC, similar node: fork with 25 rows - fresh with 400 rows | -17.5, -34.1, -27.9, -32.4, -5.9, -9.5, -25.4 | -21.80 | 0/7 | 0.0020 |
| PLAN_MORE | Qwen2.5-1.5B | paraphrase-node accuracy, separate adapter: clean - mislabelled data | +89.8, +85.8, +94.2, +98.0, +94.0, +77.2, +89.8 | +89.82 | 7/7 | <0.0001 |
| PLAN_MORE | Qwen2.5-1.5B | paraphrase-node accuracy, shared adapter with replay: clean - mislabelled data | +94.2, +94.8, +94.0, +97.5, +93.8, +77.2, +93.0 | +92.07 | 7/7 | <0.0001 |
| PLAN_MORE | Qwen2.5-1.5B | drop of the 3 unrelated old nodes, shared adapter with replay: mislabelled - clean paraphrase data | +2.2, +2.1, -2.2, -5.2, +2.0, -1.5, +0.0 | -0.36 | 3/7 | 0.7449 |
| PLAN_MORE | Qwen2.5-1.5B | old-node drop of the shared adapter: 50 replay rows - no replay | -25.4, -39.0, -38.1, -38.9, -32.7, -40.6, -29.2 | -34.85 | 0/7 | <0.0001 |

- Same units, seeds and test as table r3_nodes_prereg; these contrasts were listed as secondary in the plans or computed afterwards, so their p-values are descriptive.
