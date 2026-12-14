### Round 3: pre-registered hypotheses on node-level adapter allocation (BLiMP + OLID, 7 confirmatory seeds)

| Plan | Hyp. | Base model | Contrast (predicted > 0) | per-seed differences (seeds 1, 3-8) | mean | seeds > 0 | p | Verdict |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| PLAN_NODES | H1 | Qwen2.5-1.5B | old-node drop without replay: similar node - different-logic node (150 steps) | +25.9, +45.1, +26.7, +41.9, +38.1, +43.3, +40.7 | +37.40 | 7/7 | <0.0001 | holds |
| PLAN_NODES | H2 | Qwen2.5-1.5B | new-node AUC at 40 steps, similar node: fork of the main adapter - fresh adapter | +2.5, +13.1, +11.4, +12.5, +7.3, +2.3, +10.0 | +8.44 | 7/7 | 0.0027 | holds |
| PLAN_NODES | H3 | Qwen2.5-1.5B | old-node drop when the similar node is trained into the main adapter with replay (150 steps) | +4.9, +1.1, +7.6, +2.6, +3.8, +2.2, +2.4 | +3.53 | 7/7 | 0.0051 | holds |
| PLAN_NODES | H4 | Qwen2.5-1.5B | fork advantage at 40 steps: similar node - different-logic node | +2.8, +13.1, +11.1, +12.0, +6.6, +4.4, +10.5 | +8.65 | 7/7 | 0.0013 | holds |
| PLAN_EXTRA | H1b | SmolLM2-1.7B | as H1 | +39.5, +31.9, +32.6, +36.9, +36.9, +22.8, +39.0 | +34.24 | 7/7 | <0.0001 | holds |
| PLAN_EXTRA | H2b | SmolLM2-1.7B | as H2 | +1.8, +16.3, +21.1, +18.1, +1.9, +1.0, +10.8 | +10.15 | 7/7 | 0.0204 | holds |
| PLAN_EXTRA | H3b | SmolLM2-1.7B | as H3 | +4.9, +3.5, +0.8, +6.2, +4.5, +1.2, +5.5 | +3.81 | 7/7 | 0.0028 | holds |
| PLAN_EXTRA | H4b | SmolLM2-1.7B | as H4 | +2.5, +17.4, +20.8, +17.6, +1.4, +0.2, +10.9 | +10.12 | 7/7 | 0.0220 | holds |
| PLAN_EXTRA | H5 | Qwen2.5-1.5B | drop of the 3 unrelated old nodes without replay: similar (conflicting) node - same-meaning paraphrase node | -1.6, +38.5, -4.8, +0.0, -7.9, +52.3, +19.3 | +13.67 | 3/7 | 0.1776 | not supported |
| PLAN_EXTRA | H6 | Qwen2.5-1.5B | as H5, with replay | +3.7, +1.2, +5.3, -2.2, +3.1, +0.8, +2.2 | +2.02 | 6/7 | 0.0671 | not supported |
| PLAN_EXTRA | H7 | Qwen2.5-1.5B | paraphrase-node AUC at 40 steps: fork - fresh | +32.8, +8.5, +12.2, +2.3, +31.3, +18.6, +6.6 | +16.05 | 7/7 | 0.0125 | holds |
| PLAN_EXTRA | H8 | Qwen2.5-1.5B | old-node drop after weight merging (main + fresh adapter): similar node - different-logic node | +9.2, +10.3, +6.0, +2.4, +13.0, +6.1, +2.5 | +7.07 | 7/7 | 0.0033 | holds |
| PLAN_EXTRA | H9 | Qwen2.5-1.5B | old-node drop, similar node: weight merging - continued training with replay | +3.4, +9.2, -0.8, +0.1, +9.5, +4.4, +0.9 | +3.81 | 6/7 | 0.0532 | not supported |
| PLAN_MORE | H10 | Qwen2.5-1.5B | new-node AUC with 25 training rows, similar node: fork - fresh | +11.8, +2.8, +0.6, +1.8, +31.6, +29.2, +2.7 | +11.49 | 7/7 | 0.0645 | not supported |
| PLAN_MORE | H11 | Qwen2.5-1.5B | fork advantage with 25 rows: similar node - different-logic node | +17.9, +4.3, +23.7, +7.5, +17.7, +26.3, +6.8 | +14.89 | 7/7 | 0.0040 | holds |
| PLAN_MORE | H12 | Qwen2.5-1.5B | accuracy of the old node that the paraphrase node restates (shared adapter, replay): clean - mislabelled paraphrase data | +0.0, +1.0, +0.8, +2.2, +3.2, +11.0, +1.5 | +2.82 | 6/7 | 0.0942 | not supported |
| PLAN_MORE | H13 | Qwen2.5-1.5B | old-node drop of the shared adapter: 50 replay rows - 400 replay rows | +12.7, +6.6, +2.7, +5.8, +4.0, +6.6, +9.5 | +6.84 | 7/7 | 0.0017 | holds |

- Differences are in points: accuracy (%) for old-node drops and old-node accuracy, AUC x 100 for new-node and paraphrase-node AUC. An old-node drop is the main adapter A's mean accuracy on the old nodes minus the evaluated adapter's mean accuracy on the same nodes.
- Decision rule fixed in each plan before the confirmatory runs: a hypothesis holds if at least 6 of the 7 seeds have the predicted sign and the two-sided paired t-test over the 7 seeds gives p < 0.05. Seed 2 was the pilot of each plan and is not part of any test.
- SH = fork of the main adapter trained on the new node only; SHR = the same with replay of the old nodes (400 rows unless stated); SEP = fresh adapter; MG = the main adapter and the fresh adapter merged by adding their LoRA weights. Every grammar node asks 'does this sentence contain an error of type X?' over one BLiMP phenomenon; the similar new node is a held-out phenomenon asked the same way; the different-logic new node is OLID 'is this tweet offensive?'.
- No correction across the 17 tests; the three plans were registered and timestamped one after another (r3/prereg/).
