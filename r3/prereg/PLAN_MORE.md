# PLAN_MORE — pre-registration (written before any of these cells were trained)

Base: Qwen2.5-1.5B-Instruct, the same node data, adapter A and training settings as PLAN_NODES / PLAN_EXTRA
(LoRA r16 a32, batch 64, lr 3e-4, every new cell 150 steps). Trial seed 2 (not counted). Confirmatory seeds 1, 3, 4, 5, 6, 7, 8.
Data: build_more.py (subsets Random(1000+s); flipped para labels; replay subset Random(900+s)); manifest_more.json.
References reused from earlier runs: SH/SEP_compat_150 and SH/SEP_olid_150 (400 rows), SHR_para_150 and SEP_para_150 (clean para), SHR_compat_150 (replay 400).

## Questions
1. Data amount. In the earlier runs every cell saw the same 400 distinct rows; "learns in 40 steps" saved steps, not data.
   Here the step count is fixed (150) and the number of distinct new-node rows varies (25, 100; 400 = earlier cells).
2. Bad labels. Every label of the para node (old phenomenon, new wording) is flipped, as a systematic annotation error.
   Tree: the bad data goes into its own adapter (SEP_parabad_150), A is untouched. Shared: it goes into A with 400 replay rows (SHR_parabad_150).
   Question: does the error show up on a node whose own data is clean?
3. Replay amount. Replay 50 rows instead of 400 (SHR_compat_r50_150).

## Hypotheses (all paired over the 7 confirmatory seeds; holds if ≥6/7 same sign and paired t p<0.05)
- H10: new-node AUC SH_compat_n25 − SEP_compat_n25 > 0 (forking the main adapter learns a similar node from 25 rows better than a fresh adapter).
- H11: [SH − SEP]_compat_n25 − [SH − SEP]_olid_n25 > 0 (that data advantage depends on similarity).
- H12: accuracy on the matched OLD node (same phenomenon, old wording, clean data) SHR_para_150 − SHR_parabad_150 > 0
  (in a shared adapter, mislabeled data damages a clean node, so the symptom appears where the data is not at fault).
- H13: old4 drop SHR_compat_r50_150 − SHR_compat_150 > 0 (less replay, more forgetting: the cost of not keeping old data in a shared adapter).

Secondary (reported, not tested as claims): fork − fresh at 100 and 400 rows; fork − fresh on the different-logic node at 25 rows;
fork@25 vs fresh@100 and fresh@400; the 3 unrelated old nodes under bad para; para accuracy clean − bad for SEP and SHR; replay 50 vs no replay.

## Stop-loss
After seeds 1, 3, 4: if every main hypothesis of a question has ≥2 seeds with the opposite sign, that question stops.

## Not covered
Routing (choosing the node at inference) is not tested: in this benchmark the question wording names the node, so routing would be trivial and say nothing.
Cost is read from the existing training logs and adapter sizes, not from new runs.
