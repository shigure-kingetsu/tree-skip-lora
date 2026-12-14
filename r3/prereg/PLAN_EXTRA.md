# Pre-registration: adapter allocation, follow-up experiments (non-conflicting node, weight merging, second base)

Written 2026-12-13 after a pilot on seed 2 only (seed 2 is excluded from every test below). Code: build_para.py, merge_ad.py, run_extra.sh, score_extra.py, score_nodes.py (all in this folder). Data and design otherwise as PLAN_NODES.md.

## Conditions
- para node: for seed s, old node PHEN[s % 5] asked with a reworded question ("Text: ... Does this text contain <reworded description>?"), trained on 400 rows built from BLiMP pairs not used in the base data; labels agree exactly with the old node. Tested on 400 rows from the fixed test pairs (test_para.jsonl).
- SH_para_b / SHR_para_150 / SEP_para_b: continue A without replay / continue A with 400 replay rows / fresh adapter; b in {40, 150} steps.
- MG_c_b: concatenation merge of A and SEP_c_b (delta_A + delta_SEP, weights 1:1), c in {compat, olid, para}.
- old3 = the three old nodes other than the para node; old4 = all four old nodes. "drop" = accuracy of A minus accuracy of the adapter on those nodes (test_all.jsonl).
- Second base: HuggingFaceTB/SmolLM2-1.7B-Instruct (Apache-2.0), same data, same training settings (A = 300 steps, LR 3e-4, r 16), cells needed for H1-H4 only.

## Validation seeds and decision rule
Seeds 1, 3, 4, 5, 6, 7, 8 (n = 7). A hypothesis holds if at least 6 of 7 paired differences have the stated sign and the paired t-test gives p < 0.05.
Stop-loss: if after seeds 1, 3, 4 (each part separately) every primary hypothesis of that part has at least two seeds with the wrong sign, that part stops.

## Part 1, Qwen2.5-1.5B (primary)
- H5: drop3(SH_compat_150) - drop3(SH_para_150) > 0. Conflict adds damage beyond plain forgetting.
- H6: drop3(SHR_compat_150) - drop3(SHR_para_150) > 0. With replay, sharing a non-conflicting node costs less than sharing a conflicting one.
- H7: para-node AUC, SH_para_40 - SEP_para_40 > 0. Forking the main adapter helps a same-meaning node.
- H8: drop4(MG_compat_150) - drop4(MG_olid_150) > 0. Weight merging hurts more for a similar (conflicting) node than for a different-logic node.
- H9: drop4(MG_compat_150) - drop4(SHR_compat_150) > 0. For a similar node, merging weights hurts old nodes more than continued training with replay.
- Secondary (reported, same rule): drop3(SH_para_150) > 0 (forgetting without replay even when nothing conflicts).

## Part 2, SmolLM2-1.7B (replication of PLAN_NODES.md H1-H4, same definitions)
- H1b: drop(SH_compat_150) - drop(SH_olid_150) > 0
- H2b: new-node AUC, SH_compat_40 - SEP_compat_40 > 0
- H3b: drop(SHR_compat_150) > 0
- H4b: (SH_compat_40 - SEP_compat_40) - (SH_olid_40 - SEP_olid_40), new-node AUC, > 0
Validity check: if A's mean old-node accuracy over the validation seeds is below 85%, Part 2 is reported as not interpretable.

## Pilot (seed 2, not counted)
Qwen: drop3 SH_compat_150 51.5, SH_para_150 26.1, SHR_compat_150 6.0, SHR_para_150 0.1; para AUC SH_para_40 97.6, SEP_para_40 89.1; drop4 MG_compat_150 31.4, MG_olid_150 1.7, SHR_compat_150 5.2. SmolLM2 A: old-node accuracy 89.8.
