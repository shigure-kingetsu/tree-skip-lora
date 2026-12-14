### Round 3: mean over the 7 confirmatory seeds of every node-level cell used in the tests

| Cell | new node | new-node AUC | old-node drop |
|:---|---:|---:|---:|
| **Qwen2.5-1.5B: main adapter A, mean accuracy on the 4 old nodes 95.54 (lowest seed 93.75)** | | | |
| SEP_compat_n25 | similar | 65.60 | 0 (separate) |
| SH_compat_n25 | similar | 77.08 | 25.70 |
| SEP_compat_40 | similar | 89.95 | 0 (separate) |
| SH_compat_40 | similar | 98.38 | 37.83 |
| SH_compat_150 | similar | 98.72 | 45.21 |
| SHR_compat_40 | similar | 97.08 | 3.37 |
| SHR_compat_150 | similar | 98.55 | 3.53 |
| SHR_compat_r50_150 | similar | 98.35 | 10.37 |
| MG_compat_40 | similar | 75.59 | 0.72 |
| MG_compat_150 | similar | 89.89 | 7.34 |
| SEP_olid_40 | different-logic | 89.07 | 0 (separate) |
| SH_olid_40 | different-logic | 88.85 | 3.48 |
| SH_olid_150 | different-logic | 87.54 | 7.81 |
| MG_olid_150 | different-logic | 85.53 | 0.27 |
| **SmolLM2-1.7B: main adapter A, mean accuracy on the 4 old nodes 93.21 (lowest seed 90.12)** | | | |
| SEP_compat_40 | similar | 87.38 | 0 (separate) |
| SH_compat_40 | similar | 97.53 | 32.38 |
| SH_compat_150 | similar | 98.50 | 43.62 |
| SHR_compat_150 | similar | 98.08 | 3.81 |
| SEP_olid_40 | different-logic | 87.33 | 0 (separate) |
| SH_olid_40 | different-logic | 87.36 | 6.77 |
| SH_olid_150 | different-logic | 85.80 | 9.38 |

- Cell names: arm_node_steps; n25 / n100 = 25 / 100 training rows of the new node (the 40- and 150-step cells use 400 rows); r50 = 50 replay rows instead of 400.
- A separate adapter (SEP) does not change the main adapter, so its old-node drop is 0 by construction.
