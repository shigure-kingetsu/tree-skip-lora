### Legal: Stage-1 validation gate of every Tree run (L1 binary gates: Recall / Precision / F1 in %; L2 nodes: multi-label accuracy in %)

| Tree run | K1 dispute | K2 unilateral | K3 (liability+bind, or liability) | K4 bind | L2 acc (K1 / K2 / K3) | L1 nodes failing | L1 nodes below always-no accuracy | gate |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| 20% s0 (seed 42) | 93.3 / 54.5 / 68.9 | 84.8 / 59.7 / 70.1 | 90.6 / 58.3 / 71.0 |  | 97.8 / 91.4 / 100.0 | K1_dispute | none | FAILED |
| 20% s1 (seed 43) | 95.6 / 46.7 / 62.8 | 92.4 / 64.2 / 75.8 | 94.1 / 31.6 / 47.3 |  | 97.8 / 96.2 / 98.8 | K1_dispute, K3_liability_bind | K1_dispute, K3_liability_bind | FAILED |
| 20% s2 (seed 44) | 95.6 / 54.4 / 69.4 | 88.6 / 62.0 / 72.9 | 85.9 / 49.0 / 62.4 |  | 93.3 / 86.7 / 100.0 | K1_dispute, K3_liability_bind | K3_liability_bind | FAILED |
| 20% s3 (seed 45) | 93.3 / 55.3 / 69.4 | 84.8 / 81.7 / 83.2 | 91.8 / 49.4 / 64.2 |  | 95.6 / 89.5 / 100.0 | K1_dispute, K3_liability_bind | K3_liability_bind | FAILED |
| 20% s4 (seed 46) | 93.3 / 50.0 / 65.1 | 89.5 / 70.1 / 78.7 | 90.6 / 33.2 / 48.6 |  | 97.8 / 91.4 / 100.0 | K1_dispute, K3_liability_bind | K3_liability_bind | FAILED |
| 20% s0 (seed 142) | 95.6 / 54.4 / 69.4 | 94.3 / 56.6 / 70.7 | 92.9 / 46.7 / 62.2 |  | 93.3 / 91.4 / 100.0 | K1_dispute, K3_liability_bind | K3_liability_bind | FAILED |
| 20% s0 (seed 242) | 88.9 / 70.2 / 78.4 | 94.3 / 53.2 / 68.0 | 92.9 / 49.7 / 64.8 |  | 95.6 / 88.6 / 100.0 | K2_unilateral, K3_liability_bind | K3_liability_bind | FAILED |
| 100% (seed 42) | 93.3 / 67.7 / 78.5 | 93.3 / 68.5 / 79.0 | 96.5 / 53.6 / 68.9 |  | 93.3 / 92.4 / 100.0 | K3_liability_bind | none | FAILED |
| 100% (seed 43) | 93.3 / 61.8 / 74.3 | 96.2 / 59.4 / 73.5 | 95.3 / 49.7 / 65.3 |  | 93.3 / 93.3 / 100.0 | K3_liability_bind | K3_liability_bind | FAILED |
| 100% (seed 44) | 95.6 / 50.6 / 66.2 | 92.4 / 66.9 / 77.6 | 95.3 / 52.6 / 67.8 |  | 93.3 / 89.5 / 100.0 | K1_dispute, K3_liability_bind | none | FAILED |
| Tree4 20% s0 (seed 42) | 93.3 / 60.9 / 73.7 | 94.3 / 42.3 / 58.4 | 97.0 / 38.9 / 55.6 | 100.0 / 32.7 / 49.3 | 95.6 / 90.5 | K2_unilateral, K3_liability, K4_bind | K2_unilateral, K3_liability, K4_bind | FAILED |
| Tree4 100% (seed 42) | 93.3 / 65.6 / 77.1 | 95.2 / 64.5 / 76.9 | 95.5 / 48.5 / 64.3 | 100.0 / 58.1 / 73.5 | 95.6 / 95.2 | K3_liability | K3_liability | FAILED |

- Criterion written in the run script before training: every L1 node needs validation Recall >= 80% and F1 >= 70%. The check is reported and training continues either way (use --strict_abort to stop).
- Across the seven Tree3 20% runs, 13 of 21 L1 nodes fail the criterion and 0 of 7 runs pass; no legal Tree run of any size passes.
- Tree4 has four L1 gates (K3 is liability only, K4 is bind) and two L2 nodes.
