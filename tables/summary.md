### Overview: Tree->Skip versus equal-budget Flat->Flat on the main metric of every setting

| Setting | Runs | Metric | Flat | Tree | Tree - Flat (pp) | runs with Tree ahead | run-level p | Reading |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Legal UNFAIR-ToS 20% (Saul-7B) | 5 subsets | Macro PR-AUC | 85.18 | 87.93 | +2.75 | 5/5 | 0.0062 | Tree ahead; also ahead of the rebalanced flat control by +1.95 pp (5/5, p = 0.0165); pre-registered criterion met |
| Legal UNFAIR-ToS 20% (Saul-7B) | 5 subsets | Unfair recall at Flat's clean specificity | 81.05 | 83.02 | +1.98 | 3/5 | 0.3264 | no reliable difference (second pre-registered primary metric) |
| Legal UNFAIR-ToS 100% (Saul-7B) | 3 seeds | Macro PR-AUC | 89.51 | 89.97 | +0.46 | 2/3 | 0.5506 | no difference |
| Legal UNFAIR-ToS 100% (Saul-7B) | 3 seeds | Global Val-T Micro-F1 | 80.55 | 80.60 | +0.05 | 1/3 | 0.9623 | no difference |
| CLINC150 5-shot, closed-set prompt (Qwen3.5-4B) | 3 subsets | All accuracy | 90.87 | 91.58 | +0.70 | 3/3 | 0.0664 | Tree ahead in 3/3 but not significant with n = 3; the archived v4 runs of the same configuration gave -0.24 pp; pre-registered control arm failed its criterion |
| CLINC150 5-shot, closed-set prompt (Qwen3.5-4B) | 3 subsets | OOS F1 | 84.87 | 85.66 | +0.79 | 2/3 | 0.2878 | no reliable difference |
| CLINC150 5-shot, open-set prompt (Qwen3.5-4B) | 3 subsets | All accuracy | 86.33 | 83.52 | -2.82 | 0/3 | 0.0689 | Tree behind in 3/3 |
| DebugBench Static-12 (Qwen2.5-Coder-7B) | 3 seeds | Macro-F1 (12 classes) | 80.88 | 78.73 | -2.15 | 0/3 | 0.0473 | Tree behind in 3/3: small, consistent negative (raw p < 0.05, above the Bonferroni line) |
| DebugBench Static-12 (Qwen2.5-Coder-7B) | 3 seeds | Macro PR-AUC | 87.94 | 85.67 | -2.27 | 0/3 | 0.0305 | Tree behind in 3/3: small, consistent negative (raw p < 0.05, above the Bonferroni line) |
| DebugBench 19-class (Qwen3.5-4B) | 1 run | Top-1 | 47.76 | 47.49 | -0.27 | n/a | n/a | single run, no difference (item bootstrap p = 0.8734) |
| Chinese case study, non-public (Qwen3.5-4B) | 1 run | real errors detected at Flat's random-clean specificity | 30/45 | 33/45 | +3 items | n/a | exact 0.3750 | no difference at matched specificity; not a single-factor comparison; test set reused during development |

- Flat and Tree columns are means over the runs, in %. Run-level p: two-sided paired t-test with the training run as the unit.
- Every row uses the final Stage-2 checkpoint and the same number of optimizer steps in both arms.
- No row is corrected for multiplicity here; see table multiplicity for the families of pre-registered tests and their Bonferroni lines.
