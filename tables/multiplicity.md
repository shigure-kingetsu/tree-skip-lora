### Multiple-comparison overview for the pre-registered run-level tests

| Family of tests | tests | Bonferroni line (0.05 / tests) | run-level p-values | tests below the line |
|:---|---:|---:|---:|---:|
| R2-1 legal 20%: Tree vs RebalFlat on the 2 primary metrics (the verdict rule) | 2 | 0.0250 | 0.0165, 0.1416 | 1 |
| R2-1 legal 20%: 3 pairwise comparisons x 2 primary metrics | 6 | 0.0083 | 0.0062, 0.3264, 0.0165, 0.1416, 0.3803, 1.0000 | 1 |
| R2-2 legal 100%: Tree3 vs Flat on the 2 primary metrics | 2 | 0.0250 | 0.5506, 0.9623 | 0 |
| R2-3 CLINC150 closed: 2 comparisons vs Flat x 2 primary metrics | 4 | 0.0125 | 0.0664, 0.2878, 0.9237, 0.5800 | 0 |
| All Round-2 primary run-level tests together | 12 | 0.0042 | (the 12 p-values above) | 0 |

- Wording rule used in all documents: a result is called statistically significant only if its run-level p-value is below the Bonferroni line of its family in this table; raw p-values are always shown next to the line.
- The protocol fixed the primary metrics, the comparisons and the verdict rules, and asked for Bonferroni lines next to the raw p-values. It did not say how to group the tests into families: the grouping by experiment used here was chosen at analysis time, which is why the line for all twelve tests together is shown as well.
- Secondary-metric tables carry their own test counts and Bonferroni lines in their notes.
