### Legal: Stage-1 training rows and share of rows built from unfair clauses (%)

| Setting | clauses | fair | unfair | Flat rows | Flat unfair share | Tree rows | Tree unfair share | RebalFlat rows | RebalFlat unfair share |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20% s0 | 1108 | 980 | 128 | 1228 | 20.2 | 1126 | 62.6 | 1126 | 62.6 |
| 20% s1 | 1107 | 980 | 127 | 1228 | 20.2 | 1126 | 62.5 | 1126 | 62.5 |
| 20% s2 | 1106 | 980 | 126 | 1228 | 20.2 | 1126 | 62.6 | 1126 | 62.6 |
| 20% s3 | 1104 | 980 | 124 | 1228 | 20.2 | 1126 | 62.4 | 1126 | 62.4 |
| 20% s4 | 1098 | 980 | 118 | 1228 | 20.2 | 1126 | 61.6 | 1126 | 61.6 |
| 100% | 5532 |  |  | 5954 | 17.7 | 4535 | 62.8 | 4535 | 62.8 |

- Row counts and shares are read from artifacts/rework_r2/legal/data/r2_data_manifest.json, written by the dataset builder.
- RebalFlat Stage 1 re-expresses every Tree Stage-1 row as a flat 9-way row for the same clause, so clause multiplicity and unfair share are identical to Tree by construction. Stage 2 is the same flat file for all three arms.
- Pairwise overlap of the five 20% subsets, in clauses: s0&s1 198, s0&s2 230, s0&s3 208, s0&s4 213, s1&s2 212, s1&s3 214, s1&s4 216, s2&s3 225, s2&s4 224, s3&s4 234.
- The Round-2 dataset build reproduced the v4 data files: 15 of the 15 files listed in both data manifests have identical SHA-256.
