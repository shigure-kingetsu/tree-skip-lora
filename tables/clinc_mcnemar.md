### CLINC150: exact McNemar tests per run (correct-only counts A-only : B-only) and decision-boundary counts

| Setting | A vs B | Subset | all rows | exact p | in-scope rows | exact p | OOS rows | exact p | in-scope sent to OOS, A / B | OOS sent to an intent, A / B |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| closed R2 | Tree vs Flat | s0 | 159:100 | 0.0003 | 112:47 | <0.0001 | 47:53 | 0.6173 | 29 / 55 | 221 / 217 |
| closed R2 | Tree vs Flat | s1 | 137:113 | 0.1456 | 84:60 | 0.0549 | 53:53 | 1.0000 | 42 / 38 | 201 / 196 |
| closed R2 | Tree vs Flat | s2 | 140:107 | 0.0415 | 84:72 | 0.3785 | 56:35 | 0.0354 | 22 / 29 | 252 / 265 |
| closed R2 | TreeOOS625 vs Flat | s0 | 169:97 | <0.0001 | 111:53 | <0.0001 | 58:44 | 0.1978 | 31 / 55 | 203 / 217 |
| closed R2 | TreeOOS625 vs Flat | s1 | 122:219 | <0.0001 | 98:83 | 0.2980 | 24:136 | <0.0001 | 10 / 38 | 301 / 196 |
| closed R2 | TreeOOS625 vs Flat | s2 | 136:127 | 0.6219 | 87:62 | 0.0489 | 49:65 | 0.1598 | 19 / 29 | 286 / 265 |
| closed v4 (archived) | Tree vs Flat | s0 | 123:120 | 0.8979 | 93:41 | <0.0001 | 30:79 | <0.0001 | 20 / 51 | 249 / 191 |
| closed v4 (archived) | Tree vs Flat | s1 | 136:138 | 0.9518 | 99:58 | 0.0013 | 37:80 | <0.0001 | 37 / 49 | 237 / 192 |
| closed v4 (archived) | Tree vs Flat | s2 | 106:146 | 0.0139 | 62:87 | 0.0489 | 44:59 | 0.1674 | 21 / 21 | 285 / 261 |
| open v4 | Tree vs Flat | s0 | 189:291 | <0.0001 | 141:179 | 0.0384 | 48:112 | <0.0001 | 17 / 57 | 77 / 71 |
| open v4 | Tree vs Flat | s1 | 183:306 | <0.0001 | 116:186 | <0.0001 | 67:120 | 0.0001 | 18 / 20 | 64 / 70 |
| open v4 | Tree vs Flat | s2 | 143:383 | <0.0001 | 110:169 | 0.0005 | 33:214 | <0.0001 | 20 / 78 | 76 / 56 |

- A-only : B-only = test utterances that only arm A / only arm B classifies correctly.
- The last two columns show where the in-scope/OOS decision boundary sits: a boundary shift moves the two counts in opposite directions.
- Per-run tests are descriptive and uncorrected.
