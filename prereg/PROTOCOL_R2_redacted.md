# Pre-Registered Round-2 Experimental Protocol (`PROTOCOL_R2.md`)

- **Date**: 2026-12-11 (stamped via dual RFC 3161 TSAs BEFORE launching any Round-2 GPU run)
- **Preceding Baseline**: `tree-skip-lora-v4-archive-20261211.tar.gz` (SHA-256: `7e55ed3e55836dd427b7258b80a541bebf2dc5bf267147f799f2e371abc70efa`)
- **Hard Rules**:
  1. Zero modification or deletion of any existing v4 predictions, results, logs, or `dec15` files under `<RESULTS_DIR>/`. All new Round-2 outputs are written exclusively to `<RESULTS_DIR>/rework_r2/`.
  2. Every run executed under this protocol will be reported in full (including null, negative, or failed runs).
  3. Zero checkpoint picking: every arm evaluates ONLY its Stage-2 `final` checkpoint. All probability thresholds are tuned strictly on `validation`.
  4. All primary inference across runs uses run-level paired tests (`paired t-test` / per-run exact deltas); item-level 10,000-resample paired bootstrap is reported alongside and explicitly labeled as test-set sampling uncertainty for the evaluated runs.
  5. Any post-hoc deviation from this protocol will be explicitly logged with what changed, why, and which results were observed prior to the change.

---

## Experiment R2-3 (Runs First — Uses Existing Local `Qwen3.5-4B`): Closed-Set `CLINC150` Reproducibility, Stage-1 Gate, & OOS `6.25%` Ratio Control

### 1. Research Questions
- **Q3a (Reproducibility & Gate)**: Does publishing the recovered closed-set hyperparameters (`MICRO=4, ACCUM=8, MAX_LEN=768, BATCH=32, LR=2e-4 -> 8e-5, 120+120=240 steps`) in a standalone `run_closed.sh` reproduce our v4 closed-set `s0` results within the existing 3-subset band, and what are the exact Stage-1 validation gate accuracies (`L1` 11-way, `L1 OOS F1`, `L2` 15-way) under these exact settings?
- **Q3b (OOS Prior-Ratio Attribution)**: In v4 closed-set `CLINC150`, `Tree->Skip` had `3.23%` OOS rows in Stage 1 (`50 / 1,550`) vs `6.25%` in `Flat->Flat` (`50 / 800`), producing `+0.50pp` In-Scope Acc but `-3.56pp` OOS Recall and `-0.24pp` All Acc. Does matching the Stage-1 Tree OOS ratio to exactly `6.25%` (`100 / 1,600` rows by duplicating the 50 L1 OOS rows 2x, keeping all other rows/hyperparameters/seeds identical) eliminate the OOS Recall drop and turn overall All Accuracy positive?

### 2. Data & Arms (All 3 Fixed Subsets `s0, s1, s2`, Seeds `42, 43, 44`)
- Fixed subsets: `subsets/clinc150_5shot_{s0,s1,s2}.json` (in-scope 750 rows strictly disjoint across `s0/s1/s2`; OOS 50 rows sampled independently per subset from the 100-row OOS train pool).
- **Arm A (`Flat->Flat`)**: Existing v4 predictions (`clinc_closed/preds/flat5_{s0,s1,s2}-test.jsonl`), PLUS fresh reproduction run of `s0` via published `run_closed.sh` in `rework_r2/clinc_closed_repro/`.
- **Arm B (`Tree->Skip`, `3.23%` OOS)**: Existing v4 predictions (`clinc_closed/preds/skip5_{s0,s1,s2}-test.jsonl`), PLUS fresh reproduction + Stage-1 validation gate run of `s0` via `run_closed.sh`.
- **Arm C (`TreeOOS625->Skip`, `6.25%` OOS, NEW)**: Exact same 750 L1 in-scope + 750 L2 in-scope rows as Arm B, with the 50 L1 OOS rows duplicated 2x (`100` L1 OOS rows, total `1,600` rows, exact `6.25%` OOS share). Runs Stage 1 (`120` steps, `LR=2e-4`) + Validation Gate on `tree-val.jsonl` -> Stage 2 (`120` steps, `LR=8e-5`, `INIT=s1/final`) on identical `flat5_{s}-train.jsonl` across all 3 subsets (`s0, s1, s2`).

### 3. Pre-Registered Primary Metrics, Tests & Verdict Criteria
- **Primary Metrics**: (1) **All Accuracy (`n=5,500`)**; (2) **OOS F1 (`n=1,000` OOS)**. Secondary: In-Scope Accuracy (`n=4,500`), OOS Recall/Precision, Cross-Domain Error Rate.
- **Tests**: Per-subset deltas (`s0, s1, s2`) + run-level two-sided paired $t$-test ($n=3$) + 10,000-resample item-level paired bootstrap + per-subset exact McNemar test.
- **Verdict Rules**:
  - **Repro Pass**: Fresh `s0` `Flat->Flat` and `Tree->Skip` AllAcc and InScopeAcc fall within the observed 3-subset v4 range (`[90.58%, 91.53%]` / `[93.60%, 94.73%]` for Flat; `[89.85%, 91.58%]` / `[94.18%, 95.33%]` for Tree). If not, rerun all 3 subsets with the published script and supersede v4.
  - **OOS Ratio Attribution**: If `TreeOOS625->Skip` reduces the OOS Recall gap vs `Flat->Flat` to within `[-1.0pp, +∞)` across 3/3 subsets AND achieves positive `All Acc` delta on 3/3 subsets with run-level paired $t$-test $p < 0.05$, then OOS dilution caused the negative trade-off and closed-set Tree-Skip helps overall; otherwise report that Tree-Skip does not outperform equal-budget Flat on overall CLINC150 accuracy.
- **Estimated GPU Time**: ~3.7 hours on RTX 3090 (`~$0.70`).

---

## Experiment R2-1: Legal `UNFAIR-ToS` 20% 3-Arm Attribution (`Flat` vs `RebalFlat` vs `Tree`) + 5 Subsets (`s0..s4`) + Seed-Variance Separation (`s0` × 3 Seeds)

### 1. Research Questions
- **Q1a (Tree Structure vs Class Rebalancing)**: In v4 Legal 20%, `Tree` Stage 1 contained ~60% unfair-clause rows (via 1:3 binary L1 gates + hard negatives + L2 rows) vs `20.2%` in `Flat`. Does `Tree->Skip` beat a **Rebalanced-Flat (`RebalFlat->Flat`)** control that has the **exact same clause multiplicity and unfair-clause ratio** in Stage 1, differing ONLY in using 9-way flat prompts instead of L1/L2 tree prompts?
- **Q1b (Data vs Seed Replication)**: Does the effect hold across **5 fixed subsets (`s0..s4`, $n=5$)** and across **3 independent training seeds (`42, 142, 242`) on a single fixed subset (`s0`)**?

### 2. Exact Construction of `RebalFlat->Flat` & New Subsets `s3, s4`
- **New Subsets (`s3`, `s4`)**: Generated deterministically using the exact stratified 20% sampler (`random.Random(303)` for `s3`, `random.Random(404)` for `s4`, sampling `980` fair + `round(0.20 * count)` per unfair class) and saved to `subsets/unfair_tos_20pct_s3_seed303.json` and `subsets/unfair_tos_20pct_s4_seed404.json` prior to training.
- **Exact Clause-Matched `RebalFlat` Stage-1 Construction (`rebalflat20_{tag}-train.jsonl`)**:
  - Iterate row-by-row over `tree20_{tag}-train.jsonl` (`1,126` rows).
  - For each row with source `clause = by_id[row["id"]]`:
    - Emit a 9-way flat prompt `make_flat_prompt(clause["text"])`.
    - Target letter rule (fixed a priori):
      - Fair clause (`labels == []`): `answer = "A"`, `valid_answers = ["A"]`.
      - Single-label unfair clause (`len(labels) == 1`): `answer = LETTERS9[labels[0] + 1]`, `valid_answers = [answer]`.
      - Multi-label unfair clause (`len(labels) > 1`):
        - If the source tree row is an `L2_*` row targeting group-local class `cid`: `answer = LETTERS9[cid + 1]`.
        - If the source tree row is an `L1_*` row (positive or hard negative): cycle deterministically over `sorted(clause["labels"])` using `occ_count[clause_id] % len(labels)` so all gold labels are equally represented. `valid_answers = [LETTERS9[c + 1] for c in clause["labels"]]`.
  - Shuffle deterministically with independent `random.Random(seed)`.
  - Guarantees: exact same `1,126` rows, exact same per-clause frequency, exact same ~60% unfair-clause proportion, exact same `72` Stage-1 steps (`LR=1e-4`), and identical `76` Stage-2 steps (`LR=5e-5`, `INIT=s1/final`) on `flat20_{tag}-train.jsonl` (`148` total steps, `final` checkpoint only).
- **Runs**:
  - Existing untouched v4 runs: `Flat` & `Tree` on `s0(seed42)`, `s1(seed43)`, `s2(seed44)`.
  - New R2 runs:
    - `RebalFlat->Flat` on `s0(seed42)`, `s1(seed43)`, `s2(seed44)` (3 arms).
    - All 3 arms (`Flat`, `RebalFlat`, `Tree`) on `s3(seed45)` and `s4(seed46)` (6 arms).
    - Seed-variance block on fixed `s0`: all 3 arms (`Flat`, `RebalFlat`, `Tree`) at `seed=142` and `seed=242` (6 arms).

### 3. Pre-Registered Primary Metrics, Tests & Verdict Criteria
- **Primary Metrics**: (1) **Macro PR-AUC** (tie-safe step AP over 8 unfair classes); (2) **Unfair Recall at Flat's Matched Clean Specificity** (evaluating each arm's clause-level unfair detection score `1 - p(Fair)` at the exact clean specificity attained by `Flat->Flat` under Global Val-T). Secondary: Global Val-T UnfairRec, Global Val-T 8-cls Micro-F1, Argmax 8-cls, PerCls 8-cls, Official 9-cls, CleanSpec.
- **Tests**: Run-level two-sided paired $t$-test across $n=5$ subsets (`s0..s4`) + separate $n=3$ seed-level summary on fixed `s0` + 10,000-resample item-level paired bootstrap + per-subset exact McNemar test. Multiple comparisons disclosed explicitly (Bonferroni threshold noted alongside raw $p$).
- **Verdict Rules**:
  - **Supports Tree Structure**: `Tree->Skip` beats `RebalFlat->Flat` on $\ge 4/5$ subsets AND run-level paired $t$-test $p < 0.05$ on at least one primary metric (with Macro PR-AUC mean gain $\ge +1.0$pp).
  - **Supports Class Rebalancing Only**: Both `Tree->Skip` and `RebalFlat->Flat` beat `Flat->Flat` on $\ge 4/5$ subsets (run-level $p < 0.05$ vs `Flat`), while `Tree->Skip` vs `RebalFlat->Flat` is non-significant (`p >= 0.05`) or `< 1.0`pp.
  - **Null / Noise**: Neither `Tree->Skip` nor `RebalFlat->Flat` reliably beats `Flat->Flat` across 5 subsets (run-level $p \ge 0.05$).
- **Estimated GPU Time**: ~7.5 hours on RTX 3090 (`~$1.43`).

---

## Experiment R2-2: Legal `UNFAIR-ToS` 100% Full-Data 3-Seed Completion (`seed43`, `seed44`) + `RebalFlat` (`seed42`)

### 1. Research Questions
- Complete the 3-seed mirrored protocol (`seed42, 43, 44`, `280+370 = 650` steps, `LR=1e-4 -> 5e-5`, `final` checkpoint only) for `Flat->Flat` vs `Tree3->Skip` on 100% `UNFAIR-ToS` (5,532 clauses), plus `RebalFlat->Flat` on `100_seed42` (constructed identically from `tree100-train.jsonl`'s 4,535 rows) to verify whether 100% hard-F1 degradation is driven by Stage-1 rebalancing or tree format.
- `Tree4` (K3 split) is NOT expanded to 3 seeds and is explicitly downgraded in all docs to a single-seed (`seed42`) diagnostic observation.

### 2. Pre-Registered Primary Metrics, Tests & Verdict Criteria
- **Primary Metrics**: (1) **Macro PR-AUC**; (2) **Global Val-T 8-cls Micro-F1**. Secondary: Test Top-1, Argmax 8-cls, PerCls 8-cls, Official 9-cls, UnfairRec, CleanSpec.
- **Tests**: Per-seed deltas (`42, 43, 44`) + run-level two-sided paired $t$-test ($n=3$) + 10,000-resample item-level paired bootstrap.
- **Verdict Rule**: `Tree3->Skip` beats `Flat->Flat` on 100% only if 3/3 seeds are positive and run-level $p < 0.05$; otherwise report null or negative honestly.
- **Estimated GPU Time**: ~8.8 hours on RTX 3090 (`~$1.67`).

---

## Non-Retrained Items (Explicit Pre-Registered Scope Decisions)
1. **Chinese 3-Level Production Study**: Because the 45 real-error test rows were evaluated across 117 prior development runs and intermediate Flat adapters were already cleaned (`CLEAN_ADAPTERS=1`), we do NOT spend GPU hours re-training on a reused test set. Per user default (Section 8 #1/#6), Chinese is reported strictly as a **candid production case study** containing all audited facts (full matched-specificity curve 99%–90%, exact McNemar $p=0.375$ matched / $p=0.031$ raw detect / $p=0.125$ raw loc, all 6 Tree checkpoints, tie-safe PR-AUC `71.14/67.17` vs `73.39/69.83`, exact Stage-2 row breakdown `9,517 + 3,200 + 800 + 430`, `real_pool` 1,798 rows, 8 verbatim `hard_clean` overlaps, and 117-eval reuse history).
2. **Gate-Threshold Causal Claim (`>= 85%`)**: Dropped completely rather than running a gate-dose sweep, since Legal 20% already showed positive results despite 5/9 L1 gates failing `F1 >= 70%`. All gate checks are reported factually with their exact metric and pass/fail status.

---

## Total Estimated GPU Budget
- R2-3 (`CLINC150` Closed Repro + Gate + OOS `6.25%` Control): **~3.7 GPU hrs** (`~$0.70`)
- R2-1 (`Legal 20%` `RebalFlat` + `s3/s4` + `s0` 3-seed): **~7.5 GPU hrs** (`~$1.43`)
- R2-2 (`Legal 100%` `seed43/44` + `seed42 RebalFlat`): **~8.8 GPU hrs** (`~$1.67`)
- **Total**: **~20.0 GPU hours** on 1× RTX 3090 (`~$3.80`).
