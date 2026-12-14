#!/usr/bin/env bash
# Pre-registered Round-2 Legal UNFAIR-ToS Runner (PROTOCOL_R2.md):
#   - R2-1 (20%): 3-arm causal attribution (Flat vs RebalFlat vs Tree) across 5 subsets (s0..s4)
#                 + 3-seed variance separation on fixed s0 (seeds 42, 142, 242).
#   - R2-2 (100%): Complete 3 seeds (seed43, seed44) for Flat & Tree3 + RebalFlat on seed42.
#
# Usage:
#   MODE=r2_delta   bash recipes/unfair_tos_saul7b/run_r2_legal.sh   # Runs ONLY new R2 arms (assuming v4 s0/s1/s2 & 100_seed42 exist)
#   MODE=r2_all     bash recipes/unfair_tos_saul7b/run_r2_legal.sh   # Full from-scratch reproduction of all 20% (5 subsets x 3 arms + s0 seeds) & 100% (3 seeds + rebal)
set -e

PYTHON="${PYTHON:-python3}"
MODEL_DIR="${MODEL_DIR:-Equall/Saul-7B-Instruct-v1}"
DATA_DIR="${DATA_DIR:-data/unfair_tos_r2}"
OUT_ROOT="${OUT_ROOT:-runs/unfair_tos_r2}"
PRED_ROOT="${PRED_ROOT:-preds/unfair_tos_r2}"
RES_ROOT="${RES_ROOT:-results/unfair_tos_r2}"
MODE="${MODE:-r2_all}"
CLEAN_ADAPTERS="${CLEAN_ADAPTERS:-0}"
DIR="$(cd "$(dirname "$0")" && pwd)"

mkdir -p "$OUT_ROOT" "$PRED_ROOT" "$RES_ROOT"

run_arm() {
  local arm="$1"        # flat | rebal | skip
  local tag="$2"        # e.g. 20_s0, 20_s0_sd142, 100_seed43
  local s1_data="$3"
  local s2_data="$4"
  local s1="$5"
  local s2="$6"
  local seed="$7"
  local do_gate="$8"    # 1 for skip/tree, 0 for flat/rebal

  if [ -f "$PRED_ROOT/${arm}${tag}-test.jsonl" ]; then
    echo "=== [${arm}${tag}] Already completed, skipping ==="
    return
  fi

  echo "=== [${arm}${tag}] Stage 1 ($s1 steps, LR=1e-4, seed=$seed) ==="
  MODEL_DIR="$MODEL_DIR" DATA_PATH="$s1_data" OUT_DIR="$OUT_ROOT/${arm}${tag}_s1" \
    MAX_STEPS="$s1" LR=1e-4 SEED="$seed" "$PYTHON" "$DIR/train_lora.py"

  if [ "$do_gate" = "1" ]; then
    echo "=== [${arm}${tag}] Validation-Only Stage-1 Gate Check ==="
    MODEL_DIR="$MODEL_DIR" ADAPTER="$OUT_ROOT/${arm}${tag}_s1/final" \
      EVAL_PAIRS="$DATA_DIR/tree-val.jsonl:$PRED_ROOT/tree${tag}-val.jsonl" \
      "$PYTHON" "$DIR/eval_logits.py"
    "$PYTHON" "$DIR/score_lexglue.py" gate --val "$PRED_ROOT/tree${tag}-val.jsonl" \
      --min_rec 0.80 --min_f1 0.70 --json_out "$RES_ROOT/gate_${tag}.json"
  fi

  echo "=== [${arm}${tag}] Stage 2 ($s2 steps, LR=5e-5, INIT=s1/final) ==="
  MODEL_DIR="$MODEL_DIR" INIT="$OUT_ROOT/${arm}${tag}_s1/final" DATA_PATH="$s2_data" \
    OUT_DIR="$OUT_ROOT/${arm}${tag}_s2" MAX_STEPS="$s2" LR=5e-5 SEED="$((seed + 1000))" \
    "$PYTHON" "$DIR/train_lora.py"

  MODEL_DIR="$MODEL_DIR" ADAPTER="$OUT_ROOT/${arm}${tag}_s2/final" \
    EVAL_PAIRS="$DATA_DIR/flat-val.jsonl:$PRED_ROOT/${arm}${tag}-val.jsonl,$DATA_DIR/flat-test.jsonl:$PRED_ROOT/${arm}${tag}-test.jsonl" \
    "$PYTHON" "$DIR/eval_logits.py"

  "$PYTHON" "$DIR/score_lexglue.py" flat \
    --val "$PRED_ROOT/${arm}${tag}-val.jsonl" --test "$PRED_ROOT/${arm}${tag}-test.jsonl" \
    --label "${arm}${tag} ($((s1+s2)) steps)" --json_out "$RES_ROOT/${arm}${tag}.json"

  if [ "$CLEAN_ADAPTERS" = "1" ]; then
    rm -rf "$OUT_ROOT/${arm}${tag}_s1" "$OUT_ROOT/${arm}${tag}_s2"
  fi
}

# --- R2-1A: RebalFlat on existing subsets s0, s1, s2 (seeds 42, 43, 44) ---
if [ "$MODE" = "r2_all" ]; then
  run_arm "flat"  "20_s0" "$DATA_DIR/flat20_s0-train.jsonl"      "$DATA_DIR/flat20_s0-train.jsonl" 72 76 42 0
  run_arm "skip"  "20_s0" "$DATA_DIR/tree20_s0-train.jsonl"      "$DATA_DIR/flat20_s0-train.jsonl" 72 76 42 1
  run_arm "flat"  "20_s1" "$DATA_DIR/flat20_s1-train.jsonl"      "$DATA_DIR/flat20_s1-train.jsonl" 72 76 43 0
  run_arm "skip"  "20_s1" "$DATA_DIR/tree20_s1-train.jsonl"      "$DATA_DIR/flat20_s1-train.jsonl" 72 76 43 1
  run_arm "flat"  "20_s2" "$DATA_DIR/flat20_s2-train.jsonl"      "$DATA_DIR/flat20_s2-train.jsonl" 72 76 44 0
  run_arm "skip"  "20_s2" "$DATA_DIR/tree20_s2-train.jsonl"      "$DATA_DIR/flat20_s2-train.jsonl" 72 76 44 1
fi
run_arm "rebal" "20_s0" "$DATA_DIR/rebalflat20_s0-train.jsonl" "$DATA_DIR/flat20_s0-train.jsonl" 72 76 42 0
run_arm "rebal" "20_s1" "$DATA_DIR/rebalflat20_s1-train.jsonl" "$DATA_DIR/flat20_s1-train.jsonl" 72 76 43 0
run_arm "rebal" "20_s2" "$DATA_DIR/rebalflat20_s2-train.jsonl" "$DATA_DIR/flat20_s2-train.jsonl" 72 76 44 0

# --- R2-1B: All 3 arms on new subsets s3 (seed45) & s4 (seed46) ---
for pair in "s3:45" "s4:46"; do
  sub="${pair%%:*}"; sd="${pair##*:}"
  run_arm "flat"  "20_${sub}" "$DATA_DIR/flat20_${sub}-train.jsonl"      "$DATA_DIR/flat20_${sub}-train.jsonl" 72 76 "$sd" 0
  run_arm "rebal" "20_${sub}" "$DATA_DIR/rebalflat20_${sub}-train.jsonl" "$DATA_DIR/flat20_${sub}-train.jsonl" 72 76 "$sd" 0
  run_arm "skip"  "20_${sub}" "$DATA_DIR/tree20_${sub}-train.jsonl"      "$DATA_DIR/flat20_${sub}-train.jsonl" 72 76 "$sd" 1
done

# --- R2-1C: Seed-variance separation on fixed s0 (seeds 142, 242) ---
for sd in 142 242; do
  run_arm "flat"  "20_s0_sd${sd}" "$DATA_DIR/flat20_s0-train.jsonl"      "$DATA_DIR/flat20_s0-train.jsonl" 72 76 "$sd" 0
  run_arm "rebal" "20_s0_sd${sd}" "$DATA_DIR/rebalflat20_s0-train.jsonl" "$DATA_DIR/flat20_s0-train.jsonl" 72 76 "$sd" 0
  run_arm "skip"  "20_s0_sd${sd}" "$DATA_DIR/tree20_s0-train.jsonl"      "$DATA_DIR/flat20_s0-train.jsonl" 72 76 "$sd" 1
done

# --- R2-2: Legal 100% full-data 3-seed completion + RebalFlat(seed42) ---
if [ "$MODE" = "r2_all" ]; then
  run_arm "flat"  "100_seed42" "$DATA_DIR/flat100-train.jsonl"      "$DATA_DIR/flat100-train.jsonl" 280 370 42 0
  run_arm "skip"  "100_seed42" "$DATA_DIR/tree100-train.jsonl"      "$DATA_DIR/flat100-train.jsonl" 280 370 42 1
fi
run_arm "rebal" "100_seed42" "$DATA_DIR/rebalflat100-train.jsonl" "$DATA_DIR/flat100-train.jsonl" 280 370 42 0
for sd in 43 44; do
  run_arm "flat" "100_seed${sd}" "$DATA_DIR/flat100-train.jsonl" "$DATA_DIR/flat100-train.jsonl" 280 370 "$sd" 0
  run_arm "skip" "100_seed${sd}" "$DATA_DIR/tree100-train.jsonl" "$DATA_DIR/flat100-train.jsonl" 280 370 "$sd" 1
done

echo "LEGAL_R2_ALL_DONE (MODE=$MODE)"
