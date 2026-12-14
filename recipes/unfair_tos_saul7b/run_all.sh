#!/usr/bin/env bash
# Strictly controlled, mirrored-schedule, resumable reproduction script for LexGLUE UNFAIR-ToS.
# Every pair (Flat->Flat vs Tree->Skip) uses IDENTICAL total optimizer steps (0 empty steps),
# IDENTICAL two-stage LR restart schedule (Stage 1: 1e-4->0; Stage 2: 5e-5->0),
# IDENTICAL Stage-2 training data (zero replay confound), and ONLY the final checkpoint (zero checkpoint picking).
#
# Usage:
#   MODE=20pct  bash recipes/unfair_tos_saul7b/run_all.sh   # Module A (~3.0h on RTX 3090)
#   MODE=100pct bash recipes/unfair_tos_saul7b/run_all.sh   # Module B (~10.7h on RTX 3090)
#   MODE=all    bash recipes/unfair_tos_saul7b/run_all.sh   # Both A + B (~13.7h)
set -e

PYTHON="${PYTHON:-python3}"
MODEL_DIR="${MODEL_DIR:-Equall/Saul-7B-Instruct-v1}"
DATA_DIR="${DATA_DIR:-data/unfair_tos}"
OUT_ROOT="${OUT_ROOT:-runs/unfair_tos_rework}"
PRED_ROOT="${PRED_ROOT:-preds/unfair_tos_rework}"
RES_ROOT="${RES_ROOT:-results/unfair_tos_rework}"
MODE="${MODE:-all}"
CLEAN_ADAPTERS="${CLEAN_ADAPTERS:-0}"
DIR="$(cd "$(dirname "$0")" && pwd)"

mkdir -p "$OUT_ROOT" "$PRED_ROOT" "$RES_ROOT"

# 0. Zero-shot baseline (resumable)
if [ ! -f "$PRED_ROOT/zeroshot-test.jsonl" ]; then
  echo "=== 0. Zero-Shot Baseline ==="
  MODEL_DIR="$MODEL_DIR" EVAL_PAIRS="$DATA_DIR/flat-val.jsonl:$PRED_ROOT/zeroshot-val.jsonl,$DATA_DIR/flat-test.jsonl:$PRED_ROOT/zeroshot-test.jsonl" \
    "$PYTHON" "$DIR/eval_logits.py"
fi

run_mirrored_pair() {
  local tag="$1"
  local flat_data="$2"
  local tree_data="$3"
  local s1="$4"
  local s2="$5"
  local seed="$6"

  # --- Arm 1: Flat -> Flat (mirrored S1 + S2 steps & LR restart) ---
  if [ ! -f "$PRED_ROOT/flat${tag}-test.jsonl" ]; then
    echo "=== [Flat->Flat $tag] Stage 1 ($s1 steps, LR=1e-4, seed=$seed) ==="
    MODEL_DIR="$MODEL_DIR" DATA_PATH="$flat_data" OUT_DIR="$OUT_ROOT/flat${tag}_s1" MAX_STEPS="$s1" LR=1e-4 SEED="$seed" "$PYTHON" "$DIR/train_lora.py"
    echo "=== [Flat->Flat $tag] Stage 2 ($s2 steps, LR=5e-5, INIT=s1/final) ==="
    MODEL_DIR="$MODEL_DIR" INIT="$OUT_ROOT/flat${tag}_s1/final" DATA_PATH="$flat_data" OUT_DIR="$OUT_ROOT/flat${tag}_s2" MAX_STEPS="$s2" LR=5e-5 SEED="$((seed + 1000))" "$PYTHON" "$DIR/train_lora.py"
    MODEL_DIR="$MODEL_DIR" ADAPTER="$OUT_ROOT/flat${tag}_s2/final" \
      EVAL_PAIRS="$DATA_DIR/flat-val.jsonl:$PRED_ROOT/flat${tag}-val.jsonl,$DATA_DIR/flat-test.jsonl:$PRED_ROOT/flat${tag}-test.jsonl" \
      "$PYTHON" "$DIR/eval_logits.py"
    "$PYTHON" "$DIR/score_lexglue.py" flat --val "$PRED_ROOT/flat${tag}-val.jsonl" --test "$PRED_ROOT/flat${tag}-test.jsonl" --label "Flat->Flat $tag ($((s1+s2)) steps)" --json_out "$RES_ROOT/flat${tag}.json"
    if [ "$CLEAN_ADAPTERS" = "1" ]; then
      rm -rf "$OUT_ROOT/flat${tag}_s1" "$OUT_ROOT/flat${tag}_s2"
    fi
  else
    echo "=== [Flat->Flat $tag] Already completed, skipping ==="
  fi

  # --- Arm 2: Tree -> Skip (mirrored S1 + S2 steps & LR restart, identical Stage-2 flat_data) ---
  if [ ! -f "$PRED_ROOT/skip${tag}-test.jsonl" ]; then
    echo "=== [Tree->Skip $tag] Stage 1 Tree ($s1 steps, LR=1e-4, seed=$seed) ==="
    MODEL_DIR="$MODEL_DIR" DATA_PATH="$tree_data" OUT_DIR="$OUT_ROOT/tree${tag}_s1" MAX_STEPS="$s1" LR=1e-4 SEED="$seed" "$PYTHON" "$DIR/train_lora.py"
    echo "=== [Tree->Skip $tag] Validation-Only Stage-1 Gate Check ==="
    MODEL_DIR="$MODEL_DIR" ADAPTER="$OUT_ROOT/tree${tag}_s1/final" \
      EVAL_PAIRS="$DATA_DIR/tree-val.jsonl:$PRED_ROOT/tree${tag}-val.jsonl" \
      "$PYTHON" "$DIR/eval_logits.py"
    "$PYTHON" "$DIR/score_lexglue.py" gate --val "$PRED_ROOT/tree${tag}-val.jsonl" --min_rec 0.80 --min_f1 0.70 --json_out "$RES_ROOT/gate_${tag}.json"

    echo "=== [Tree->Skip $tag] Stage 2 Skip ($s2 steps, LR=5e-5, INIT=tree_s1/final) ==="
    MODEL_DIR="$MODEL_DIR" INIT="$OUT_ROOT/tree${tag}_s1/final" DATA_PATH="$flat_data" OUT_DIR="$OUT_ROOT/skip${tag}_s2" MAX_STEPS="$s2" LR=5e-5 SEED="$((seed + 1000))" "$PYTHON" "$DIR/train_lora.py"
    MODEL_DIR="$MODEL_DIR" ADAPTER="$OUT_ROOT/skip${tag}_s2/final" \
      EVAL_PAIRS="$DATA_DIR/flat-val.jsonl:$PRED_ROOT/skip${tag}-val.jsonl,$DATA_DIR/flat-test.jsonl:$PRED_ROOT/skip${tag}-test.jsonl" \
      "$PYTHON" "$DIR/eval_logits.py"
    "$PYTHON" "$DIR/score_lexglue.py" flat --val "$PRED_ROOT/skip${tag}-val.jsonl" --test "$PRED_ROOT/skip${tag}-test.jsonl" --label "Tree->Skip $tag ($((s1+s2)) steps)" --json_out "$RES_ROOT/skip${tag}.json"
    if [ "$CLEAN_ADAPTERS" = "1" ]; then
      rm -rf "$OUT_ROOT/tree${tag}_s1" "$OUT_ROOT/skip${tag}_s2"
    fi
  else
    echo "=== [Tree->Skip $tag] Already completed, skipping ==="
  fi
}

if [ "$MODE" = "20pct" ] || [ "$MODE" = "all" ]; then
  run_mirrored_pair "20_s0" "$DATA_DIR/flat20_s0-train.jsonl" "$DATA_DIR/tree20_s0-train.jsonl" 72 76 42
  run_mirrored_pair "20_s1" "$DATA_DIR/flat20_s1-train.jsonl" "$DATA_DIR/tree20_s1-train.jsonl" 72 76 43
  run_mirrored_pair "20_s2" "$DATA_DIR/flat20_s2-train.jsonl" "$DATA_DIR/tree20_s2-train.jsonl" 72 76 44
fi

if [ "$MODE" = "100pct" ] || [ "$MODE" = "all" ]; then
  run_mirrored_pair "100_seed42" "$DATA_DIR/flat100-train.jsonl" "$DATA_DIR/tree100-train.jsonl" 280 370 42
  run_mirrored_pair "100_seed43" "$DATA_DIR/flat100-train.jsonl" "$DATA_DIR/tree100-train.jsonl" 280 370 43
  run_mirrored_pair "100_seed44" "$DATA_DIR/flat100-train.jsonl" "$DATA_DIR/tree100-train.jsonl" 280 370 44
fi

echo "=== Generating Automated Paired Bootstrap Tables ==="
"$PYTHON" "$DIR/make_tables.py" --pred_dir "$PRED_ROOT" --out_dir "$RES_ROOT" --n_boot 10000
echo "REWORK_RUN_COMPLETE (MODE=$MODE)"
