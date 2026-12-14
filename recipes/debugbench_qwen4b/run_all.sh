#!/usr/bin/env bash
# Strictly mirrored closed-set 19-class DebugBench reproduction script on Qwen3.5-4B.
# Identical steps, identical two-stage LR restart (1.5e-4 -> 6e-5), identical Stage-2 flat data,
# zero checkpoint picking (final only), slug-grouped zero-leakage splits.
set -e

PYTHON="${PYTHON:-python3}"
MODEL_DIR="${MODEL_DIR:-Qwen/Qwen3.5-4B}"
DATA_DIR="${DATA_DIR:-data/debugbench}"
OUT_ROOT="${OUT_ROOT:-runs/debugbench}"
PRED_ROOT="${PRED_ROOT:-preds/debugbench}"
RES_ROOT="${RES_ROOT:-results/debugbench}"
MODE="${MODE:-25pct}"
CLEAN_ADAPTERS="${CLEAN_ADAPTERS:-0}"
DIR="$(cd "$(dirname "$0")" && pwd)"

mkdir -p "$OUT_ROOT" "$PRED_ROOT" "$RES_ROOT"

if [ ! -f "$PRED_ROOT/zeroshot-test.jsonl" ]; then
  echo "=== 0. Zero-Shot Baseline ==="
  MODEL_DIR="$MODEL_DIR" EVAL_PAIRS="$DATA_DIR/flat-test.jsonl:$PRED_ROOT/zeroshot-test.jsonl" \
    "$PYTHON" "$DIR/eval_logits.py"
  "$PYTHON" "$DIR/score_debugbench.py" single --pred "$PRED_ROOT/zeroshot-test.jsonl" --label "Zero-Shot Qwen3.5-4B" --json_out "$RES_ROOT/zeroshot.json"
fi

run_pair() {
  local tag="$1"
  local flat_data="$2"
  local tree_data="$3"
  local s1="$4"
  local s2="$5"
  local seed="$6"

  if [ ! -f "$PRED_ROOT/flat${tag}-test.jsonl" ]; then
    echo "=== [Flat->Flat $tag] Stage 1 ($s1 steps, LR=1.5e-4, seed=$seed) ==="
    MODEL_DIR="$MODEL_DIR" DATA_PATH="$flat_data" OUT_DIR="$OUT_ROOT/flat${tag}_s1" MAX_STEPS="$s1" LR=1.5e-4 SEED="$seed" "$PYTHON" "$DIR/train_lora.py"
    echo "=== [Flat->Flat $tag] Stage 2 ($s2 steps, LR=6e-5, INIT=s1/final) ==="
    MODEL_DIR="$MODEL_DIR" INIT="$OUT_ROOT/flat${tag}_s1/final" DATA_PATH="$flat_data" OUT_DIR="$OUT_ROOT/flat${tag}_s2" MAX_STEPS="$s2" LR=6e-5 SEED="$((seed + 1000))" "$PYTHON" "$DIR/train_lora.py"
    MODEL_DIR="$MODEL_DIR" ADAPTER="$OUT_ROOT/flat${tag}_s2/final" \
      EVAL_PAIRS="$DATA_DIR/flat-val.jsonl:$PRED_ROOT/flat${tag}-val.jsonl,$DATA_DIR/flat-test.jsonl:$PRED_ROOT/flat${tag}-test.jsonl" \
      "$PYTHON" "$DIR/eval_logits.py"
    "$PYTHON" "$DIR/score_debugbench.py" single --pred "$PRED_ROOT/flat${tag}-test.jsonl" --label "Flat->Flat $tag ($((s1+s2)) steps)" --json_out "$RES_ROOT/flat${tag}.json"
    if [ "$CLEAN_ADAPTERS" = "1" ]; then
      rm -rf "$OUT_ROOT/flat${tag}_s1" "$OUT_ROOT/flat${tag}_s2"
    fi
  fi

  if [ ! -f "$PRED_ROOT/skip${tag}-test.jsonl" ]; then
    echo "=== [Tree->Skip $tag] Stage 1 Clean 5-Way Tree ($s1 steps, LR=1.5e-4, seed=$seed) ==="
    MODEL_DIR="$MODEL_DIR" DATA_PATH="$tree_data" OUT_DIR="$OUT_ROOT/tree${tag}_s1" MAX_STEPS="$s1" LR=1.5e-4 SEED="$seed" "$PYTHON" "$DIR/train_lora.py"
    echo "=== [Tree->Skip $tag] Validation-Only Stage-1 Gate Check ==="
    MODEL_DIR="$MODEL_DIR" ADAPTER="$OUT_ROOT/tree${tag}_s1/final" \
      EVAL_PAIRS="$DATA_DIR/tree-val.jsonl:$PRED_ROOT/tree${tag}-val.jsonl" \
      "$PYTHON" "$DIR/eval_logits.py"
    "$PYTHON" "$DIR/score_debugbench.py" gate --pred "$PRED_ROOT/tree${tag}-val.jsonl" --json_out "$RES_ROOT/gate_${tag}.json"

    echo "=== [Tree->Skip $tag] Stage 2 Closed-Set Skip ($s2 steps, LR=6e-5, INIT=tree_s1/final) ==="
    MODEL_DIR="$MODEL_DIR" INIT="$OUT_ROOT/tree${tag}_s1/final" DATA_PATH="$flat_data" OUT_DIR="$OUT_ROOT/skip${tag}_s2" MAX_STEPS="$s2" LR=6e-5 SEED="$((seed + 1000))" "$PYTHON" "$DIR/train_lora.py"
    MODEL_DIR="$MODEL_DIR" ADAPTER="$OUT_ROOT/skip${tag}_s2/final" \
      EVAL_PAIRS="$DATA_DIR/flat-val.jsonl:$PRED_ROOT/skip${tag}-val.jsonl,$DATA_DIR/flat-test.jsonl:$PRED_ROOT/skip${tag}-test.jsonl" \
      "$PYTHON" "$DIR/eval_logits.py"
    "$PYTHON" "$DIR/score_debugbench.py" single --pred "$PRED_ROOT/skip${tag}-test.jsonl" --label "Tree->Skip $tag ($((s1+s2)) steps)" --json_out "$RES_ROOT/skip${tag}.json"
    if [ "$CLEAN_ADAPTERS" = "1" ]; then
      rm -rf "$OUT_ROOT/tree${tag}_s1" "$OUT_ROOT/skip${tag}_s2"
    fi
  fi
}

if [ "$MODE" = "25pct" ] || [ "$MODE" = "all" ]; then
  run_pair "25_s0" "$DATA_DIR/flat25_s0-train.jsonl" "$DATA_DIR/tree25_s0-train.jsonl" 60 60 42
  run_pair "25_s1" "$DATA_DIR/flat25_s1-train.jsonl" "$DATA_DIR/tree25_s1-train.jsonl" 60 60 43
  run_pair "25_s2" "$DATA_DIR/flat25_s2-train.jsonl" "$DATA_DIR/tree25_s2-train.jsonl" 60 60 44
fi

if [ "$MODE" = "100pct" ] || [ "$MODE" = "all" ]; then
  run_pair "100_seed42" "$DATA_DIR/flat100-train.jsonl" "$DATA_DIR/tree100-train.jsonl" 180 220 42
  run_pair "100_seed43" "$DATA_DIR/flat100-train.jsonl" "$DATA_DIR/tree100-train.jsonl" 180 220 43
  run_pair "100_seed44" "$DATA_DIR/flat100-train.jsonl" "$DATA_DIR/tree100-train.jsonl" 180 220 44
fi

echo "=== Generating DebugBench Automated Paired Bootstrap Tables ==="
"$PYTHON" "$DIR/score_debugbench.py" tables --pred_dir "$PRED_ROOT" --out_dir "$RES_ROOT" --n_boot 10000
echo "DEBUGBENCH_ALL_DONE (MODE=$MODE)"
