#!/usr/bin/env bash
# Strictly mirrored 3-seed Static-12 DebugBench benchmark on Qwen2.5-Coder-7B-Instruct.
# Identical 120 + 120 = 240 optimizer steps, identical two-stage LR restart (1e-4 -> 5e-5),
# identical Stage-2 flat data, final checkpoint only, slug-grouped zero-leakage split.
set -e

PYTHON="${PYTHON:-python3}"
MODEL_DIR="${MODEL_DIR:-Qwen/Qwen2.5-Coder-7B-Instruct}"
DATA_DIR="${DATA_DIR:-data/debugbench_static12}"
OUT_ROOT="${OUT_ROOT:-runs/debugbench_static12}"
PRED_ROOT="${PRED_ROOT:-preds/debugbench_static12}"
RES_ROOT="${RES_ROOT:-results/debugbench_static12}"
CLEAN_ADAPTERS="${CLEAN_ADAPTERS:-0}"
DIR="$(cd "$(dirname "$0")" && pwd)"

mkdir -p "$OUT_ROOT" "$PRED_ROOT" "$RES_ROOT"

if [ ! -f "$PRED_ROOT/zeroshot-test.jsonl" ]; then
  echo "=== 0. Zero-Shot Baseline (Qwen2.5-Coder-7B-Instruct Static-12) ==="
  MODEL_DIR="$MODEL_DIR" BATCH=8 EVAL_PAIRS="$DATA_DIR/flat-test.jsonl:$PRED_ROOT/zeroshot-test.jsonl" \
    "$PYTHON" "$DIR/eval_logits.py"
  "$PYTHON" "$DIR/score_static12.py" single --pred "$PRED_ROOT/zeroshot-test.jsonl" --label "Zero-Shot Qwen2.5-Coder-7B Static-12" --json_out "$RES_ROOT/zeroshot.json"
fi

run_seed() {
  local sd="$1"
  if [ ! -f "$PRED_ROOT/flat12_seed${sd}-test.jsonl" ]; then
    echo "=== [Flat->Flat Static-12 seed$sd] Stage 1 (120 steps, LR=1e-4) ==="
    MODEL_DIR="$MODEL_DIR" DATA_PATH="$DATA_DIR/flat100-train.jsonl" OUT_DIR="$OUT_ROOT/flat12_seed${sd}_s1" \
      MAX_STEPS=120 LR=1e-4 MICRO=2 ACCUM=16 MAX_LEN=896 SEED="$sd" "$PYTHON" "$DIR/train_lora.py"
    echo "=== [Flat->Flat Static-12 seed$sd] Stage 2 (120 steps, LR=5e-5) ==="
    MODEL_DIR="$MODEL_DIR" INIT="$OUT_ROOT/flat12_seed${sd}_s1/final" DATA_PATH="$DATA_DIR/flat100-train.jsonl" OUT_DIR="$OUT_ROOT/flat12_seed${sd}_s2" \
      MAX_STEPS=120 LR=5e-5 MICRO=2 ACCUM=16 MAX_LEN=896 SEED="$((sd + 1000))" "$PYTHON" "$DIR/train_lora.py"
    MODEL_DIR="$MODEL_DIR" ADAPTER="$OUT_ROOT/flat12_seed${sd}_s2/final" BATCH=8 \
      EVAL_PAIRS="$DATA_DIR/flat-val.jsonl:$PRED_ROOT/flat12_seed${sd}-val.jsonl,$DATA_DIR/flat-test.jsonl:$PRED_ROOT/flat12_seed${sd}-test.jsonl" \
      "$PYTHON" "$DIR/eval_logits.py"
    "$PYTHON" "$DIR/score_static12.py" single --pred "$PRED_ROOT/flat12_seed${sd}-test.jsonl" --label "Flat->Flat Static-12 seed$sd (240 steps)" --json_out "$RES_ROOT/flat12_seed${sd}.json"
    if [ "$CLEAN_ADAPTERS" = "1" ]; then
      rm -rf "$OUT_ROOT/flat12_seed${sd}_s1" "$OUT_ROOT/flat12_seed${sd}_s2"
    fi
  fi

  if [ ! -f "$PRED_ROOT/skip12_seed${sd}-test.jsonl" ]; then
    echo "=== [Tree->Skip Static-12 seed$sd] Stage 1 Clean 3-Way Tree (120 steps, LR=1e-4) ==="
    MODEL_DIR="$MODEL_DIR" DATA_PATH="$DATA_DIR/tree100-train.jsonl" OUT_DIR="$OUT_ROOT/tree12_seed${sd}_s1" \
      MAX_STEPS=120 LR=1e-4 MICRO=2 ACCUM=16 MAX_LEN=896 SEED="$sd" "$PYTHON" "$DIR/train_lora.py"
    echo "=== [Tree->Skip Static-12 seed$sd] Validation-Only Stage-1 Gate Check ==="
    MODEL_DIR="$MODEL_DIR" ADAPTER="$OUT_ROOT/tree12_seed${sd}_s1/final" BATCH=8 \
      EVAL_PAIRS="$DATA_DIR/tree-val.jsonl:$PRED_ROOT/tree12_seed${sd}-val.jsonl" "$PYTHON" "$DIR/eval_logits.py"
    "$PYTHON" "$DIR/score_static12.py" gate --pred "$PRED_ROOT/tree12_seed${sd}-val.jsonl" --json_out "$RES_ROOT/gate_seed${sd}.json"

    echo "=== [Tree->Skip Static-12 seed$sd] Stage 2 Closed-Set Skip (120 steps, LR=5e-5) ==="
    MODEL_DIR="$MODEL_DIR" INIT="$OUT_ROOT/tree12_seed${sd}_s1/final" DATA_PATH="$DATA_DIR/flat100-train.jsonl" OUT_DIR="$OUT_ROOT/skip12_seed${sd}_s2" \
      MAX_STEPS=120 LR=5e-5 MICRO=2 ACCUM=16 MAX_LEN=896 SEED="$((sd + 1000))" "$PYTHON" "$DIR/train_lora.py"
    MODEL_DIR="$MODEL_DIR" ADAPTER="$OUT_ROOT/skip12_seed${sd}_s2/final" BATCH=8 \
      EVAL_PAIRS="$DATA_DIR/flat-val.jsonl:$PRED_ROOT/skip12_seed${sd}-val.jsonl,$DATA_DIR/flat-test.jsonl:$PRED_ROOT/skip12_seed${sd}-test.jsonl" \
      "$PYTHON" "$DIR/eval_logits.py"
    "$PYTHON" "$DIR/score_static12.py" single --pred "$PRED_ROOT/skip12_seed${sd}-test.jsonl" --label "Tree->Skip Static-12 seed$sd (240 steps)" --json_out "$RES_ROOT/skip12_seed${sd}.json"
    if [ "$CLEAN_ADAPTERS" = "1" ]; then
      rm -rf "$OUT_ROOT/tree12_seed${sd}_s1" "$OUT_ROOT/skip12_seed${sd}_s2"
    fi
  fi
}

run_seed 42
run_seed 43
run_seed 44

echo "=== Generating Static-12 Automated Paired Bootstrap Tables ==="
"$PYTHON" "$DIR/score_static12.py" tables --pred_dir "$PRED_ROOT" --out_dir "$RES_ROOT" --n_boot 10000
echo "STATIC12_ALL_DONE"
