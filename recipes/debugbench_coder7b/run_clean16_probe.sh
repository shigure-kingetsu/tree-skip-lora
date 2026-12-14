#!/usr/bin/env bash
# Reproducible Clean 16-Class DebugBench Stage-1 Validation Gate Probe on Qwen2.5-Coder-7B-Instruct.
# Measures whether Logic vs Clean errors are separable from static code alone before running Stage 2.
set -e

PYTHON="${PYTHON:-python3}"
MODEL_DIR="${MODEL_DIR:-Qwen/Qwen2.5-Coder-7B-Instruct}"
DATA_DIR="${DATA_DIR:-data/debugbench_clean16}"
SUBSETS_DIR="${SUBSETS_DIR:-subsets}"
OUT_ROOT="${OUT_ROOT:-runs/debugbench_clean16}"
PRED_ROOT="${PRED_ROOT:-preds/debugbench_clean16}"
RES_ROOT="${RES_ROOT:-results/debugbench_clean16}"
CLEAN_ADAPTERS="${CLEAN_ADAPTERS:-0}"
DIR="$(cd "$(dirname "$0")" && pwd)"

mkdir -p "$OUT_ROOT" "$PRED_ROOT" "$RES_ROOT"

"$PYTHON" "$DIR/build_datasets.py" --out_dir "$DATA_DIR" --slug_splits_json "$SUBSETS_DIR/debugbench_slug_splits.json"

if [ ! -f "$PRED_ROOT/zeroshot-test.jsonl" ]; then
  echo "=== [Clean-16 Probe] Zero-Shot Baseline ==="
  MODEL_DIR="$MODEL_DIR" BATCH=8 EVAL_PAIRS="$DATA_DIR/flat-test.jsonl:$PRED_ROOT/zeroshot-test.jsonl" \
    "$PYTHON" "$DIR/eval_logits.py"
  "$PYTHON" "$DIR/score_clean16.py" single --pred "$PRED_ROOT/zeroshot-test.jsonl" \
    --label "Zero-Shot Qwen2.5-Coder-7B Clean-16" --json_out "$RES_ROOT/zeroshot.json"
fi

if [ ! -f "$PRED_ROOT/tree16_100_seed42-val.jsonl" ]; then
  echo "=== [Clean-16 Probe] Stage 1 Tree (140 steps, LR=1e-4, MICRO=2, ACCUM=16, MAX_LEN=896, seed=42) ==="
  MODEL_DIR="$MODEL_DIR" DATA_PATH="$DATA_DIR/tree100-train.jsonl" OUT_DIR="$OUT_ROOT/tree16_100_seed42_s1" \
    MAX_STEPS=140 LR=1e-4 MICRO=2 ACCUM=16 MAX_LEN=896 SEED=42 "$PYTHON" "$DIR/train_lora.py"

  echo "=== [Clean-16 Probe] Validation-Only Stage-1 Gate Check ==="
  MODEL_DIR="$MODEL_DIR" ADAPTER="$OUT_ROOT/tree16_100_seed42_s1/final" BATCH=8 \
    EVAL_PAIRS="$DATA_DIR/tree-val.jsonl:$PRED_ROOT/tree16_100_seed42-val.jsonl" "$PYTHON" "$DIR/eval_logits.py"
  "$PYTHON" "$DIR/score_clean16.py" gate --pred "$PRED_ROOT/tree16_100_seed42-val.jsonl" \
    --json_out "$RES_ROOT/gate_clean16_seed42.json"

  if [ "$CLEAN_ADAPTERS" = "1" ]; then
    rm -rf "$OUT_ROOT/tree16_100_seed42_s1"
  fi
fi

echo "CLEAN16_PROBE_DONE"
