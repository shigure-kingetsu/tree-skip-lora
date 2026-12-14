#!/usr/bin/env bash
# Strictly mirrored 3-subset 5-shot CLINC150 (151 classes) reproduction script on Qwen3.5-4B.
# Identical 120 + 120 = 240 optimizer steps, identical two-stage LR restart (2e-4 -> 8e-5),
# identical Stage-2 flat data (zero domain prefix in output, zero replay confound), final checkpoint only.
set -e

PYTHON="${PYTHON:-python3}"
MODEL_DIR="${MODEL_DIR:-Qwen/Qwen3.5-4B}"
DATA_DIR="${DATA_DIR:-data/clinc150}"
OUT_ROOT="${OUT_ROOT:-runs/clinc150}"
PRED_ROOT="${PRED_ROOT:-preds/clinc150}"
RES_ROOT="${RES_ROOT:-results/clinc150}"
CLEAN_ADAPTERS="${CLEAN_ADAPTERS:-0}"
DIR="$(cd "$(dirname "$0")" && pwd)"
DOMAINS_JSON="${DOMAINS_JSON:-$DIR/domains.json}"

mkdir -p "$OUT_ROOT" "$PRED_ROOT" "$RES_ROOT"

if [ ! -f "$PRED_ROOT/zeroshot-test.jsonl" ]; then
  echo "=== 0. Zero-Shot Baseline ==="
  MODEL_DIR="$MODEL_DIR" EVAL_PAIRS="$DATA_DIR/flat-test.jsonl:$PRED_ROOT/zeroshot-test.jsonl" \
    "$PYTHON" "$DIR/eval_gen.py"
  "$PYTHON" "$DIR/score_clinc.py" single --domains_json "$DOMAINS_JSON" --pred "$PRED_ROOT/zeroshot-test.jsonl" --label "Zero-Shot Qwen3.5-4B" --json_out "$RES_ROOT/zeroshot.json"
fi

run_pair() {
  local tag="$1"
  local seed="$2"
  local flat_data="$DATA_DIR/flat5_${tag}-train.jsonl"
  local tree_data="$DATA_DIR/tree5_${tag}-train.jsonl"

  if [ ! -f "$PRED_ROOT/flat5_${tag}-test.jsonl" ]; then
    echo "=== [Flat->Flat 5-shot $tag] Stage 1 (120 steps, LR=2e-4, seed=$seed) ==="
    MODEL_DIR="$MODEL_DIR" DATA_PATH="$flat_data" OUT_DIR="$OUT_ROOT/flat5_${tag}_s1" MAX_STEPS=120 LR=2e-4 SEED="$seed" "$PYTHON" "$DIR/train_lora.py"
    echo "=== [Flat->Flat 5-shot $tag] Stage 2 (120 steps, LR=8e-5, INIT=s1/final) ==="
    MODEL_DIR="$MODEL_DIR" INIT="$OUT_ROOT/flat5_${tag}_s1/final" DATA_PATH="$flat_data" OUT_DIR="$OUT_ROOT/flat5_${tag}_s2" MAX_STEPS=120 LR=8e-5 SEED="$((seed + 1000))" "$PYTHON" "$DIR/train_lora.py"
    MODEL_DIR="$MODEL_DIR" ADAPTER="$OUT_ROOT/flat5_${tag}_s2/final" \
      EVAL_PAIRS="$DATA_DIR/flat-val.jsonl:$PRED_ROOT/flat5_${tag}-val.jsonl,$DATA_DIR/flat-test.jsonl:$PRED_ROOT/flat5_${tag}-test.jsonl" \
      "$PYTHON" "$DIR/eval_gen.py"
    "$PYTHON" "$DIR/score_clinc.py" single --domains_json "$DOMAINS_JSON" --pred "$PRED_ROOT/flat5_${tag}-test.jsonl" --label "Flat->Flat 5-shot $tag (240 steps)" --json_out "$RES_ROOT/flat5_${tag}.json"
    if [ "$CLEAN_ADAPTERS" = "1" ]; then
      rm -rf "$OUT_ROOT/flat5_${tag}_s1" "$OUT_ROOT/flat5_${tag}_s2"
    fi
  fi

  if [ ! -f "$PRED_ROOT/skip5_${tag}-test.jsonl" ]; then
    echo "=== [Tree->Skip 5-shot $tag] Stage 1 Multi-Class Tree (120 steps, LR=2e-4, seed=$seed) ==="
    MODEL_DIR="$MODEL_DIR" DATA_PATH="$tree_data" OUT_DIR="$OUT_ROOT/tree5_${tag}_s1" MAX_STEPS=120 LR=2e-4 SEED="$seed" "$PYTHON" "$DIR/train_lora.py"
    echo "=== [Tree->Skip 5-shot $tag] Validation-Only Stage-1 Gate Check ==="
    MODEL_DIR="$MODEL_DIR" ADAPTER="$OUT_ROOT/tree5_${tag}_s1/final" \
      EVAL_PAIRS="$DATA_DIR/tree-val.jsonl:$PRED_ROOT/tree5_${tag}-val.jsonl" \
      "$PYTHON" "$DIR/eval_gen.py"
    "$PYTHON" "$DIR/score_clinc.py" gate --domains_json "$DOMAINS_JSON" --pred "$PRED_ROOT/tree5_${tag}-val.jsonl" --json_out "$RES_ROOT/gate_${tag}.json"

    echo "=== [Tree->Skip 5-shot $tag] Stage 2 Pure Skip-Step (120 steps, LR=8e-5, INIT=tree_s1/final) ==="
    MODEL_DIR="$MODEL_DIR" INIT="$OUT_ROOT/tree5_${tag}_s1/final" DATA_PATH="$flat_data" OUT_DIR="$OUT_ROOT/skip5_${tag}_s2" MAX_STEPS=120 LR=8e-5 SEED="$((seed + 1000))" "$PYTHON" "$DIR/train_lora.py"
    MODEL_DIR="$MODEL_DIR" ADAPTER="$OUT_ROOT/skip5_${tag}_s2/final" \
      EVAL_PAIRS="$DATA_DIR/flat-val.jsonl:$PRED_ROOT/skip5_${tag}-val.jsonl,$DATA_DIR/flat-test.jsonl:$PRED_ROOT/skip5_${tag}-test.jsonl" \
      "$PYTHON" "$DIR/eval_gen.py"
    "$PYTHON" "$DIR/score_clinc.py" single --domains_json "$DOMAINS_JSON" --pred "$PRED_ROOT/skip5_${tag}-test.jsonl" --label "Tree->Skip 5-shot $tag (240 steps)" --json_out "$RES_ROOT/skip5_${tag}.json"
    if [ "$CLEAN_ADAPTERS" = "1" ]; then
      rm -rf "$OUT_ROOT/tree5_${tag}_s1" "$OUT_ROOT/skip5_${tag}_s2"
    fi
  fi
}

run_pair "s0" 42
run_pair "s1" 43
run_pair "s2" 44

echo "=== Generating CLINC150 Automated Paired Bootstrap Tables ==="
"$PYTHON" "$DIR/score_clinc.py" tables --domains_json "$DOMAINS_JSON" --pred_dir "$PRED_ROOT" --out_dir "$RES_ROOT" --n_boot 10000
echo "CLINC150_ALL_DONE"
