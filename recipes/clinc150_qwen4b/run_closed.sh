#!/usr/bin/env bash
# Reproducible Closed-Set Alphabetical 151-Option CLINC150 runner on Qwen3.5-4B.
# Exact settings matching the reported benchmark:
#   MAX_LEN=768, MICRO=4, ACCUM=8 (eff_bs=32), BATCH=32, MAX_STEPS=120+120=240, LR=2e-4 -> 8e-5.
# Includes Stage-1 Validation Gate Check on tree-val.jsonl and optional OOS-matched (6.25%) control arm.
#
# Usage:
#   RUN_MODE=all            bash recipes/clinc150_qwen4b/run_closed.sh  # Flat, Tree(3.23% OOS), TreeOOS625(6.25% OOS) x s0,s1,s2
#   RUN_MODE=r2_repro_oos   bash recipes/clinc150_qwen4b/run_closed.sh  # R2-3: fresh s0 Flat+Tree repro + Gate, plus TreeOOS625 x s0,s1,s2
set -e

PYTHON="${PYTHON:-python3}"
MODEL_DIR="${MODEL_DIR:-Qwen/Qwen3.5-4B}"
DATA_DIR="${DATA_DIR:-data/clinc_closed}"
OUT_ROOT="${OUT_ROOT:-runs/clinc_closed}"
PRED_ROOT="${PRED_ROOT:-preds/clinc_closed}"
RES_ROOT="${RES_ROOT:-results/clinc_closed}"
RUN_MODE="${RUN_MODE:-all}"
CLEAN_ADAPTERS="${CLEAN_ADAPTERS:-0}"
DIR="$(cd "$(dirname "$0")" && pwd)"
DOMAINS_JSON="${DOMAINS_JSON:-$DIR/domains.json}"

mkdir -p "$OUT_ROOT" "$PRED_ROOT" "$RES_ROOT"

run_flat() {
  local tag="$1"; local seed="$2"
  if [ ! -f "$PRED_ROOT/flat5_${tag}-test.jsonl" ]; then
    echo "=== [CLINC Closed Flat->Flat $tag] Stage 1 (120 steps, LR=2e-4, MICRO=4, ACCUM=8, MAX_LEN=768, seed=$seed) ==="
    MODEL_DIR="$MODEL_DIR" DATA_PATH="$DATA_DIR/flat5_${tag}-train.jsonl" OUT_DIR="$OUT_ROOT/flat5_${tag}_s1" \
      MAX_STEPS=120 LR=2e-4 MICRO=4 ACCUM=8 MAX_LEN=768 SEED="$seed" "$PYTHON" "$DIR/train_lora.py"
    echo "=== [CLINC Closed Flat->Flat $tag] Stage 2 (120 steps, LR=8e-5, INIT=s1/final) ==="
    MODEL_DIR="$MODEL_DIR" INIT="$OUT_ROOT/flat5_${tag}_s1/final" DATA_PATH="$DATA_DIR/flat5_${tag}-train.jsonl" OUT_DIR="$OUT_ROOT/flat5_${tag}_s2" \
      MAX_STEPS=120 LR=8e-5 MICRO=4 ACCUM=8 MAX_LEN=768 SEED="$((seed + 1000))" "$PYTHON" "$DIR/train_lora.py"
    MODEL_DIR="$MODEL_DIR" ADAPTER="$OUT_ROOT/flat5_${tag}_s2/final" BATCH=32 \
      EVAL_PAIRS="$DATA_DIR/flat-val.jsonl:$PRED_ROOT/flat5_${tag}-val.jsonl,$DATA_DIR/flat-test.jsonl:$PRED_ROOT/flat5_${tag}-test.jsonl" \
      "$PYTHON" "$DIR/eval_gen.py"
    "$PYTHON" "$DIR/score_clinc.py" single --domains_json "$DOMAINS_JSON" --pred "$PRED_ROOT/flat5_${tag}-test.jsonl" \
      --label "CLINC Closed-Alpha Flat->Flat $tag (240 steps)" --json_out "$RES_ROOT/flat5_${tag}.json"
    if [ "$CLEAN_ADAPTERS" = "1" ]; then
      rm -rf "$OUT_ROOT/flat5_${tag}_s1" "$OUT_ROOT/flat5_${tag}_s2"
    fi
  fi
}

run_tree() {
  local tag="$1"; local seed="$2"; local prefix="$3"; local tree_file="$4"
  if [ ! -f "$PRED_ROOT/${prefix}_${tag}-test.jsonl" ]; then
    echo "=== [CLINC Closed ${prefix} $tag] Stage 1 Tree (120 steps, LR=2e-4, MICRO=4, ACCUM=8, MAX_LEN=768, seed=$seed) ==="
    MODEL_DIR="$MODEL_DIR" DATA_PATH="$tree_file" OUT_DIR="$OUT_ROOT/${prefix}_${tag}_s1" \
      MAX_STEPS=120 LR=2e-4 MICRO=4 ACCUM=8 MAX_LEN=768 SEED="$seed" "$PYTHON" "$DIR/train_lora.py"
    echo "=== [CLINC Closed ${prefix} $tag] Validation-Only Stage-1 Gate Check ==="
    MODEL_DIR="$MODEL_DIR" ADAPTER="$OUT_ROOT/${prefix}_${tag}_s1/final" BATCH=64 \
      EVAL_PAIRS="$DATA_DIR/tree-val.jsonl:$PRED_ROOT/${prefix}_${tag}_tree-val.jsonl" "$PYTHON" "$DIR/eval_gen.py"
    "$PYTHON" "$DIR/score_clinc.py" gate --domains_json "$DOMAINS_JSON" --pred "$PRED_ROOT/${prefix}_${tag}_tree-val.jsonl" \
      --json_out "$RES_ROOT/gate_${prefix}_${tag}.json"

    echo "=== [CLINC Closed ${prefix} $tag] Stage 2 Closed-Alpha Skip (120 steps, LR=8e-5, INIT=s1/final) ==="
    MODEL_DIR="$MODEL_DIR" INIT="$OUT_ROOT/${prefix}_${tag}_s1/final" DATA_PATH="$DATA_DIR/flat5_${tag}-train.jsonl" OUT_DIR="$OUT_ROOT/${prefix}_${tag}_s2" \
      MAX_STEPS=120 LR=8e-5 MICRO=4 ACCUM=8 MAX_LEN=768 SEED="$((seed + 1000))" "$PYTHON" "$DIR/train_lora.py"
    MODEL_DIR="$MODEL_DIR" ADAPTER="$OUT_ROOT/${prefix}_${tag}_s2/final" BATCH=32 \
      EVAL_PAIRS="$DATA_DIR/flat-val.jsonl:$PRED_ROOT/${prefix}_${tag}-val.jsonl,$DATA_DIR/flat-test.jsonl:$PRED_ROOT/${prefix}_${tag}-test.jsonl" \
      "$PYTHON" "$DIR/eval_gen.py"
    "$PYTHON" "$DIR/score_clinc.py" single --domains_json "$DOMAINS_JSON" --pred "$PRED_ROOT/${prefix}_${tag}-test.jsonl" \
      --label "CLINC Closed-Alpha ${prefix} $tag (240 steps)" --json_out "$RES_ROOT/${prefix}_${tag}.json"
    if [ "$CLEAN_ADAPTERS" = "1" ]; then
      rm -rf "$OUT_ROOT/${prefix}_${tag}_s1" "$OUT_ROOT/${prefix}_${tag}_s2"
    fi
  fi
}

if [ "$RUN_MODE" = "r2_repro_oos" ]; then
  # Fresh s0 reproduction of Flat & Tree(3.23% OOS) + Stage-1 Gate
  run_flat "s0" 42
  run_tree "s0" 42 "skip5" "$DATA_DIR/tree5_s0-train.jsonl"
  # OOS-Matched 6.25% control across all 3 subsets (s0, s1, s2) + Stage-1 Gate
  run_tree "s0" 42 "skip5_oos625" "$DATA_DIR/tree5_oos625_s0-train.jsonl"
  run_tree "s1" 43 "skip5_oos625" "$DATA_DIR/tree5_oos625_s1-train.jsonl"
  run_tree "s2" 44 "skip5_oos625" "$DATA_DIR/tree5_oos625_s2-train.jsonl"
else
  for pair in "s0:42" "s1:43" "s2:44"; do
    tag="${pair%%:*}"; seed="${pair##*:}"
    run_flat "$tag" "$seed"
    run_tree "$tag" "$seed" "skip5" "$DATA_DIR/tree5_${tag}-train.jsonl"
    run_tree "$tag" "$seed" "skip5_oos625" "$DATA_DIR/tree5_oos625_${tag}-train.jsonl"
  done
fi

echo "CLINC_CLOSED_RUN_DONE (RUN_MODE=$RUN_MODE)"
