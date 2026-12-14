#!/usr/bin/env bash
# Single-seed (seed=42) diagnostic ablation splitting composite K3_liability_bind into two pure L1 leaves
# (K3_liability and K4_bind) on UNFAIR-ToS 20% s0 (72+76=148 steps) and 100% seed42 (280+370=650 steps).
# Prerequisite: run build_datasets.py first so train.jsonl / validation.jsonl / flat*.jsonl exist in DATA_DIR.
set -e

PYTHON="${PYTHON:-python3}"
MODEL_DIR="${MODEL_DIR:-Equall/Saul-7B-Instruct-v1}"
DATA_DIR="${DATA_DIR:-data/unfair_tos}"
SUBSETS_DIR="${SUBSETS_DIR:-subsets}"
OUT_ROOT="${OUT_ROOT:-runs/unfair_tos_tree4}"
PRED_ROOT="${PRED_ROOT:-preds/unfair_tos_tree4}"
RES_ROOT="${RES_ROOT:-results/unfair_tos_tree4}"
CLEAN_ADAPTERS="${CLEAN_ADAPTERS:-0}"
DIR="$(cd "$(dirname "$0")" && pwd)"

mkdir -p "$OUT_ROOT" "$PRED_ROOT" "$RES_ROOT"

"$PYTHON" "$DIR/build_tree4_ablation.py" --data_dir "$DATA_DIR" --subsets_dir "$SUBSETS_DIR"

run_tree4() {
  local tag="$1"; local tree_data="$2"; local flat_data="$3"; local s1="$4"; local s2="$5"; local seed="$6"
  if [ -f "$PRED_ROOT/skip4_${tag}-test.jsonl" ]; then
    echo "=== [Tree4->Skip $tag] Already completed, skipping ==="
    return
  fi
  echo "=== [Tree4->Skip $tag] Stage 1 Clean 4-Gate Tree ($s1 steps, LR=1e-4, seed=$seed) ==="
  MODEL_DIR="$MODEL_DIR" DATA_PATH="$tree_data" OUT_DIR="$OUT_ROOT/tree4_${tag}_s1" \
    MAX_STEPS="$s1" LR=1e-4 SEED="$seed" "$PYTHON" "$DIR/train_lora.py"

  echo "=== [Tree4->Skip $tag] Validation-Only Stage-1 Gate Check ==="
  MODEL_DIR="$MODEL_DIR" ADAPTER="$OUT_ROOT/tree4_${tag}_s1/final" \
    EVAL_PAIRS="$DATA_DIR/tree4-val.jsonl:$PRED_ROOT/tree4_${tag}-val.jsonl" "$PYTHON" "$DIR/eval_logits.py"
  "$PYTHON" "$DIR/score_lexglue.py" gate --val "$PRED_ROOT/tree4_${tag}-val.jsonl" \
    --min_rec 0.80 --min_f1 0.70 --json_out "$RES_ROOT/gate_tree4_${tag}.json"

  echo "=== [Tree4->Skip $tag] Stage 2 Skip ($s2 steps, LR=5e-5, INIT=tree4_s1/final) ==="
  MODEL_DIR="$MODEL_DIR" INIT="$OUT_ROOT/tree4_${tag}_s1/final" DATA_PATH="$flat_data" \
    OUT_DIR="$OUT_ROOT/skip4_${tag}_s2" MAX_STEPS="$s2" LR=5e-5 SEED="$((seed + 1000))" \
    "$PYTHON" "$DIR/train_lora.py"

  MODEL_DIR="$MODEL_DIR" ADAPTER="$OUT_ROOT/skip4_${tag}_s2/final" \
    EVAL_PAIRS="$DATA_DIR/flat-val.jsonl:$PRED_ROOT/skip4_${tag}-val.jsonl,$DATA_DIR/flat-test.jsonl:$PRED_ROOT/skip4_${tag}-test.jsonl" \
    "$PYTHON" "$DIR/eval_logits.py"
  "$PYTHON" "$DIR/score_lexglue.py" flat \
    --val "$PRED_ROOT/skip4_${tag}-val.jsonl" --test "$PRED_ROOT/skip4_${tag}-test.jsonl" \
    --label "Tree4(Clean)->Skip $tag ($((s1+s2)) steps)" --json_out "$RES_ROOT/skip4_${tag}.json"

  if [ "$CLEAN_ADAPTERS" = "1" ]; then
    rm -rf "$OUT_ROOT/tree4_${tag}_s1" "$OUT_ROOT/skip4_${tag}_s2"
  fi
}

run_tree4 "20_s0"      "$DATA_DIR/tree4_20_s0-train.jsonl" "$DATA_DIR/flat20_s0-train.jsonl" 72  76  42
run_tree4 "100_seed42" "$DATA_DIR/tree4_100-train.jsonl"   "$DATA_DIR/flat100-train.jsonl"   280 370 42
echo "TREE4_ABLATION_DONE"
