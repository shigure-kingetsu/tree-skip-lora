#!/usr/bin/env bash
# OLID low-resource sweep: arms flat / rebal / tree, equal rows and steps in both stages. usage: run_olid.sh "<sizes>" "<seeds>" "<arms>"
set -u
export MICRO=4 ACCUM=8 BATCH=16 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
R=/root/t/olid; cd "$R"; . /root/t/.venv/bin/activate
export MODEL="${MODEL:-/root/t/olid/model}"
PD="${PD:-preds}"; mkdir -p runs "$PD"
for n in $1; do for seed in $2; do for arm in $3; do
  tag="${arm}_n${n}_s${seed}"
  [ -f "$PD/${tag}.jsonl" ] && { echo "skip $tag"; continue; }
  echo "=== [$tag] START $(date -u +%FT%TZ)"
  TRAIN_DATA=data/n${n}_s${seed}_${arm}_s1.jsonl TRAIN_OUT=runs/${tag}_s1 EPOCHS=2 MIN_STEPS=60 LR=2e-4 SEED=$seed python train_gen.py 2>&1 | grep -v -E "Warning|warn"
  TRAIN_DATA=data/n${n}_s${seed}_s2.jsonl TRAIN_OUT=runs/${tag}_s2 INIT=runs/${tag}_s1 EPOCHS=3 MIN_STEPS=60 LR=1e-4 SEED=$((seed+1000)) python train_gen.py 2>&1 | grep -v -E "Warning|warn"
  ADAPTER=runs/${tag}_s2 TEST=data/test.jsonl OUT=$PD/${tag}.jsonl python eval_gen.py 2>&1 | grep -v -E "Warning|warn"
  rm -rf runs/${tag}_s1 runs/${tag}_s2
  echo "=== [$tag] END $(date -u +%FT%TZ)"
done; done; done
echo "OLID_BATCH_DONE sizes=[$1] seeds=[$2] arms=[$3] $(date -u +%FT%TZ)"
