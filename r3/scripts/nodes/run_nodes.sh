#!/bin/bash
# usage: bash run_nodes.sh "<seeds>"
# A = shared adapter on the 4 old nodes (300 steps). For each new node c in {compat, olid} and budget b in {40, 150} steps:
#   SHR = continue A on new+replay; SH = continue A on new only (also = the forked "experimental adapter"); SEP = fresh adapter on new only.
cd /root/t/nodes
PY=/root/t/.venv/bin/python
export MODEL=/root/t/olid/model MICRO=16 ACCUM=2 LORA_R=16 LORA_ALPHA=32 BATCH=64
for s in $1; do
  D=data/seed$s; R=runs/seed$s; P=preds/seed$s; mkdir -p $R $P
  echo "=== [seed$s] START $(date -u +%FT%TZ) new=$(cat $D/new_node.txt)"
  if [ ! -f $R/A/adapter_config.json ]; then
    TRAIN_DATA=$D/base.jsonl TRAIN_OUT=$R/A EPOCHS=6 LR=3e-4 SEED=$s $PY train_gen.py || { echo "=== [seed$s] FAILED A"; continue; }
  fi
  for b in 40 150; do for c in compat olid; do
    TRAIN_DATA=$D/mix_$c.jsonl TRAIN_OUT=$R/SHR_${c}_$b INIT=$R/A EPOCHS=0.001 MIN_STEPS=$b LR=3e-4 SEED=$s $PY train_gen.py || echo "=== [seed$s] FAILED SHR_${c}_$b"
    TRAIN_DATA=$D/new_$c.jsonl TRAIN_OUT=$R/SH_${c}_$b INIT=$R/A EPOCHS=0.001 MIN_STEPS=$b LR=3e-4 SEED=$s $PY train_gen.py || echo "=== [seed$s] FAILED SH_${c}_$b"
    TRAIN_DATA=$D/new_$c.jsonl TRAIN_OUT=$R/SEP_${c}_$b EPOCHS=0.001 MIN_STEPS=$b LR=3e-4 SEED=$s $PY train_gen.py || echo "=== [seed$s] FAILED SEP_${c}_$b"
  done; done
  for a in $(ls $R); do
    [ -f $R/$a/adapter_config.json ] || continue
    [ -f $P/$a.jsonl ] && continue
    ADAPTER=$R/$a TEST=data/test_all.jsonl OUT=$P/$a.jsonl $PY eval_gen.py || echo "=== [seed$s] FAILED eval $a"
  done
  echo "=== [seed$s] END $(date -u +%FT%TZ)"
done
echo "NODES_DONE $1"
