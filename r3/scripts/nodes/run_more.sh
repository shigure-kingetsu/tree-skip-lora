#!/bin/bash
# usage: bash run_more.sh "<seeds>"   (Qwen; PLAN_MORE). All cells 150 steps.
cd /root/t/nodes
PY=/root/t/.venv/bin/python
export MODEL=/root/t/olid/model MICRO=16 ACCUM=2 LORA_R=16 LORA_ALPHA=32 BATCH=64
tr() { [ -f $2/adapter_config.json ] && return; env TRAIN_DATA=$1 TRAIN_OUT=$2 EPOCHS=0.001 MIN_STEPS=150 LR=3e-4 SEED=$s ${3:+INIT=$3} $PY train_gen.py || echo "=== [more seed$s] FAILED train $2"; }
ev() { [ -f $3 ] && return; ADAPTER=$1 TEST=$2 OUT=$3 $PY eval_gen.py || echo "=== [more seed$s] FAILED eval $3"; }
for s in $1; do
  D=data/seed$s; R=runs/seed$s; P=preds_more/seed$s; Q=preds_more_para/seed$s; mkdir -p $P $Q
  echo "=== [more seed$s] START $(date -u +%FT%TZ)"
  for c in compat_n25 compat_n100 olid_n25; do
    tr $D/new_$c.jsonl $R/SH_$c $R/A
    tr $D/new_$c.jsonl $R/SEP_$c
  done
  tr $D/badmix_para.jsonl $R/SHR_parabad_150 $R/A
  tr $D/bad_para.jsonl $R/SEP_parabad_150
  tr $D/mix_compat_r50.jsonl $R/SHR_compat_r50_150 $R/A
  for a in SH_compat_n25 SEP_compat_n25 SH_compat_n100 SEP_compat_n100 SH_olid_n25 SEP_olid_n25 SHR_parabad_150 SEP_parabad_150 SHR_compat_r50_150; do
    ev $R/$a data/test_all.jsonl $P/$a.jsonl
  done
  for a in SHR_parabad_150 SEP_parabad_150; do ev $R/$a $D/test_para.jsonl $Q/$a.jsonl; done
  echo "=== [more seed$s] END $(date -u +%FT%TZ)"
done
echo "MORE_DONE $1"
