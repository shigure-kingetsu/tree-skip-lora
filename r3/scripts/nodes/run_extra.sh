#!/bin/bash
# usage: bash run_extra.sh qwen "<seeds>"   -> para node + merge, on the existing Qwen adapters (runs/, preds/, preds_para/)
#        bash run_extra.sh b2   "<seeds>"   -> second base (MODEL_B2), H1-H4 cells only (runs_b2/, preds_b2/)
cd /root/t/nodes
PY=/root/t/.venv/bin/python
export MICRO=16 ACCUM=2 LORA_R=16 LORA_ALPHA=32 BATCH=64
MODE=$1
tr() { env TRAIN_DATA=$1 TRAIN_OUT=$2 EPOCHS=0.001 MIN_STEPS=$3 LR=3e-4 SEED=$s ${4:+INIT=$4} $PY train_gen.py || echo "=== [$MODE seed$s] FAILED train $2"; }
ev() { [ -f $3 ] && return; ADAPTER=$1 TEST=$2 OUT=$3 $PY eval_gen.py || echo "=== [$MODE seed$s] FAILED eval $3"; }
for s in $2; do
  D=data/seed$s
  echo "=== [$MODE seed$s] START $(date -u +%FT%TZ)"
  if [ $MODE = qwen ]; then
    export MODEL=/root/t/olid/model; R=runs/seed$s; P=preds/seed$s; Q=preds_para/seed$s; mkdir -p $P $Q
    for b in 40 150; do
      [ -f $R/SH_para_$b/adapter_config.json ] || tr $D/new_para.jsonl $R/SH_para_$b $b $R/A
      [ -f $R/SEP_para_$b/adapter_config.json ] || tr $D/new_para.jsonl $R/SEP_para_$b $b
    done
    [ -f $R/SHR_para_150/adapter_config.json ] || tr $D/mix_para.jsonl $R/SHR_para_150 150 $R/A
    for b in 40 150; do for c in compat olid para; do
      [ -f $R/MG_${c}_$b/adapter_config.json ] || AD1=$R/A AD2=$R/SEP_${c}_$b OUT=$R/MG_${c}_$b $PY merge_ad.py || echo "=== [$MODE seed$s] FAILED merge $c $b"
    done; done
    for a in A SH_para_40 SH_para_150 SEP_para_40 SEP_para_150 SHR_para_150 MG_compat_40 MG_compat_150 MG_olid_40 MG_olid_150 MG_para_40 MG_para_150; do
      ev $R/$a data/test_all.jsonl $P/$a.jsonl
      ev $R/$a $D/test_para.jsonl $Q/$a.jsonl
    done
  else
    export MODEL=$MODEL_B2; R=runs_b2/seed$s; P=preds_b2/seed$s; mkdir -p $R $P
    if [ ! -f $R/A/adapter_config.json ]; then
      TRAIN_DATA=$D/base.jsonl TRAIN_OUT=$R/A EPOCHS=0.001 MIN_STEPS=${A_STEPS:-300} LR=${A_LR:-3e-4} SEED=$s $PY train_gen.py || { echo "=== [$MODE seed$s] FAILED A"; continue; }
    fi
    ev $R/A data/test_all.jsonl $P/A.jsonl
    [ -n "$A_ONLY" ] && { echo "=== [$MODE seed$s] END(A) $(date -u +%FT%TZ)"; continue; }
    for b in 40 150; do for c in compat olid; do
      [ -f $R/SH_${c}_$b/adapter_config.json ] || tr $D/new_$c.jsonl $R/SH_${c}_$b $b $R/A
    done; done
    [ -f $R/SHR_compat_150/adapter_config.json ] || tr $D/mix_compat.jsonl $R/SHR_compat_150 150 $R/A
    for c in compat olid; do [ -f $R/SEP_${c}_40/adapter_config.json ] || tr $D/new_$c.jsonl $R/SEP_${c}_40 40; done
    for a in $(ls $R); do [ -f $R/$a/adapter_config.json ] && ev $R/$a data/test_all.jsonl $P/$a.jsonl; done
  fi
  echo "=== [$MODE seed$s] END $(date -u +%FT%TZ)"
done
echo "EXTRA_DONE $MODE $2"
