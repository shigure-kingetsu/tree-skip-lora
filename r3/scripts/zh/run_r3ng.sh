#!/usr/bin/env bash
# R3: low-data clean Tree vs Flat comparison on the Chinese localisation task. Usage: run_r3.sh "<arms>" "<seeds>"
set -u
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
R=/root/t/r3; cd "$R"; . /root/t/.venv/bin/activate
export BASE=/root/t/dec4b
ARMS="$1"; SEEDS="$2"; D="${D:-data}"; EV="${EV:-eval}"; mkdir -p "$EV" runs
for seed in $SEEDS; do for arm in $ARMS; do
  tag="${arm}_seed${seed}"
  [ -f "$EV/${tag}.json" ] && { echo "skip $tag"; continue; }
  case "$arm" in tree) s1=$D/seed${seed}_tree_s1.jsonl;; flat) s1=$D/seed${seed}_flat_s1.jsonl;; flatsame) s1=$D/seed${seed}_s2.jsonl;; esac
  echo "=== [$tag] START $(date -u +%FT%TZ) stage1=$s1"
  t0=$(date +%s)
  LORA_R=32 LORA_ALPHA=64 SEED=$seed TRAIN_DATA=$s1 TRAIN_OUT=runs/${EV}_${tag}_s1 EPOCHS=${E1:-1} LR=1e-4 MICRO=2 ACCUM=16 GC=1 \
    python train_r3.py 2>&1 | grep --line-buffered -v -E "Warning|warn|Loading weights"
  S1=$(ls -d runs/${EV}_${tag}_s1/step-* | sort | tail -n 1); t1=$(date +%s)
  if [ -z "$S1" ]; then echo "=== [$tag] FAILED: no Stage-1 checkpoint"; rm -rf runs/*${tag}_s1; continue; fi
  echo "=== [$tag] stage1 done in $((t1-t0))s -> $S1"
  LORA_R=32 LORA_ALPHA=64 SEED=$((seed+1000)) TRAIN_DATA=$D/seed${seed}_s2.jsonl TRAIN_OUT=runs/${EV}_${tag}_s2 INIT="$S1" EPOCHS=${E2:-2} LR=6e-5 MICRO=2 ACCUM=16 GC=1 \
    python train_r3.py 2>&1 | grep --line-buffered -v -E "Warning|warn|Loading weights"
  S2=$(ls -d runs/${EV}_${tag}_s2/step-* | sort | tail -n 1); t2=$(date +%s)
  if [ -z "$S2" ]; then echo "=== [$tag] FAILED: no Stage-2 checkpoint, not evaluated"; rm -rf runs/*${tag}_s1 runs/*${tag}_s2; continue; fi
  echo "=== [$tag] stage2 done in $((t2-t1))s -> $S2"
  ADAPTER="$S2" TEST=/root/t/decv2/merge4-test.jsonl OUT="$EV/${tag}.json" python /root/t/decv2/dec-eval.py > "$EV/${tag}.log" 2>&1
  t3=$(date +%s); echo "=== [$tag] eval done in $((t3-t2))s END $(date -u +%FT%TZ)"
  python - "$EV/$tag" <<'PY'
import json, sys
j = json.load(open(f"{sys.argv[1]}.json", encoding="utf-8"))["rows"]
print("RESULT", sys.argv[1], "strict", sum(r["pred"] == r["gold"] for r in j), "/", len(j))
PY
  rm -rf runs/${EV}_${tag}_s1 runs/${EV}_${tag}_s2
done; done
echo "R3_BATCH_DONE arms=[$ARMS] seeds=[$SEEDS] $(date -u +%FT%TZ)"
