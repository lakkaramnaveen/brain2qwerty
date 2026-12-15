#!/usr/bin/env bash
# Accuracy-tuning runs (all sensors), started after run_queue.sh has finished.
# Model selection uses validation CER only; the test set is scored once per run
# with the best-validation checkpoint. Weights are kept as ~0.5 GB fp16 files.
set -uo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
D="$HOME/brain2qwerty_data"; OUT="$D/results/tuning"; mkdir -p "$OUT"
export BRAIN2QWERTY_STUDIES="$D/studies" BRAIN2QWERTY_CACHE="$D/cache" PYTORCH_ENABLE_MPS_FALLBACK=1
export BRAIN2QWERTY_TEST_CKPT=best

until grep -q "QUEUE DONE" "$D/results/paper/queue.log" 2>/dev/null; do sleep 120; done
while pgrep -f "brain2qwerty_v1.main train" >/dev/null; do sleep 60; done
caffeinate -i -s -w $$ &  # keep the Mac awake while this script runs

# name | env assignments
RUNS=(
  "long_fast|BRAIN2QWERTY_PROFILE=fast BRAIN2QWERTY_EPOCHS=40"  # does training longer help?
  "paper_size|BRAIN2QWERTY_EPOCHS=20"                            # Meta's width 2048, batch 64
  # 25% of the data with as many optimiser steps as the full-data run (4 x 15 epochs):
  # separates "more data" from "more training" in the data-scaling curve
  "frac0.25_steps|BRAIN2QWERTY_PROFILE=fast BRAIN2QWERTY_TRAIN_FRACTION=0.25 BRAIN2QWERTY_EPOCHS=60"
)
for r in "${RUNS[@]}"; do
  name="${r%%|*}"; out="$OUT/$name"
  [ -f "$out/analysis.json" ] && { echo "skip $name"; continue; }
  mkdir -p "$out"
  # Resume an interrupted fit (power loss): last.ckpt is written every epoch,
  # best.ckpt is the fallback if last.ckpt was cut off mid-write.
  resume=$(python scripts_mac/pick_ckpt.py "$out")  # newest intact checkpoint
  if [ -n "$resume" ]; then
    echo "[$(date +%T)] resume $name from $resume"
    [ -f "$out/train.log" ] && mv "$out/train.log" "$out/train.$(date +%s).log"
  else
    echo "[$(date +%T)] train $name"
  fi
  env ${r#*|} BRAIN2QWERTY_SAVE_LAST=1 BRAIN2QWERTY_RESUME_CKPT="$resume" BRAIN2QWERTY_RESULTS="$out" \
    python -m brain2qwerty_v1.main train > "$out/train.log" 2>&1
  pred=$(find "$out" -name test_all_sentences.json | head -1)
  [ -n "$pred" ] || { echo "[$(date +%T)] NO PREDICTIONS for $name"; continue; }
  ckpt=$(find "$out" -name best.ckpt | head -1)
  [ -n "$ckpt" ] && python scripts_mac/export_weights.py "$ckpt" "$D/weights/tuning_$name.safetensors" \
    && find "$out" -name "*.ckpt" -delete
  nice -n 10 python -m brain2qwerty_v1.scripts.analyze --input "$pred" \
    --train-sentences "$D/lm/train_all.txt" --lm-corpus "$D/lm/eswiki_02.parquet" \
    --workers 8 --out "$out/analysis.json" > "$out/analysis.log" 2>&1
  echo "[$(date +%T)] analyzed $name"
done
python paper/collect_results.py "$OUT" paper/results/tuning
echo "[$(date +%T)] TUNING DONE"
