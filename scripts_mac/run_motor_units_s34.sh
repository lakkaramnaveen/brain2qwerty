#!/usr/bin/env bash
# Seed-34 replicate. Cross-session transfer WITH the channel-scale correction (build_units_projectors.py): train on only the 10 motor patterns, each recording using
# the motor code learned on ANOTHER day of the same participant (77/81; 4 use the
# other block of the same day). Compare with mkeep_10 (own code, 0.450).
set -uo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
D="$HOME/brain2qwerty_data"; OUT="$D/results/motor_keep"; mkdir -p "$OUT"
LOGF="$OUT/queue_units_s34.log"
export BRAIN2QWERTY_STUDIES="$D/studies" BRAIN2QWERTY_CACHE="$D/cache" PYTORCH_ENABLE_MPS_FALLBACK=1
export BRAIN2QWERTY_PROFILE=fast BRAIN2QWERTY_EPOCHS=15
export BRAIN2QWERTY_PROJECTOR_DIR="$D/localization/projectors_xsess_units"
while pgrep -f "brain2qwerty_v1.main train" >/dev/null; do sleep 60; done
while pgrep -f "brain2qwerty_v1.main train" >/dev/null; do sleep 60; done
cat > "$D/active_queue.json" <<JSON
{"name": "motor_units_s34", "results": "$OUT", "script": "scripts_mac/run_motor_units_s34.sh",
 "log": "$LOGF", "done": "MOTOR UNITS S34 DONE"}
JSON
caffeinate -i -s -w $$ &

until [ -f "$BRAIN2QWERTY_PROJECTOR_DIR/index.json" ]; do sleep 60; done
RUNS=(
  "ukeep_10_s34|BRAIN2QWERTY_PROJECTION=ukeep_10 BRAIN2QWERTY_SEED=34"
)
for r in "${RUNS[@]}"; do
  name="${r%%|*}"; out="$OUT/$name"
  [ -f "$out/analysis.json" ] && { echo "skip $name"; continue; }
  mkdir -p "$out"
  resume=$(python scripts_mac/pick_ckpt.py "$out")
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
  [ -n "$ckpt" ] && python scripts_mac/export_weights.py "$ckpt" "$out/model_fp16.safetensors" \
    && find "$out" -name "*.ckpt" -delete
  nice -n 10 python -m brain2qwerty_v1.scripts.analyze --input "$pred" \
    --train-sentences "$D/lm/train_all.txt" --lm-corpus "$D/lm/eswiki_02.parquet" \
    --workers 8 --out "$out/analysis.json" > "$out/analysis.log" 2>&1
  echo "[$(date +%T)] analyzed $name"
done
python paper/collect_results.py "$OUT" paper/results/motor_keep
echo "[$(date +%T)] MOTOR UNITS S34 DONE"
