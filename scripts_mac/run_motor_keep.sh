#!/usr/bin/env bash
# Sufficiency test: train on ONLY the 10 functional motor patterns (mkeep_10)
# vs only 10 random whitened directions (rkeep_10). Starts after run_motor_ctrl.sh.
# SEED=34 runs the replicate (names *_s34, own queue log and done marker).
# Same settings as the 9-scenario study (fast profile, 15 epochs, last-epoch test),
# so results/paper/{all,prepress_all} are the baselines. Projectors come from
# scripts_mac/run_functional_projectors.sh (train split only). Resumable, and the
# guardian relaunches it after a crash (via active_queue.json).
set -uo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
D="$HOME/brain2qwerty_data"; OUT="$D/results/motor_keep"; mkdir -p "$OUT"
SFX="${SEED:+_s$SEED}"; LOGF="$OUT/queue$SFX.log"
export BRAIN2QWERTY_STUDIES="$D/studies" BRAIN2QWERTY_CACHE="$D/cache" PYTORCH_ENABLE_MPS_FALLBACK=1
export BRAIN2QWERTY_PROFILE=fast BRAIN2QWERTY_EPOCHS=15
export BRAIN2QWERTY_PROJECTOR_DIR="$D/localization/projectors_keep"
until grep -qs "MOTOR CTRL DONE" "$D/results/motor_ctrl_queue.log"; do sleep 120; done
while pgrep -f "brain2qwerty_v1.main train" >/dev/null; do sleep 60; done
cat > "$D/active_queue.json" <<JSON
{"name": "motor_keep$SFX", "results": "$OUT", "script": "${QUEUE_SCRIPT:-scripts_mac/run_motor_keep.sh}",
 "log": "$LOGF", "done": "MOTOR KEEP$SFX DONE"}
JSON
caffeinate -i -s -w $$ &

until [ -f "$BRAIN2QWERTY_PROJECTOR_DIR/index.json" ]; do sleep 60; done
RUNS=(
  "mkeep_10$SFX|BRAIN2QWERTY_PROJECTION=mkeep_10 ${SEED:+BRAIN2QWERTY_SEED=$SEED}"
  "rkeep_10$SFX|BRAIN2QWERTY_PROJECTION=rkeep_10 ${SEED:+BRAIN2QWERTY_SEED=$SEED}"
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
echo "[$(date +%T)] MOTOR KEEP$SFX DONE"
