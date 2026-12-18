#!/usr/bin/env bash
# Motor-removal study with the data-driven (functional) motor subspace.
# Same settings as the 9-scenario study (fast profile, 15 epochs, last-epoch test),
# so results/paper/{all,prepress_all} are the baselines. Projectors come from
# scripts_mac/run_functional_projectors.sh (train split only). Resumable, and the
# guardian relaunches it after a crash (via active_queue.json).
set -uo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
D="$HOME/brain2qwerty_data"; OUT="$D/results/motor_func"; mkdir -p "$OUT"
LOGF="$OUT/queue.log"
cat > "$D/active_queue.json" <<JSON
{"name": "motor_func", "results": "$OUT", "script": "scripts_mac/run_motor_func.sh",
 "log": "$LOGF", "done": "MOTOR FUNC DONE"}
JSON
export BRAIN2QWERTY_STUDIES="$D/studies" BRAIN2QWERTY_CACHE="$D/cache" PYTORCH_ENABLE_MPS_FALLBACK=1
export BRAIN2QWERTY_PROFILE=fast BRAIN2QWERTY_EPOCHS=15
export BRAIN2QWERTY_PROJECTOR_DIR="$D/localization/projectors_func"
while pgrep -f "brain2qwerty_v1.main train" >/dev/null; do sleep 60; done
caffeinate -i -s -w $$ &

# name | env assignments  (K chosen from the held-out linear check)
K="${K:-10}"
RUNS=(
  "mfunc_$K|BRAIN2QWERTY_PROJECTION=mfunc_$K"                                      # main
  "rand_$K|BRAIN2QWERTY_PROJECTION=rand_$K"                                        # matched control
  "prepress_mfunc_$K|BRAIN2QWERTY_PROJECTION=mfunc_$K BRAIN2QWERTY_WINDOW=-0.5,0.5" # no post-press feedback either
  "mfunc_20|BRAIN2QWERTY_PROJECTION=mfunc_20"                                      # dose-response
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
python paper/collect_results.py "$OUT" paper/results/motor_func
echo "[$(date +%T)] MOTOR FUNC DONE"
