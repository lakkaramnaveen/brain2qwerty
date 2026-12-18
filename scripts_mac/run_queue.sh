#!/usr/bin/env bash
# Full-data experiment queue for the paper (fast profile, fixed epoch budget).
# Waits for stream_pipeline.py to finish all subjects, verifies the complete
# cache, then trains each scenario; analysis of run k (CPU) overlaps training of
# run k+1 (GPU). Resumable: a scenario with results/<name>/analysis.json is skipped.
set -uo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
D="$HOME/brain2qwerty_data"
export BRAIN2QWERTY_STUDIES="$D/studies" BRAIN2QWERTY_CACHE="$D/cache" PYTORCH_ENABLE_MPS_FALLBACK=1
export BRAIN2QWERTY_PROFILE=fast BRAIN2QWERTY_EPOCHS="${EPOCHS:-15}"
N_SUBJECTS=24

until [ "$(python -c "import json;print(len(json.load(open('$D/pipeline_state.json'))['done']))")" -ge $N_SUBJECTS ]; do
  sleep 120
done
while pgrep -f "brain2qwerty_v1.main train" >/dev/null; do sleep 60; done  # one GPU job at a time
echo "[$(date +%T)] all subjects cached; verifying full cache"
python -m brain2qwerty_v1.main cache || { echo "full cache verification FAILED"; exit 1; }
python -m brain2qwerty_v1.scripts.export_sentences --out "$D/lm/train_all.txt"

# name | env assignments
SCENARIOS=(
  "all|BRAIN2QWERTY_SENSORS=all"
  "no_motor|BRAIN2QWERTY_SENSORS=no_motor"
  "language|BRAIN2QWERTY_SENSORS=language"
  "motor|BRAIN2QWERTY_SENSORS=motor"
  "prepress_all|BRAIN2QWERTY_SENSORS=all BRAIN2QWERTY_WINDOW=-0.5,0.5"
  "prepress_no_motor|BRAIN2QWERTY_SENSORS=no_motor BRAIN2QWERTY_WINDOW=-0.5,0.5"
  "frac0.1|BRAIN2QWERTY_TRAIN_FRACTION=0.1"
  "frac0.25|BRAIN2QWERTY_TRAIN_FRACTION=0.25"
  "frac0.5|BRAIN2QWERTY_TRAIN_FRACTION=0.5"
)
analyze() {  # $1 scenario dir (top level)
  local pred; pred=$(find "$1" -name test_all_sentences.json | head -1)
  [ -n "$pred" ] || { echo "[$(date +%T)] NO PREDICTIONS for $1 (see train.log)"; return; }
  nice -n 10 python -m brain2qwerty_v1.scripts.analyze --input "$pred" \
    --train-sentences "$D/lm/train_all.txt" --lm-corpus "$D/lm/eswiki_02.parquet" \
    --workers 8 --out "$1/analysis.json" > "$1/analysis.log" 2>&1
  local ckpt; ckpt=$(find "$1" -name "best.ckpt" | head -1)
  [ -n "$ckpt" ] && python scripts_mac/export_weights.py "$ckpt" "$1/model_fp16.safetensors"
  find "$1" -name "*.ckpt" -delete  # 3-7 GB each; the ~0.5 GB weights file above is kept
  echo "[$(date +%T)] analyzed $1"
}
for s in "${SCENARIOS[@]}"; do
  name="${s%%|*}"; out="$D/results/paper/$name"
  [ -f "$out/analysis.json" ] && { echo "skip $name"; continue; }
  mkdir -p "$out"
  echo "[$(date +%T)] train $name"
  env ${s#*|} BRAIN2QWERTY_RESULTS="$out" python -m brain2qwerty_v1.main train > "$out/train.log" 2>&1
  analyze "$out" &
done
wait
python paper/collect_results.py "$D/results/paper" paper/results/full
python paper/make_tables.py paper/results/full
echo "[$(date +%T)] QUEUE DONE"
