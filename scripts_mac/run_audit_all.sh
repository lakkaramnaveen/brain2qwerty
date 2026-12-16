#!/usr/bin/env bash
# Motor-operator audit on every archived recording (CPU only; safe next to GPU training).
cd "$(dirname "$0")/.."; source .venv/bin/activate
OUT="$HOME/brain2qwerty_data/localization/audit"; mkdir -p "$OUT"
for f in "$HOME"/brain2qwerty_data/archive500/MEG/FIF/*/*/block*.fif; do
  s=$(echo "$f" | awk -F/ '{print $(NF-2)"_"$(NF-1)"_"$NF}' | sed 's/.fif$//')
  [ -f "$OUT/$s.json" ] && continue
  OMP_NUM_THREADS=4 nice -n 10 python -W ignore source_localization/motor_operator_audit.py \
    --raw "$f" --out "$OUT/$s.json" > "$OUT/$s.log" 2>&1 || echo "FAILED $s"
done
echo "AUDIT DONE"
