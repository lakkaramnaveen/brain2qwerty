#!/usr/bin/env bash
# Per-recording motor/control projectors for BRAIN2QWERTY_PROJECTION (CPU only).
cd "$(dirname "$0")/.."; source .venv/bin/activate
OUT="$HOME/brain2qwerty_data/localization/projectors"; mkdir -p "$OUT"
JOBS="${JOBS:-3}"
ls "$HOME"/brain2qwerty_data/archive500/MEG/FIF/*/*/*.fif | while read -r f; do
  s=$(echo "$f" | awk -F/ '{print $(NF-2)"_"$(NF-1)"_"$NF}' | sed 's/.fif$//')
  [ -f "$OUT/$s.npz" ] && continue
  echo "$f $s"
done | xargs -P "$JOBS" -L 1 sh -c 'OMP_NUM_THREADS=3 nice -n 10 python -W ignore \
  source_localization/build_projectors.py --raw "$0" --out "'"$OUT"'/$1.npz" > "'"$OUT"'/$1.log" 2>&1 \
  || echo "FAILED $1"'
BRAIN2QWERTY_STUDIES="$HOME/brain2qwerty_data/studies" PYTHONPATH=. python -W ignore source_localization/projector_index.py "$OUT"
echo "PROJECTORS DONE: $(ls "$OUT"/*.npz | wc -l) npz"
