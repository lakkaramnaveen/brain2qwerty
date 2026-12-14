#!/usr/bin/env bash
# Free disk space after feature extraction: build the full feature cache, then
# truncate every raw .fif to a zero-byte placeholder (filenames are kept because
# the study discovers recordings by name; data is then served from the cache).
# Re-download from HuggingFace if you ever need the raw signals again (e.g. to
# change the filter band or sampling rate, which invalidates the cache).
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export BRAIN2QWERTY_STUDIES="${BRAIN2QWERTY_STUDIES:-$HOME/brain2qwerty_data/studies}"
export BRAIN2QWERTY_CACHE="${BRAIN2QWERTY_CACHE:-$HOME/brain2qwerty_data/cache}"
FIF="$BRAIN2QWERTY_STUDIES/MEG/FIF"

echo ">>> building full feature cache (CPU-bound, run once)"
python -m brain2qwerty_v1.main cache

if [ "${1:-}" != "--yes" ]; then
  echo "Cache built. Re-run with --yes to truncate $(find "$FIF" -name '*.fif' -size +0 | wc -l) raw .fif files."
  exit 0
fi
echo ">>> truncating raw .fif files to placeholders"
find "$FIF" -name '*.fif' -size +0 -exec truncate -s 0 {} +
echo ">>> sanity check: loading data from cache only"
python -m brain2qwerty_v1.main cache
df -h "$FIF" | tail -1
