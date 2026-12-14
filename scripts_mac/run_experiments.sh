#!/usr/bin/env bash
# Research experiments on Apple Silicon (MPS). Usage:
#   scripts_mac/run_experiments.sh baseline      # all sensors, all subjects
#   scripts_mac/run_experiments.sh regions       # all vs no_motor vs language vs motor
#   scripts_mac/run_experiments.sh scaling       # CER vs amount of training data (fixed test)
#   scripts_mac/run_experiments.sh scaling_subjects  # CER vs number of subjects
# Set EPOCHS=... to shorten runs (default: paper's 300 with early stopping).
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export BRAIN2QWERTY_STUDIES="${BRAIN2QWERTY_STUDIES:-$HOME/brain2qwerty_data/studies}"
export BRAIN2QWERTY_CACHE="${BRAIN2QWERTY_CACHE:-$HOME/brain2qwerty_data/cache}"
export PYTORCH_ENABLE_MPS_FALLBACK=1
[ -n "${EPOCHS:-}" ] && export BRAIN2QWERTY_EPOCHS="$EPOCHS"
# Sweeps default to the fast profile (same for every condition => fair comparison).
case "${1:-baseline}" in regions|scaling|scaling_subjects) export BRAIN2QWERTY_PROFILE="${PROFILE:-fast}";; esac

run() { echo ">>> sensors=${BRAIN2QWERTY_SENSORS:-all} subjects=${BRAIN2QWERTY_SUBJECTS:-all}"; python -m brain2qwerty_v1.main train; }

case "${1:-baseline}" in
  baseline) run ;;
  regions)
    for r in all no_motor language motor; do BRAIN2QWERTY_SENSORS=$r run; done ;;
  scaling)  # fixed test set, growing fraction of training sentences
    for f in 0.1 0.25 0.5 1.0; do BRAIN2QWERTY_TRAIN_FRACTION=$f run; done ;;
  scaling_subjects)
    ALL=(S1 S2 S3 S4 S5 S6 S7 S8 S9 S10 S11 S12 S14 S15 S16 S17 S18 S19 S20 S21 S22 S23 S24 S25)
    for n in 3 6 12 24; do
      BRAIN2QWERTY_SUBJECTS=$(IFS=,; echo "${ALL[*]:0:$n}") run
    done ;;
  *) echo "unknown experiment: $1"; exit 1 ;;
esac
