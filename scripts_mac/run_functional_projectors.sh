#!/usr/bin/env bash
# Functional motor-subspace projectors + linear held-out check, all subjects (CPU).
cd "$(dirname "$0")/.."; source .venv/bin/activate
D="$HOME/brain2qwerty_data"; OUT="${OUT:-$D/localization/projectors_func}"; mkdir -p "$OUT"  # extra args (e.g. --keep) go to the builder
export BRAIN2QWERTY_STUDIES="$D/studies" BRAIN2QWERTY_CACHE="$D/cache" PYTHONPATH=. OMP_NUM_THREADS=4
G1=S1,S2,S3,S4,S5,S6,S7,S8; G2=S9,S10,S11,S12,S13,S14,S15,S16; G3=S17,S18,S19,S20,S21,S22,S23,S24,S25
for g in $G1 $G2 $G3; do
  nice -n 10 python -W ignore source_localization/functional_projectors.py --out "$OUT" --subjects "$g" "$@" \
    > "$OUT/log_${g//,/-}.txt" 2>&1 &
done
wait
python - "$OUT" <<'PY'
import json, sys, glob, numpy as np
r = {}
for f in glob.glob(sys.argv[1] + "/check_*.json"): r.update(json.load(open(f)))
json.dump(r, open(sys.argv[1] + "/check_all.json", "w"), indent=1)
names = list(next(iter(r.values()))["heldout_key_acc"])
print(len(r), "recordings")
for n in names:
    v = [x["heldout_key_acc"][n] for x in r.values() if n in x["heldout_key_acc"]]
    print(f"{n:16s} mean {np.mean(v):.4f}  sd {np.std(v):.4f}  n {len(v)}")
PY
echo "FUNC DONE: $(ls "$OUT"/*.npz | wc -l) npz"
