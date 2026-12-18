#!/usr/bin/env python3
"""Map each study timeline (subject|session|task) to its projector key.

The key is ``<subject dir>_<session dir>_<file stem>`` of the recording's FIF
(the same path in studies/ and in archive500/). Written to OUT/index.json and
read by brain2qwerty_v1.motor_projection.

Usage: projector_index.py OUT_DIR
"""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from studies.spanishbcbl import Pinet2024Meg  # noqa: E402

out = Path(sys.argv[1])
study = Pinet2024Meg(path=os.environ.get(
    "BRAIN2QWERTY_STUDIES", str(Path.home() / "brain2qwerty_data" / "studies")))
index, missing = {}, []
for r in study._get_all_files().itertuples():
    p = Path(r.raw)
    key = f"{p.parts[-3]}_{p.parts[-2]}_{p.stem}"
    index[f"{r.subject}|{r.session}|{r.task}"] = key
    if not (out / f"{key}.npz").exists():
        missing.append(key)
(out / "index.json").write_text(json.dumps(index, indent=1, sort_keys=True))
print(f"{len(index)} timelines indexed; projectors missing for {len(missing)}: {missing}")
