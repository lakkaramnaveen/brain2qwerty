"""Print the newest intact Lightning checkpoint under a run dir (nothing if none).

A checkpoint cut off by a power loss mid-write has no zip central directory, so
zipfile refuses it and the next-newest one (e.g. best.ckpt) is used instead.
"""

import sys
import zipfile
from pathlib import Path

ckpts = sorted(Path(sys.argv[1]).rglob("*.ckpt"), key=lambda p: p.stat().st_mtime, reverse=True)
for p in ckpts:
    try:
        with zipfile.ZipFile(p) as z:
            if any(n.endswith("data.pkl") for n in z.namelist()):
                print(p)
                break
    except (zipfile.BadZipFile, OSError):
        print(f"skipping damaged checkpoint {p}", file=sys.stderr)
