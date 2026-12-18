#!/usr/bin/env python3
"""Cross-session keep-only projectors, for the GPU transfer test.

Each recording B gets the ``mkeep_k`` operator built on another recording A of
the same participant from a *different session* (day), preferring the same
block number. Where a participant has no other session with identical
channels, A is the other block of the same session (listed in meta.json).
The file is written under B's key, so ProjectedMegExtractor picks it up.

Usage: build_transfer_projectors.py --src projectors_keep --out projectors_xsess --k 10
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--k", type=int, default=10)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    idx = json.loads((args.src / "index.json").read_text())
    subj = defaultdict(list)
    for k, key in idx.items():
        s, sess, blk = k.split("|")
        f = args.src / f"{key}.npz"
        if f.exists():
            with np.load(f) as z:
                subj[s].append(dict(sess=sess, blk=blk, key=key, ch=list(map(str, z["ch_names"]))))
    meta = {}
    for recs in subj.values():
        for b in recs:
            same_ch = [a for a in recs if a["key"] != b["key"] and a["ch"] == b["ch"]]
            other = [a for a in same_ch if a["sess"] != b["sess"]]
            pool, kind = (other, "other_session") if other else (same_ch, "other_block")
            if not pool:
                continue
            a = sorted(pool, key=lambda a: (a["blk"] != b["blk"], a["key"]))[0]
            name = f"mkeep_{args.k}"
            with np.load(args.src / f"{a['key']}.npz") as z:
                np.savez(args.out / f"{b['key']}.npz", ch_names=z["ch_names"], **{f"xkeep_{args.k}": z[name]})
            meta[b["key"]] = {"source": a["key"], "kind": kind}
    shutil.copy(args.src / "index.json", args.out / "index.json")
    (args.out / "meta.json").write_text(json.dumps(meta, indent=1))
    kinds = [m["kind"] for m in meta.values()]
    print(len(meta), "recordings;", {k: kinds.count(k) for k in set(kinds)})


if __name__ == "__main__":
    main()
