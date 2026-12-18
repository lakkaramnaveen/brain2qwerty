#!/usr/bin/env python3
"""Cross-session keep-only projectors with the channel-scale (unit) correction.

Like build_transfer_projectors.py (recording B gets the motor operator of
another day's recording A), but A's operator is applied to B's data converted
into A's cache units: P_B = P_A diag(iqr_B / iqr_A), with dead/flat channels
(scale > 30x off their type's median in A or B) zeroed. Needs only B's channel
scales (no labels). The linear check (head_align_check.py, ``units``) raised
cross-day held-out key accuracy from 0.286 to 0.304.

Usage: build_units_projectors.py --src projectors_keep --scales projectors --sources xsess.json --out DIR
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np


def scales(d: Path, key: str, names: list[str]) -> np.ndarray:
    with np.load(d / f"{key}.npz") as z:
        zn = list(map(str, z["ch_names"]))
        return z["iqr"][[zn.index(n) for n in names]].astype(np.float64)


def good(iqr: np.ndarray, names: list[str]) -> np.ndarray:
    mag = np.array([n.endswith("1") for n in names])  # Neuromag: MEGxxx1 = magnetometer
    g = np.ones(len(iqr), bool)
    for m in (mag, ~mag):
        med = np.median(iqr[m])
        g[m] = (iqr[m] > med / 30) & (iqr[m] < med * 30)
    return g


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--scales", type=Path, required=True)
    ap.add_argument("--sources", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--k", type=int, default=10)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    meta = json.loads(args.sources.read_text())
    for b, m in meta.items():
        a = m["source"]
        with np.load(args.src / f"{a}.npz") as z:
            names = list(map(str, z["ch_names"]))
            P = z[f"mkeep_{args.k}"].astype(np.float64)
        ia, ib = scales(args.scales, a, names), scales(args.scales, b, names)
        g = good(ia, names) & good(ib, names)
        Pb = P * np.where(g, ib / ia, 0.0)[None, :]
        np.savez(args.out / f"{b}.npz", ch_names=np.array(names), **{f"ukeep_{args.k}": Pb.astype(np.float32)})
    shutil.copy(args.src / "index.json", args.out / "index.json")
    shutil.copy(args.sources, args.out / "meta.json")
    print(len(meta), "projectors written to", args.out)


if __name__ == "__main__":
    main()
