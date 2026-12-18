#!/usr/bin/env python3
"""Calibration transfer of the functional motor code (linear check, CPU only).

Does a motor subspace learned on one recording still carry the key information
in another recording of the same participant? For every ordered pair (A, B) of
recordings of a subject, the keep-only operator built on A (``mkeep_k`` from
projectors_keep*, training sentences of A only) is applied to B. A shrinkage-LDA
key classifier is trained on B's training windows and tested on B's val+test
windows, as in functional_projectors.py. Pairs are labelled:

- ``own``:            A == B (the original within-recording number)
- ``other_block``:    same session (day), other block
- ``other_session``:  another day
- ``random_own``:     rkeep_k of B (no motor information)

Usage: transfer_check.py --keep-dir DIR --k 10 --out FILE [--subjects S2,S3]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from functional_projectors import TEMPLATE_DIR, lda_acc, project, windows  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep-dir", type=Path, required=True)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--subjects", default="")
    args = ap.parse_args()

    import studies  # noqa: F401
    from brain2qwerty_v1.config.xp_config import apply_local_overrides, experiment_config
    from brain2qwerty_v1.main import Data
    from brain2qwerty_v1.motor_projection import ProjectedMegExtractor

    os.environ.pop("BRAIN2QWERTY_PROJECTION", None)
    os.environ.pop("BRAIN2QWERTY_SUBJECTS", None)
    data = Data(**apply_local_overrides(experiment_config())["data"])
    ev = data.build_events()
    base = data.neuro
    keyer = ProjectedMegExtractor(projection="ssp_0", projector_dir=str(TEMPLATE_DIR),
                                  **{k: v for k, v in base.model_dump().items() if k != "name"})
    want = set(args.subjects.split(",")) if args.subjects else None
    megs = base._event_types_helper.extract(ev[ev.type == "Meg"])
    by_subj = defaultdict(list)
    for meg in megs:
        t = dict(kv.split("=", 1) for kv in meg.timeline.split(":", 1)[1].split(","))
        if (want is None or t["subject"] in want) and (args.keep_dir / f"{keyer.recording_key(meg.timeline)}.npz").exists():
            by_subj[t["subject"]].append((meg, t))

    rows = []
    for subj, recs in sorted(by_subj.items()):
        if len(recs) < 2:
            continue
        t0 = time.time()
        rec = {}
        for meg, t in recs:
            key = keyer.recording_key(meg.timeline)
            ta = next(base._get_data([meg])).with_start(meg.start)
            X_all = np.asarray(ta.data, dtype=np.float64)
            k_ev = ev[(ev.type == "Keystroke") & (ev.timeline == meg.timeline)]
            X, ok = windows(X_all, ta.start, k_ev.start.values)
            y, split = k_ev.button.values[ok], k_ev.split.values[ok]
            tr, te = split == "train", np.isin(split, ["val", "test"])
            if tr.sum() < 300 or te.sum() < 50:
                continue
            with np.load(args.keep_dir / f"{key}.npz") as z:
                names = list(map(str, z["ch_names"]))
                ops = {n: z[n].astype(np.float64) for n in (f"mkeep_{args.k}", f"rkeep_{args.k}")}
            order = [names.index(n) for n in ta.ch_names]
            ops = {n: P[np.ix_(order, order)] for n, P in ops.items()}  # B's channel order
            rec[key] = dict(X=X, y=y, tr=tr, te=te, ops=ops, session=t["session"], ch=list(ta.ch_names))
        keys = sorted(rec)
        for b in keys:
            B = rec[b]
            Xtr, ytr, Xte, yte = B["X"][B["tr"]], B["y"][B["tr"]], B["X"][B["te"]], B["y"][B["te"]]
            rows.append(dict(subject=subj, A=b, B=b, kind="random_own",
                             acc=lda_acc(project(B["ops"][f"rkeep_{args.k}"], Xtr), ytr,
                                         project(B["ops"][f"rkeep_{args.k}"], Xte), yte)))
            for a in keys:
                A = rec[a]
                if A["ch"] != B["ch"]:
                    continue
                kind = "own" if a == b else ("other_block" if A["session"] == B["session"] else "other_session")
                P = A["ops"][f"mkeep_{args.k}"]
                rows.append(dict(subject=subj, A=a, B=b, kind=kind,
                                 acc=lda_acc(project(P, Xtr), ytr, project(P, Xte), yte)))
        print(subj, f"{len(keys)} recordings, {time.time() - t0:.0f}s", flush=True)
        args.out.write_text(json.dumps(rows, indent=1))

    summ = {}
    for kind in ("own", "other_block", "other_session", "random_own"):
        v = [r["acc"] for r in rows if r["kind"] == kind]
        if v:
            summ[kind] = {"mean": float(np.mean(v)), "sd": float(np.std(v)), "n": len(v)}
    args.out.write_text(json.dumps({"k": args.k, "summary": summ, "pairs": rows}, indent=1))
    print("SUMMARY", json.dumps(summ))


if __name__ == "__main__":
    main()
