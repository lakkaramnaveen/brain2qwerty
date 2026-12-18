#!/usr/bin/env python3
"""How many labelled keystrokes does it take to recalibrate the motor code?

For each recording B, the 10-pattern motor code (whitener + per-key evoked
subspace, as in functional_projectors.py) is rebuilt from only the first n
training keystrokes of B, in time order (n = 50 ... all). The keep-only
operator is then evaluated as before: shrinkage-LDA trained on all of B's
training windows, tested on B's val+test windows. That isolates the code's
calibration cost from the decoder's. Keys need >= 3 presses to contribute
(the original used >= 10; ``all`` here uses 3 too, for a like-for-like curve).

``pooled_n``: the code is built from all training keystrokes of another day's
recording A (the same source as the cross-session GPU run,
xsess_projector_sources.json) plus the first n of B, pooled in cache units.
``pooled_0`` is A alone, re-estimated.

Usage: calib_budget_check.py --out FILE [--subjects S2,S3]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from functional_projectors import PERI, TEMPLATE_DIR, finish, lda_acc, project, windows  # noqa: E402

BUDGETS = (50, 100, 200, 400, 800, None)
K, MIN_N = 10, 3


def code(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    Xf = finish(X)
    C = np.einsum("nit,njt->ij", Xf, Xf) / (Xf.shape[0] * Xf.shape[2])
    C = 0.9 * C + 0.1 * np.trace(C) / len(C) * np.eye(len(C))
    ev_, V = np.linalg.eigh(C)
    W, Winv = (V / np.sqrt(ev_)) @ V.T, (V * np.sqrt(ev_)) @ V.T
    cols = [np.sqrt((y == b).sum()) * (W @ Xf[y == b].mean(0)[:, PERI])
            for b in np.unique(y) if (y == b).sum() >= MIN_N]
    U = np.linalg.svd(np.concatenate(cols, 1), full_matrices=False)[0][:, :K]
    return Winv @ U @ U.T @ W


def main() -> None:
    ap = argparse.ArgumentParser()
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
    src = json.loads((Path(__file__).resolve().parents[1] / "paper/results/localization/xsess_projector_sources.json").read_text())
    recs = {}
    for meg in base._event_types_helper.extract(ev[ev.type == "Meg"]):
        t = dict(kv.split("=", 1) for kv in meg.timeline.split(":", 1)[1].split(","))
        if want is None or t["subject"] in want:
            recs[keyer.recording_key(meg.timeline)] = (meg, t)
    cache: dict[str, tuple] = {}

    def load(key):
        if key not in cache:
            meg, _ = recs[key]
            ta = next(base._get_data([meg])).with_start(meg.start)
            k_ev = ev[(ev.type == "Keystroke") & (ev.timeline == meg.timeline)].sort_values("start")
            X, ok = windows(np.asarray(ta.data, dtype=np.float64), ta.start, k_ev.start.values)
            y, split = k_ev.button.values[ok], k_ev.split.values[ok]
            cache[key] = (X, y, split == "train", np.isin(split, ["val", "test"]), list(ta.ch_names))
        return cache[key]

    rows = []
    for key in sorted(recs, key=lambda k: (recs[k][1]["subject"], k)):
        t0 = time.time()
        X, y, tr, te, names = load(key)
        if tr.sum() < 300 or te.sum() < 50:
            continue
        Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
        res = {"subject": recs[key][1]["subject"], "key": key, "n_train": int(tr.sum())}

        def score(P):
            return lda_acc(project(P, Xtr), ytr, project(P, Xte), yte)

        for n in BUDGETS:
            if n is not None and n > len(ytr):
                continue
            m = slice(None) if n is None else slice(0, n)
            res[str(n or "all")] = score(code(Xtr[m], ytr[m]))
        a = src.get(key, {}).get("source")
        if a in recs:
            XA, yA, trA, _, namesA = load(a)
            if namesA == names:
                res["source"], res["source_kind"] = a, src[key]["kind"]
                for n in (0, 50, 100, 200, 400):
                    if n > len(ytr):
                        continue
                    res[f"pooled_{n}"] = score(code(np.concatenate([XA[trA], Xtr[:n]]),
                                                    np.concatenate([yA[trA], ytr[:n]])))
        rows.append(res)
        print(key, {k: round(v, 3) for k, v in res.items() if isinstance(v, float)},
              f"{time.time() - t0:.0f}s", flush=True)
        args.out.write_text(json.dumps(rows, indent=1))
        for k_ in [k_ for k_ in cache if recs[k_][1]["subject"] != res["subject"]]:
            del cache[k_]


if __name__ == "__main__":
    main()
