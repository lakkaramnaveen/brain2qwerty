#!/usr/bin/env python3
"""Data-driven ("functional") motor-subspace projectors, with a linear check.

The template lead-field projection does not selectively remove the keystroke
motor response (paper/results/localization/keystroke_localizer.md). This builds
the subspace from the data instead, per recording, in the training cache's own
units:

1. Windows exactly as the network sees them (cache, keystroke-locked
   -0.2..0.3 s at 50 Hz, baseline -0.2..0, clamp 5), training sentences only.
2. Noise model C = covariance of those training windows (shrunk); W = C^-1/2.
3. Per-key evoked averages in the peri-press window -0.1..+0.1 s (motor
   execution + somatosensory; before on-screen visual feedback), whitened,
   weighted by sqrt(n_key); U_k = their top-k left singular vectors.
4. ``mfunc_k``:  P = W^-1 (I - U_k U_k^T) W  (annihilates the k patterns);
   ``rand_k``:   same with k random orthonormal whitened directions (seeded per
   recording), the dimension-matched control.
   Rows are rescaled by 1 / IQR(P x) on the recording, as in build_projectors.
   With ``--keep``: ``mkeep_k`` = W^-1 U_k U_k^T W keeps only the k patterns
   (sufficiency test) and ``rkeep_k`` keeps k random whitened directions.

Check, before any GPU time: a shrinkage-LDA key classifier per recording,
trained on training windows and tested on val+test windows, for no projection,
mfunc_k, rand_k and the template motor_20 / control_20. ``mfunc`` should cut
held-out key accuracy far more than ``rand``. Whatever survives mfunc is key
information outside the peri-press keystroke-evoked subspace.

Usage: functional_projectors.py --out DIR [--subjects S2,S3] [--ks 5,10,20]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

FREQ, START, N_T, N_BASE, CLAMP = 50.0, -0.2, 25, 10, 5.0  # 0.5 s windows, as trained
PERI = slice(5, 15)  # -0.1 .. +0.1 s
TEMPLATE_DIR = Path.home() / "brain2qwerty_data/localization/projectors"


def windows(data: np.ndarray, t0: float, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    idx = np.round((times + START - t0) * FREQ).astype(int)
    ok = (idx >= 0) & (idx + N_T <= data.shape[1])
    X = np.stack([data[:, i:i + N_T] for i in idx[ok]]).astype(np.float64)
    return X, ok


def finish(X: np.ndarray) -> np.ndarray:
    """Baseline then clamp, as the extractor does (after the projection)."""
    X = X - X[:, :, :N_BASE].mean(2, keepdims=True)
    return np.clip(X, -CLAMP, CLAMP)


def project(P: np.ndarray, X: np.ndarray) -> np.ndarray:
    return np.einsum("ij,njt->nit", P, X)


def iqr_rows(P: np.ndarray, data: np.ndarray) -> np.ndarray:
    q75, q25 = np.percentile(P @ data[:, ::5], [75, 25], axis=1)
    r = q75 - q25
    r[r == 0] = 1.0
    return r


def lda_acc(Xtr, ytr, Xte, yte) -> float:
    def feats(X):  # 5 time bins of 100 ms over the whole window
        X = finish(X)
        return X.reshape(len(X), X.shape[1], 5, 5).mean(3).reshape(len(X), -1)
    clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    clf.fit(feats(Xtr), ytr)
    return float((clf.predict(feats(Xte)) == yte).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--subjects", default="")
    ap.add_argument("--ks", default="5,10,20")
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--keep", action="store_true", help="build mkeep_k/rkeep_k instead")
    args = ap.parse_args()
    ks = [int(k) for k in args.ks.split(",")]
    args.out.mkdir(parents=True, exist_ok=True)

    import studies  # noqa: F401
    from brain2qwerty_v1.config.xp_config import apply_local_overrides, experiment_config
    from brain2qwerty_v1.main import Data
    from brain2qwerty_v1.motor_projection import ProjectedMegExtractor

    os.environ.pop("BRAIN2QWERTY_PROJECTION", None)
    os.environ.pop("BRAIN2QWERTY_SUBJECTS", None)  # splits as in the full study
    data = Data(**apply_local_overrides(experiment_config())["data"])
    ev = data.build_events()
    base = data.neuro
    keyer = ProjectedMegExtractor(projection="ssp_0", projector_dir=str(TEMPLATE_DIR),
                                  **{k: v for k, v in base.model_dump().items() if k != "name"})
    subjects = set(args.subjects.split(",")) if args.subjects else None
    megs = base._event_types_helper.extract(ev[ev.type == "Meg"])
    report = {}
    for meg in megs:
        t = dict(kv.split("=", 1) for kv in meg.timeline.split(":", 1)[1].split(","))
        if subjects and t["subject"] not in subjects:
            continue
        key = keyer.recording_key(meg.timeline)
        t_start = time.time()
        ta = next(base._get_data([meg])).with_start(meg.start)
        X_all = np.asarray(ta.data, dtype=np.float64)
        names = list(ta.ch_names)
        k_ev = ev[(ev.type == "Keystroke") & (ev.timeline == meg.timeline)]
        X, ok = windows(X_all, ta.start, k_ev.start.values)
        y, split = k_ev.button.values[ok], k_ev.split.values[ok]
        tr, te = split == "train", np.isin(split, ["val", "test"])
        if tr.sum() < 300 or te.sum() < 50:
            print("skip", key, int(tr.sum()), int(te.sum()), flush=True)
            continue
        Xtr = finish(X[tr])
        C = np.einsum("nit,njt->ij", Xtr, Xtr) / (Xtr.shape[0] * Xtr.shape[2])
        C = 0.9 * C + 0.1 * np.trace(C) / len(C) * np.eye(len(C))  # shrinkage
        ev_, V = np.linalg.eigh(C)
        W, Winv = (V / np.sqrt(ev_)) @ V.T, (V * np.sqrt(ev_)) @ V.T
        cols = []
        for b in np.unique(y[tr]):
            m = y[tr] == b
            if m.sum() >= 10:
                cols.append(np.sqrt(m.sum()) * (W @ Xtr[m].mean(0)[:, PERI]))
        U = np.linalg.svd(np.concatenate(cols, 1), full_matrices=False)[0]
        rng = np.random.default_rng(abs(hash(key)) % 2**32)
        R = np.linalg.qr(rng.standard_normal((len(C), max(ks))))[0]
        ops, sv_frac = {}, {}
        S = np.linalg.svd(np.concatenate(cols, 1), compute_uv=False) ** 2
        for k in ks:
            pairs = (("mkeep", U[:, :k]), ("rkeep", R[:, :k])) if args.keep else \
                (("mfunc", U[:, :k]), ("rand", R[:, :k]))
            for name, B in pairs:
                keep = B @ B.T
                P = Winv @ (keep if args.keep else np.eye(len(C)) - keep) @ W
                ops[f"{name}_{k}"] = (P / iqr_rows(P, X_all)[:, None]).astype(np.float32)
            sv_frac[k] = round(float(S[:k].sum() / S.sum()), 3)
        np.savez(args.out / f"{key}.npz", ch_names=np.array(names), meta=json.dumps(
            {"timeline": meg.timeline, "n_train": int(tr.sum()), "peri_evoked_energy_topk": sv_frac}),
            **ops)
        res = {"n_train": int(tr.sum()), "n_test": int(te.sum()), "peri_evoked_energy_topk": sv_frac}
        if not args.no_check:
            vals, cnt = np.unique(y[tr], return_counts=True)
            acc = {"majority": float((y[te] == vals[cnt.argmax()]).mean()),
                   "none": lda_acc(X[tr], y[tr], X[te], y[te])}
            for name, P in ops.items():
                acc[name] = lda_acc(project(P, X[tr]), y[tr], project(P, X[te]), y[te])
            tpl = TEMPLATE_DIR / f"{key}.npz"
            if tpl.exists():
                with np.load(tpl) as z:
                    order = [list(map(str, z["ch_names"])).index(n) for n in names]
                    for name in ("motor_20", "control_20"):
                        P = z[name][np.ix_(order, order)].astype(np.float64)
                        acc[f"tpl_{name}"] = lda_acc(project(P, X[tr]), y[tr], project(P, X[te]), y[te])
            res["heldout_key_acc"] = {k_: round(v, 4) for k_, v in acc.items()}
        res["sec"] = round(time.time() - t_start, 1)
        report[key] = res
        print(key, json.dumps(res.get("heldout_key_acc", {})), flush=True)
        (args.out / f"check_{args.subjects.replace(',', '-') or 'all'}.json").write_text(json.dumps(report, indent=1))
    shutil.copy(TEMPLATE_DIR / "index.json", args.out / "index.json")
    if report and not args.no_check:
        names = next(iter(report.values()))["heldout_key_acc"].keys()
        summ = {n: float(np.mean([r["heldout_key_acc"][n] for r in report.values()
                                  if n in r["heldout_key_acc"]])) for n in names}
        print("MEAN held-out key accuracy:", json.dumps({k: round(v, 4) for k, v in summ.items()}))


if __name__ == "__main__":
    main()
