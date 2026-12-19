#!/usr/bin/env python3
"""Head-position correction for cross-session transfer of the motor code (linear check).

What carries the key information in a keep-only operator is its *filters*
F_A = U_A^T W_A (k x channels, on A's cache units). Applied to recording B, they
see B's fields, measured with B's head position. The SSS (multipole) mapping
expresses B's fields as those of the same head-fixed sources at A's head position:

    M_BA = I + C_A^-1 (S_in(A) - S_in(B)) [C_B S(B)]^+_in C_B

(only the internal, brain part is moved; noise and residual pass through, so a
zero head shift gives the identity)

S is the Maxwell basis (internal order 8, external 3) of each recording's
sensors in **head** coordinates about one fixed head-frame origin. C is the coil
scale (mags x100). Cache units are physical / IQR (RobustScaler), so the
corrected filters on B's cache units are F_A D_A^-1 M_BA D_B. Dead or flat
channels (scale > 30x off their type's median) are left out. The operator is the
orthogonal projector onto the filters' row space (the LDA sees the same
information as with the oblique operator).

Shrinkage-LDA key accuracy within B (train -> val+test) for:

- ``own``       B's own motor code
- ``as_is``     A's operator unchanged (as in transfer_check / xkeep)
- ``units``     A's filters with the unit (IQR) change only, no head correction
- ``headcorr``  A's filters after the head-position mapping
- ``recenter``  A's whitened motor directions U_A with B's own whitener W_B
                (re-centring; uses B's covariance, not its key labels)
- ``random``    10 random whitened directions of B

for pairs A, B of the same participant on different days (and other blocks).

Usage: head_align_check.py --out FILE [--subjects S2,S3] [--k 10]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import mne
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from functional_projectors import N_BASE, PERI, TEMPLATE_DIR, finish, lda_acc, project, windows  # noqa: E402,F401

ARCHIVE = Path.home() / "brain2qwerty_data/archive500/MEG/FIF"
ORIGIN = (0.0, 0.0, 0.04)  # head frame, m: same sources for every recording


def fif_for(key: str) -> Path:
    for f in glob.glob(str(ARCHIVE / "*/*/*.fif")):
        p = Path(f)
        if f"{p.parts[-3]}_{p.parts[-2]}_{p.stem}" == key:
            return p
    raise FileNotFoundError(key)


def sss_basis(info: mne.Info, names: list[str]) -> tuple[np.ndarray, int, np.ndarray]:
    info = mne.pick_info(info, [info.ch_names.index(n) for n in names])
    with info._unlock():
        info["bads"] = []
        info["projs"] = []
    S, _, _, n_in = mne.preprocessing.compute_maxwell_basis(
        info, origin=ORIGIN, int_order=8, ext_order=3, coord_frame="head",
        regularize=None, bad_condition="ignore", verbose="ERROR")
    coil = np.where(np.array(info.get_channel_types()) == "mag", 100.0, 1.0)
    return S, n_in, coil


def whitener(Xtr: np.ndarray):
    Xf = finish(Xtr)
    C = np.einsum("nit,njt->ij", Xf, Xf) / (Xf.shape[0] * Xf.shape[2])
    C = 0.9 * C + 0.1 * np.trace(C) / len(C) * np.eye(len(C))
    ev_, V = np.linalg.eigh(C)
    return (V / np.sqrt(ev_)) @ V.T, (V * np.sqrt(ev_)) @ V.T


def motor_U(W, Xtr, ytr, k):
    Xf = finish(Xtr)
    cols = []
    for b in np.unique(ytr):
        m = ytr == b
        if m.sum() >= 10:
            cols.append(np.sqrt(m.sum()) * (W @ Xf[m].mean(0)[:, PERI]))
    return np.linalg.svd(np.concatenate(cols, 1), full_matrices=False)[0][:, :k]


def orth(F: np.ndarray) -> np.ndarray:
    """Orthogonal projector onto the row space of the filters F (k x n)."""
    Q = np.linalg.qr(F.T)[0]
    return Q @ Q.T


def good_channels(iqr: np.ndarray, coil: np.ndarray) -> np.ndarray:
    """Exclude flat/dead channels (scale far from the median of their type)."""
    g = np.ones(len(iqr), bool)
    for c in np.unique(coil):
        m = coil == c
        med = np.median(iqr[m])
        g[m] = (iqr[m] > med / 30) & (iqr[m] < med * 30)
    return g


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--subjects", default="")
    ap.add_argument("--k", type=int, default=10)
    args = ap.parse_args()
    k = args.k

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
                                  **{kk: v for kk, v in base.model_dump().items() if kk != "name"})
    want = set(args.subjects.split(",")) if args.subjects else None
    by_subj = defaultdict(list)
    for meg in base._event_types_helper.extract(ev[ev.type == "Meg"]):
        t = dict(kv.split("=", 1) for kv in meg.timeline.split(":", 1)[1].split(","))
        if want is None or t["subject"] in want:
            by_subj[t["subject"]].append((meg, t))

    rows = []
    for subj, recs in sorted(by_subj.items()):
        if len({t["session"] for _, t in recs}) < 2:
            continue
        t0 = time.time()
        rec = {}
        for meg, t in recs:
            key = keyer.recording_key(meg.timeline)
            ta = next(base._get_data([meg])).with_start(meg.start)
            names = list(ta.ch_names)
            k_ev = ev[(ev.type == "Keystroke") & (ev.timeline == meg.timeline)]
            X, ok = windows(np.asarray(ta.data, dtype=np.float64), ta.start, k_ev.start.values)
            y, split = k_ev.button.values[ok], k_ev.split.values[ok]
            tr, te = split == "train", np.isin(split, ["val", "test"])
            if tr.sum() < 300 or te.sum() < 50:
                continue
            with np.load(TEMPLATE_DIR / f"{key}.npz") as z:
                zn = list(map(str, z["ch_names"]))
                iqr = z["iqr"][[zn.index(n) for n in names]].astype(np.float64)
            info = mne.io.read_info(fif_for(key), verbose="ERROR")
            S, n_in, coil = sss_basis(info, names)
            W, Winv = whitener(X[tr])
            U = motor_U(W, X[tr], y[tr], k)
            R = np.linalg.qr(np.random.default_rng(0).standard_normal((len(names), k)))[0]
            rec[key] = dict(X=X, y=y, tr=tr, te=te, sess=t["session"], names=names, iqr=iqr,
                            good=good_channels(iqr, coil),
                            S=S, n_in=n_in, coil=coil, W=W, Winv=Winv, U=U, R=R,
                            shift_mm=info["dev_head_t"]["trans"][:3, 3] * 1000)
        keys = sorted(rec)

        def acc(B, P):
            return lda_acc(project(P, B["X"][B["tr"]]), B["y"][B["tr"]],
                           project(P, B["X"][B["te"]]), B["y"][B["te"]])

        for b in keys:
            B = rec[b]
            base_row = dict(subject=subj, B=b)
            rows.append(dict(base_row, A=b, kind="own", acc=acc(B, B["Winv"] @ B["U"] @ B["U"].T @ B["W"])))
            rows.append(dict(base_row, A=b, kind="random", acc=acc(B, B["Winv"] @ B["R"] @ B["R"].T @ B["W"])))
            for a in keys:
                A = rec[a]
                if a == b or A["names"] != B["names"]:
                    continue
                rel = "other_session" if A["sess"] != B["sess"] else "other_block"
                shift = float(np.linalg.norm(A["shift_mm"] - B["shift_mm"]))
                F_A = A["U"].T @ A["W"]                        # A's filters, on A cache units
                good = A["good"] & B["good"]
                FA = F_A * good[None, :]
                # fields seen at B's head position -> the same sources at A's head position
                Sb = B["coil"][:, None] * B["S"]
                pinv_b = np.zeros((B["S"].shape[1], len(good)))
                pinv_b[:, good] = np.linalg.pinv(Sb[good])
                # move only the internal (brain) part; noise and residual pass through,
                # so a zero head shift gives the identity
                dS = (A["coil"][:, None] * A["S"][:, : A["n_in"]]) - Sb[:, : B["n_in"]]
                M_BA = np.eye(len(good)) + (dS @ pinv_b[: B["n_in"]] * B["coil"][None, :]) / A["coil"][:, None]
                unit = B["iqr"][None, :] / A["iqr"][:, None]   # D_A^-1 (.) D_B
                F_units = FA @ (np.eye(len(good)) * unit) * good[None, :]
                F_corr = FA @ (M_BA * unit) * good[None, :]
                for kind, P in (("as_is", A["Winv"] @ A["U"] @ A["U"].T @ A["W"]),
                                ("units", orth(F_units)), ("headcorr", orth(F_corr)),
                                # Riemannian-style re-centring: A's whitened motor directions,
                                # B's own whitener (B's covariance only, no key labels)
                                ("recenter", orth(A["U"].T @ B["W"]))):
                    rows.append(dict(base_row, A=a, kind=f"{rel}:{kind}", shift_mm=shift, acc=acc(B, P)))
        print(subj, f"{len(keys)} recordings, {time.time() - t0:.0f}s", flush=True)
        args.out.write_text(json.dumps(rows, indent=1))
    summ = {}
    for kind in sorted({r["kind"] for r in rows}):
        v = [r["acc"] for r in rows if r["kind"] == kind]
        summ[kind] = {"mean": round(float(np.mean(v)), 4), "n": len(v)}
    args.out.write_text(json.dumps({"k": k, "summary": summ, "pairs": rows}, indent=1))
    print("SUMMARY", json.dumps(summ))


if __name__ == "__main__":
    main()
