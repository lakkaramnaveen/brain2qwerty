#!/usr/bin/env python3
"""Build per-recording motor / control projectors for batch-time removal.

For one recording this saves, in the units of the training feature cache
(0.1-20 Hz, 50 Hz, per-channel RobustScaler), the rank-reducing operators

    P_s = diag(1 / IQR(P x)) P D,    P = W^+ (I - U_k U_k^T) W

where W is the ad-hoc noise whitener, U_k the top-k left singular vectors of
the whitened fixed-orientation gain of a source region (motor: BA4/BA6/BA1-3;
control: V1/V2/MT, both with a 10 mm buffer), D = diag(IQR(x)) the
recording's RobustScaler scale and x its 50 Hz sensor data. Applied to a cached
window x_s = (x - med) / IQR(x) this gives P x scaled by its own IQR: exactly
what the extractor would have produced from projected raw data, so all
conditions share one normalization (the median offset is a per-channel
constant that the extractor's baseline removes). P annihilates the k region
topographies.

The cache does not keep the scaler, so x is rebuilt from the 500 Hz archive
with the extractor's own steps (pick MEG, 0.1-20 Hz, resample to 50 Hz). Coregistration is fsaverage fitted to fiducials + head shape with a
uniform scale (1.9 mm mean error in the audit; works on all recordings).

Usage: build_projectors.py --raw ARCHIVE.fif --out OUT.npz
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import mne
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from motor_operator_audit import (  # noqa: E402
    CONTROL_LABELS,
    MOTOR_LABELS,
    coregs,
    energy,
    label_mask,
    scaled_model,
    whitener,
)

KS = (10, 20)
# Must match the MegExtractor config in brain2qwerty_v1/config/xp_config.py.
FILTER = (0.1, 20.0)
FREQUENCY = 50.0


def read_raw(path: Path) -> tuple[mne.io.Raw, bool]:
    try:
        return mne.io.read_raw_fif(path, preload=False, verbose="ERROR"), False
    except ValueError:  # Internal Active Shielding (subjects 23-25)
        return mne.io.read_raw_fif(path, preload=False, allow_maxshield=True, verbose="ERROR"), True


def feature_data(raw: mne.io.Raw) -> np.ndarray:
    """MEG data after the extractor's steps, before its scaler (channels x time)."""
    meg = raw.copy().pick("meg").load_data(verbose="ERROR")
    meg.filter(*FILTER, verbose="ERROR")
    meg.resample(FREQUENCY, verbose="ERROR")
    return meg.get_data()


def iqr(x: np.ndarray) -> np.ndarray:
    """Per-channel scale as sklearn.RobustScaler computes it."""
    q75, q25 = np.percentile(x, [75, 25], axis=1)
    out = q75 - q25
    out[out == 0] = 1.0  # sklearn's _handle_zeros_in_scale
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--spacing", default="oct6")
    ap.add_argument("--buffer-mm", type=float, default=10.0)
    args = ap.parse_args()
    t0 = time.time()
    subjects_dir = Path(mne.datasets.fetch_fsaverage(verbose=False)).parent

    raw, ias = read_raw(args.raw)
    info = raw.copy().pick("meg").info
    ch_names = list(info["ch_names"])
    x = feature_data(raw)
    ch_iqr = iqr(x)

    src = mne.setup_source_space("fsaverage", spacing=args.spacing, subjects_dir=subjects_dir,
                                 add_dist=False, verbose="ERROR")
    trans, scale, dist = coregs(raw.info, subjects_dir)["headshape_scaled"]
    src_s, bem = scaled_model(src, subjects_dir, scale)
    fwd = mne.make_forward_solution(info, trans=trans, src=src_s, bem=bem, meg=True, eeg=False,
                                    mindist=5.0, verbose="ERROR")
    G = mne.convert_forward_solution(fwd, surf_ori=True, force_fixed=True, use_cps=True,
                                     verbose="ERROR")["sol"]["data"].astype(np.float64)
    key = lambda verts, h: verts + h * 10**7  # noqa: E731
    full_keys = np.concatenate([key(s["vertno"], h) for h, s in enumerate(src)])
    fwd_keys = np.concatenate([key(s["vertno"], h) for h, s in enumerate(fwd["src"])])
    sel = np.searchsorted(full_keys, fwd_keys)
    motor = label_mask(src, subjects_dir, MOTOR_LABELS, args.buffer_mm)[sel]
    control = label_mask(src, subjects_dir, CONTROL_LABELS, args.buffer_mm)[sel]

    cov = mne.make_ad_hoc_cov(info, verbose="ERROR")
    picks = np.arange(len(ch_names))
    W = whitener(cov, info, picks)
    Wp = np.linalg.pinv(W)
    D = np.diag(ch_iqr)

    def scaled(P: np.ndarray) -> np.ndarray:
        return ((P @ D) / iqr(P @ x)[:, None]).astype(np.float32)
    Gm, Gn = G[:, motor], G[:, ~motor]
    tot = {"motor": energy(W, np.eye(len(picks)), Gm), "non_motor": energy(W, np.eye(len(picks)), Gn)}

    # ssp_0 = W^+ W drops only the directions the whitener ignores (the SSP
    # projectors in info); every other operator drops them too, so ssp_0 is
    # the exactly matched "nothing removed" reference.
    ops = {"ssp_0": scaled(Wp @ W)}
    stats = {"ssp_0": {"motor_retained": 1.0, "non_motor_retained": 1.0}}
    for region, mask in (("motor", motor), ("control", control)):
        U = np.linalg.svd(W @ G[:, mask], full_matrices=False)[0]
        for k in KS:
            P = Wp @ (np.eye(W.shape[0]) - U[:, :k] @ U[:, :k].T) @ W  # sensor units
            ops[f"{region}_{k}"] = scaled(P)
            stats[f"{region}_{k}"] = {
                "motor_retained": round(energy(W, P, Gm) / tot["motor"], 4),
                "non_motor_retained": round(energy(W, P, Gn) / tot["non_motor"], 4)}

    meta = {"raw": str(args.raw), "maxshield_ias": ias, "coreg": dist, "spacing": args.spacing,
            "buffer_mm": args.buffer_mm, "n_motor_sources": int(motor.sum()),
            "n_control_sources": int(control.sum()), "whitener_rank": int(W.shape[0]),
            "stats": stats, "runtime_sec": round(time.time() - t0, 1)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, ch_names=np.array(ch_names), iqr=ch_iqr, meta=json.dumps(meta), **ops)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
