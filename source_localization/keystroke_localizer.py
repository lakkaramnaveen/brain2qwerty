#!/usr/bin/env python3
"""Keystroke-evoked localizer for the motor / control projectors (CPU only).

Every keystroke is a finger tap, so the key-press evoked field is a motor
localizer recorded with the data. For one archived recording this averages the
MEG around every keystroke (2-20 Hz by default: at 0.1 Hz the average is
dominated by slow drift, not by a time-locked response), and reports, in
noise-whitened sensor space and by latency window:

- the fraction of evoked energy kept after removing the top-k motor or control
  lead-field directions (the operators of build_projectors.py);
- the fraction explained by the top-60 directions of the motor, control and
  whole-cortex lead fields (the last is a ceiling: how much of the evoked
  field the template head model can account for at all).

Energies are split-half products (odd x even keystroke averages), so trial
noise does not inflate them.

Usage: keystroke_localizer.py --subject S2 --recording 02_2810/220412/block1 --out OUT.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import mne
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))
from build_projectors import FILTER, read_raw  # noqa: E402
from motor_operator_audit import (  # noqa: E402
    CONTROL_LABELS,
    MOTOR_LABELS,
    coregs,
    label_mask,
    scaled_model,
    whitener,
)

PRE, POST, BASELINE = 0.5, 0.6, 0.2  # s around the press; baseline = first 0.2 s
WINDOWS = {"-0.5..0.6": (-9, 9), "-0.3..0": (-0.3, 0), "0..0.15": (0, 0.15), "0.15..0.5": (0.15, 0.5)}


def keystrokes(subject: str, first_time: float) -> np.ndarray:
    os.environ["BRAIN2QWERTY_SUBJECTS"] = subject
    import studies  # noqa: F401  (registers the study)
    from brain2qwerty_v1.config.xp_config import apply_local_overrides, experiment_config
    from brain2qwerty_v1.main import Data

    ev = Data(**apply_local_overrides(experiment_config())["data"]).build_events()
    meg = ev[(ev.type == "Meg") & np.isclose(ev.start, first_time, atol=0.05)]
    if len(meg) != 1:
        raise RuntimeError(f"{len(meg)} Meg timelines start at {first_time:.3f} s")
    return np.sort(ev[(ev.type == "Keystroke") & (ev.timeline == meg.timeline.iloc[0])].start.values)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", required=True)
    ap.add_argument("--recording", required=True, help="archive path below MEG/FIF, no .fif")
    ap.add_argument("--highpass", type=float, default=2.0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    raw, _ = read_raw(Path.home() / "brain2qwerty_data/archive500/MEG/FIF" / f"{args.recording}.fif")
    meg = raw.copy().pick("meg").load_data(verbose="ERROR")
    meg.filter(args.highpass, FILTER[1], verbose="ERROR")
    info, sf, fs = meg.info, meg.info["sfreq"], raw.first_samp
    ks = keystrokes(args.subject, fs / sf)
    X = meg.get_data()
    pre, post = int(PRE * sf), int(POST * sf)
    idx = np.round(ks * sf).astype(int) - fs
    idx = idx[(idx > pre) & (idx < X.shape[1] - post)]

    def average(ii):
        A = np.mean([X[:, i - pre:i + post] for i in ii], 0)
        return A - A[:, :int(BASELINE * sf)].mean(1, keepdims=True)

    tt = np.arange(-pre, post) / sf
    wins = {w: (tt > a) & (tt <= b) for w, (a, b) in WINDOWS.items()}

    subjects_dir = Path(mne.datasets.fetch_fsaverage(verbose=False)).parent
    src = mne.setup_source_space("fsaverage", spacing="oct6", subjects_dir=subjects_dir,
                                 add_dist=False, verbose="ERROR")
    trans, scale, dist = coregs(raw.info, subjects_dir)["headshape_scaled"]
    src_s, bem = scaled_model(src, subjects_dir, scale)
    fwd = mne.make_forward_solution(info, trans=trans, src=src_s, bem=bem, meg=True, eeg=False,
                                    mindist=5.0, verbose="ERROR")
    G = mne.convert_forward_solution(fwd, surf_ori=True, force_fixed=True, use_cps=True,
                                     verbose="ERROR")["sol"]["data"]
    key = lambda v, h: v + h * 10**7  # noqa: E731
    sel = np.searchsorted(np.concatenate([key(s["vertno"], h) for h, s in enumerate(src)]),
                          np.concatenate([key(s["vertno"], h) for h, s in enumerate(fwd["src"])]))
    masks = {"cortex": np.ones(G.shape[1], bool),
             "motor": label_mask(src, subjects_dir, MOTOR_LABELS, 10)[sel],
             "control": label_mask(src, subjects_dir, CONTROL_LABELS, 10)[sel]}
    W = whitener(mne.make_ad_hoc_cov(info, verbose="ERROR"), info, np.arange(len(info["ch_names"])))
    Ea, Eb = W @ average(idx[0::2]), W @ average(idx[1::2])

    def energy(A, B, m):
        return float((A[:, m] * B[:, m]).sum())

    out = {"subject": args.subject, "recording": args.recording, "highpass": args.highpass,
           "n_keystrokes": int(len(idx)), "coreg_mean_mm": round(dist["mean_mm"], 2)}
    tc = (Ea * Eb).sum(0)
    out["peak_latency_s"] = round(float(tt[np.argmax(tc)]), 3)
    out["evoked_energy"] = {w: energy(Ea, Eb, m) for w, m in wins.items()}
    for region, mask in masks.items():
        U = np.linalg.svd(W @ G[:, mask], full_matrices=False)[0]
        out[f"{region}_span60_explained"] = {
            w: round(energy(U[:, :60].T @ Ea, U[:, :60].T @ Eb, m) / energy(Ea, Eb, m), 3)
            for w, m in wins.items()}
        if region == "cortex":
            continue
        for k in (10, 20):
            Ra, Rb = (Z - U[:, :k] @ (U[:, :k].T @ Z) for Z in (Ea, Eb))
            out[f"{region}_{k}_kept"] = {w: round(energy(Ra, Rb, m) / energy(Ea, Eb, m), 3)
                                        for w, m in wins.items()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
