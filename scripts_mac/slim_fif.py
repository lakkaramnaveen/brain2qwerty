"""Write a slim, drop-in archive copy of a raw MEG recording.

Resample to 500 Hz (~4x smaller than the 2048 Hz original). NOT lower: the
head-position (cHPI) coils run at 182-198 Hz with ~60 dB more power than brain
signal, and any rate < ~400 Hz aliases them into the 2-18 Hz decoding band.
Per-channel DC offsets are removed first so float32 keeps full precision (some
channels sit on offsets ~1e7x their signal; the 0.1 Hz high-pass removes DC
downstream anyway). All channels kept; stim events re-detected on the ORIGINAL data and
saved alongside (``*_events.npy``, original sample rate) for exact timing.
"""

import argparse
from pathlib import Path

import mne
import numpy as np

mne.set_log_level("ERROR")


def slim(src: Path, dst: Path, sfreq: float = 500.0) -> dict:
    raw = mne.io.read_raw_fif(src, allow_maxshield=True, preload=True)
    stim = mne.pick_types(raw.info, stim=True)
    events = (
        mne.find_events(
            raw, stim_channel=[raw.ch_names[i] for i in stim], shortest_event=1
        )
        if len(stim)
        else np.zeros((0, 3), int)
    )
    orig_sfreq = raw.info["sfreq"]
    data_picks = mne.pick_types(
        raw.info, meg=True, eeg=True, eog=True, ecg=True, misc=True
    )
    raw._data[data_picks] -= np.median(raw._data[data_picks], axis=1, keepdims=True)
    raw.resample(
        sfreq, method="polyphase", n_jobs=1
    )  # local anti-aliased; FFT resampling rings on slow drifts
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.save(dst.with_name(dst.stem + "_events.npy"), events)
    tmp = dst.with_name(dst.stem + "_tmp_raw.fif")  # atomic: a crash never leaves a
    raw.save(tmp, fmt="single", overwrite=True, split_size="2GB")  # partial dst
    tmp.rename(dst)
    return {"orig_sfreq": orig_sfreq, "n_events": len(events), "dur_s": raw.times[-1]}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("dst", type=Path)
    p.add_argument("--sfreq", type=float, default=500.0)
    a = p.parse_args()
    print(slim(a.src, a.dst, a.sfreq))
