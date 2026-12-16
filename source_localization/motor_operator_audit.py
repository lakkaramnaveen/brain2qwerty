#!/usr/bin/env python3
"""Audit motor-removal operators on one recording (no training, CPU only).

Every way of "removing motor cortex" from 306-channel MEG is a linear map on the
sensors. What matters for a decoder is not how much RMS a map subtracts but
(a) how much motor-source signal is still *recoverable* after it, and (b) how
much non-motor signal it destroys. Any invertible map removes nothing: a network
can learn its inverse. This script measures, in noise-whitened sensor space:

- ``subtract``: the localization branch's operator A = I - G_m K_m (estimate
  motor sources with the MNE inverse K, forward-project with the gain G,
  subtract). Reports its conditioning: if A is well conditioned, the motor
  signal is remixed, not removed.
- ``no_motor_sensors``: our sensor ablation (drop 78 central/parietal sensors).
- ``project_k``: orthogonal projection out of the top-k motor lead-field
  directions (rank-reducing, so not invertible), for several k.

For each: motor-source energy retained (lower is better) and non-motor energy
retained (higher is better), where energy = ||W M G_x||_F^2 / ||W G_x||_F^2 with
W the whitener, M the operator, G_x the fixed-orientation gain of a source set.
For the subtract operator the retained motor energy is computed after the best
linear undo (pseudo-inverse of A restricted to well-conditioned directions),
i.e. what a decoder could get back.

Coregistration: fsaverage fitted (a) to the 3 fiducials only, as in the
localization branch, and (b) to fiducials + the recording's head-shape points
(ICP), reporting digitization-to-scalp distances for both.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import mne
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain2qwerty_v1.sensor_regions import region_channels  # noqa: E402

# Matched non-motor control: occipital + temporal Brodmann/visual labels.
MOTOR_LABELS = ["BA4a", "BA4p", "BA6", "BA1", "BA2", "BA3a", "BA3b"]
CONTROL_LABELS = ["V1", "V2", "MT"]


def label_mask(src, subjects_dir, names, buffer_mm=0.0):
    rr = np.vstack([s["rr"][s["vertno"]] for s in src])
    mask = np.zeros(len(rr), dtype=bool)
    offset = 0
    for hemi, s in zip(("lh", "rh"), src):
        for n in names:
            p = Path(subjects_dir) / "fsaverage" / "label" / f"{hemi}.{n}.label"
            if p.exists():
                v = mne.read_label(p, subject="fsaverage").vertices
                hit = np.intersect1d(s["vertno"], v)
                mask[offset + np.searchsorted(s["vertno"], hit)] = True
        offset += len(s["vertno"])
    if buffer_mm > 0:
        seeds = rr[mask]
        d = np.min(np.linalg.norm(rr[:, None] - seeds[None], axis=2), axis=1)
        mask |= d <= buffer_mm / 1000
    return mask


def whitener(cov, info, picks):
    """Rank-aware whitener (r x n_picks) for a channel subset."""
    sub = mne.pick_info(info, picks)
    c = mne.cov.pick_channels_cov(cov, [info["ch_names"][i] for i in picks], ordered=True)
    W, _ = mne.cov.compute_whitener(c, sub, pca=True, rank="info", verbose="ERROR")
    return W


def energy(W, M, G):
    return float(np.sum((W @ (M @ G)) ** 2))


def coregs(info, subjects_dir):
    """(trans, scale, distances) for two coregistrations of fsaverage to this head.

    ``fiducials_only`` repeats the localization branch (3 points, rigid).
    ``headshape_scaled`` adds ICP on the digitized head shape with a uniform
    scale, so heads larger or smaller than the template fit (otherwise sensors
    can end up inside the template scalp)."""
    out = {}
    for name, icp in (("fiducials_only", False), ("headshape_scaled", True)):
        c = mne.coreg.Coregistration(info, "fsaverage", subjects_dir, fiducials="auto")
        c.fit_fiducials(verbose="ERROR")
        if icp:
            c.set_scale_mode("uniform")
            c.fit_icp(n_iterations=40, nasion_weight=2.0, verbose="ERROR")
            c.omit_head_shape_points(distance=5.0 / 1000)  # outliers (e.g. glasses, nose)
            c.fit_icp(n_iterations=40, nasion_weight=2.0, verbose="ERROR")
        d = c.compute_dig_mri_distances() * 1000
        out[name] = (c.trans, float(c.scale[0]), {
            "mean_mm": float(d.mean()), "median_mm": float(np.median(d)),
            "p90_mm": float(np.percentile(d, 90)), "n_points": int(len(d)),
            "scale": float(c.scale[0])})
    return out


def scaled_model(src, subjects_dir, scale):
    """Uniformly scaled copies of the source space and a 1-layer (inner skull) BEM.

    A single-compartment BEM is the standard for MEG; the scale matches
    mne.scale_mri (uniform scaling about the MRI origin)."""
    import copy

    src_s = copy.deepcopy(src)
    for s in src_s:
        s["rr"] = s["rr"] * scale
    surf = mne.read_bem_surfaces(
        subjects_dir / "fsaverage" / "bem" / "fsaverage-inner_skull-bem.fif", verbose="ERROR")[0]
    surf["rr"] = surf["rr"] * scale
    bem = mne.make_bem_solution([surf], verbose="ERROR")
    return src_s, bem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--spacing", default="oct6")
    ap.add_argument("--buffer-mm", type=float, default=10.0)
    args = ap.parse_args()
    t0 = time.time()
    subjects_dir = Path(mne.datasets.fetch_fsaverage(verbose=False)).parent

    # Some sessions (subjects 23-25) were recorded with internal active shielding
    # (IAS). Training reads them as-is (neuralset sets allow_maxshield), so we do
    # too, but flag them: the forward model ignores the IAS compensation fields.
    try:
        raw = mne.io.read_raw_fif(args.raw, preload=False, verbose="ERROR")
        ias = False
    except ValueError:  # "contains raw Internal Active Shielding data"
        raw = mne.io.read_raw_fif(args.raw, preload=False, allow_maxshield=True, verbose="ERROR")
        ias = True
    meg = raw.copy().pick("meg").crop(0, 60).load_data(verbose="ERROR")
    meg.filter(1, 40, verbose="ERROR")
    info = meg.info
    # Same noise model as the localization branch (first 60 s, empirical), plus a
    # task-independent ad-hoc covariance as a robustness check.
    covs = {"empirical_60s": mne.compute_raw_covariance(meg, method="empirical", rank="info", verbose="ERROR"),
            "adhoc": mne.make_ad_hoc_cov(info, verbose="ERROR")}

    src = mne.setup_source_space("fsaverage", spacing=args.spacing, subjects_dir=subjects_dir,
                                 add_dist=False, verbose="ERROR")
    bem = subjects_dir / "fsaverage" / "bem" / "fsaverage-5120-5120-5120-bem-sol.fif"
    motor = label_mask(src, subjects_dir, MOTOR_LABELS, args.buffer_mm)
    control = label_mask(src, subjects_dir, CONTROL_LABELS, args.buffer_mm)
    picks = np.arange(len(info["ch_names"]))
    keep = np.array([info["ch_names"].index(n) for n in region_channels("no_motor") if n in info["ch_names"]])

    report = {"raw": str(args.raw), "spacing": args.spacing, "buffer_mm": args.buffer_mm,
              "n_sources": int(len(motor)), "n_motor_sources": int(motor.sum()),
              "n_control_sources": int(control.sum()), "maxshield_ias": ias, "coreg": {}, "results": {}}
    for cname, (trans, scale, dist) in coregs(raw.info, subjects_dir).items():
        report["coreg"][cname] = dist
        src_c, bem_c = (src, bem) if cname == "fiducials_only" else scaled_model(src, subjects_dir, scale)
        try:
            fwd = mne.make_forward_solution(info, trans=trans, src=src_c, bem=bem_c, meg=True,
                                            eeg=False, mindist=5.0, verbose="ERROR")
        except RuntimeError as e:  # e.g. sensors inside the unscaled template scalp
            report["results"][cname] = {"error": str(e)}
            print(cname, "FAILED:", e, flush=True)
            continue
        fwd = mne.convert_forward_solution(fwd, surf_ori=True, force_fixed=False, use_cps=True, verbose="ERROR")
        G = mne.convert_forward_solution(fwd, surf_ori=True, force_fixed=True, use_cps=True,
                                         verbose="ERROR")["sol"]["data"].astype(np.float64)
        # The forward drops sources closer than mindist to the skull: re-index masks.
        key = lambda verts, h: verts + h * 10**7  # noqa: E731
        full_keys = np.concatenate([key(s["vertno"], h) for h, s in enumerate(src)])
        fwd_keys = np.concatenate([key(s["vertno"], h) for h, s in enumerate(fwd["src"])])
        sel = np.searchsorted(full_keys, fwd_keys)
        m, ctl = motor[sel], control[sel]
        Gm, Gn, Gc = G[:, m], G[:, ~m], G[:, ctl]
        for covname, cov in covs.items():
            res = {}
            W = whitener(cov, info, picks)
            I = np.eye(len(picks))
            tot = {"motor": energy(W, I, Gm), "non_motor": energy(W, I, Gn)}

            def score(M, undo=None):
                Mm = M if undo is None else undo @ M
                return {"motor_retained": energy(W, Mm, Gm) / tot["motor"],
                        "non_motor_retained": energy(W, M, Gn) / tot["non_motor"]}

            # 1) Localization branch: A = I - G_m K_m with its MNE inverse.
            inv = mne.minimum_norm.make_inverse_operator(info, fwd, cov, loose=0.2, depth=0.8,
                                                         verbose="ERROR")
            eye = mne.io.RawArray(np.eye(len(picks)), info, verbose="ERROR")
            K = mne.minimum_norm.apply_inverse_raw(eye, inv, lambda2=1 / 9, method="MNE",
                                                   pick_ori="normal", verbose="ERROR").data
            A = I - Gm @ K[m]
            Aw = W @ A @ np.linalg.pinv(W)  # A in whitened coordinates
            sv = np.linalg.svd(Aw, compute_uv=False)
            sv = sv[sv > 1e-9 * sv[0]]
            res["subtract"] = score(A)
            res["subtract"]["whitened_singular_values"] = {
                "max": float(sv[0]), "min": float(sv[-1]), "condition": float(sv[0] / sv[-1]),
                "n_below_0.1": int((sv < 0.1).sum()), "rank": int(len(sv))}
            undo = np.linalg.pinv(W) @ np.linalg.pinv(Aw, rcond=1e-3) @ W
            res["subtract_after_linear_undo"] = score(A, undo)
            # 2) Sensor ablation (zero the 78 motor sensors).
            S = np.zeros_like(I)
            S[keep, keep] = 1
            Wk = whitener(cov, info, keep)
            res["no_motor_sensors"] = {
                "motor_retained": float(np.sum((Wk @ Gm[keep]) ** 2)) / tot["motor"],
                "non_motor_retained": float(np.sum((Wk @ Gn[keep]) ** 2)) / tot["non_motor"]}
            # 3) Orthogonal projection of the top-k motor (or control) lead-field
            #    directions in whitened space; P = W+ (I - U U^T) W.
            Um = np.linalg.svd(W @ Gm, full_matrices=False)[0]
            Uc = np.linalg.svd(W @ Gc, full_matrices=False)[0]
            for k in (5, 10, 20, 40, 60):
                for tag, U in (("project", Um), ("control_project", Uc)):
                    Pw = np.eye(W.shape[0]) - U[:, :k] @ U[:, :k].T
                    P = np.linalg.pinv(W) @ Pw @ W
                    res[f"{tag}_{k}"] = score(P)
            res = {k: ({kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()}
                       if isinstance(v, dict) else v) for k, v in res.items()}
            report["results"][f"{cname}/{covname}"] = res
            print(cname, covname, json.dumps(res["subtract"]), flush=True)
    report["runtime_sec"] = round(time.time() - t0, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
