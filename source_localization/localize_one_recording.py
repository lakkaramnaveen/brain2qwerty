#!/usr/bin/env python3
"""CPU-only, template-based MEG source localization for one FIF recording.

This is intentionally a validation tool, not a Brain2Qwerty training entrypoint.
It preserves the input FIF and writes all derived products under ``--out-dir``.
The template model uses fsaverage anatomy/BEM and the recording's measured
digitization/device-head metadata.  Because no subject MRI is supplied, the
result is not a subject-specific anatomical localization.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import mne
import numpy as np
from mne.coreg import fit_matched_points
from mne.transforms import Transform


def _fiducials_in_head(info):
    """Return NAS/LPA/RPA digitization points in the recording head frame."""
    points = {}
    for d in info.get("dig", []) or []:
        if d["kind"] != mne.io.constants.FIFF.FIFFV_POINT_CARDINAL:
            continue
        ident = d["ident"]
        if ident == mne.io.constants.FIFF.FIFFV_POINT_NASION:
            points["nasion"] = d["r"]
        elif ident == mne.io.constants.FIFF.FIFFV_POINT_LPA:
            points["lpa"] = d["r"]
        elif ident == mne.io.constants.FIFF.FIFFV_POINT_RPA:
            points["rpa"] = d["r"]
    missing = {"nasion", "lpa", "rpa"} - set(points)
    if missing:
        raise RuntimeError(f"Recording is missing cardinal head points: {sorted(missing)}")
    return np.array([points["nasion"], points["lpa"], points["rpa"]])


def _template_head_transform(raw_info, fid_path):
    """Fit fsaverage MRI fiducials to the recording's measured head fiducials."""
    template_fids, _ = mne.io.read_fiducials(fid_path, verbose="ERROR")
    template_xyz = np.array([d["r"] for d in template_fids])
    template_ids = [d["ident"] for d in template_fids]
    order = [
        template_ids.index(mne.io.constants.FIFF.FIFFV_POINT_NASION),
        template_ids.index(mne.io.constants.FIFF.FIFFV_POINT_LPA),
        template_ids.index(mne.io.constants.FIFF.FIFFV_POINT_RPA),
    ]
    template_xyz = template_xyz[order]
    head_xyz = _fiducials_in_head(raw_info)
    # fit_matched_points returns a transform mapping src/template -> tgt/head.
    mri_to_head = fit_matched_points(template_xyz, head_xyz, scale=False)
    residual_mm = np.linalg.norm(
        mne.transforms.apply_trans(mri_to_head, template_xyz) - head_xyz, axis=1
    ) * 1000.0
    return Transform("mri", "head", mri_to_head), residual_mm.tolist()


def _labels(subjects_dir, subject, src, buffer_mm):
    """Build motor/premotor/somatosensory masks from HCP-MMP1/BA labels."""
    # BA4/BA6/BA1-3 are explicitly preferable to broad Desikan proxies here.
    label_specs = {
        "motor": ["BA4a", "BA4p"],
        "premotor": ["BA6"],
        "somatosensory": ["BA1", "BA2", "BA3a", "BA3b"],
    }
    out = {}
    for region, names in label_specs.items():
        region_vertices = {"lh": set(), "rh": set()}
        for hemi in ("lh", "rh"):
            for name in names:
                path = Path(subjects_dir) / subject / "label" / f"{hemi}.{name}.label"
                if path.exists():
                    region_vertices[hemi].update(
                        mne.read_label(path, subject=subject).vertices.tolist()
                    )
        if not any(region_vertices.values()):
            raise RuntimeError(f"No template labels found for {region}")
        mask = np.zeros(sum(len(s["vertno"]) for s in src), dtype=bool)
        offset = 0
        for hemi, s in zip(("lh", "rh"), src):
            this = np.intersect1d(s["vertno"], np.fromiter(region_vertices[hemi], dtype=int))
            mask[offset + np.searchsorted(s["vertno"], this)] = True
            offset += len(s["vertno"])
        if buffer_mm > 0:
            # A geodesic surface dilation is not assumed here.  We expose the
            # exact vertex mask and use a Euclidean nearest-neighbour buffer in
            # MRI surface coordinates as a reproducible first-pass exclusion.
            rr = np.vstack([s["rr"][s["vertno"]] for s in src])
            seeds = np.flatnonzero(mask)
            dist = np.min(np.linalg.norm(rr[:, None, :] - rr[seeds][None, :, :], axis=2), axis=1)
            mask |= dist <= buffer_mm / 1000.0
        out[region] = mask
    out["motor_plus_premotor_plus_somatosensory"] = np.logical_or.reduce(
        [out[k] for k in ("motor", "premotor", "somatosensory")]
    )
    return out


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--subjects-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--subject", default="fsaverage")
    p.add_argument("--spacing", default="ico3", choices=["ico3", "ico4"])
    p.add_argument("--l-freq", type=float, default=1.0)
    p.add_argument("--h-freq", type=float, default=40.0)
    p.add_argument("--sfreq", type=float, default=256.0)
    p.add_argument("--motor-buffer-mm", type=float, default=10.0)
    p.add_argument("--chunk-sec", type=float, default=30.0)
    args = p.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    raw = mne.io.read_raw_fif(args.raw, preload=False, verbose="ERROR")
    meta = {
        "raw": str(args.raw),
        "nchan": raw.info["nchan"],
        "sfreq_original": raw.info["sfreq"],
        "duration_sec": float(raw.times[-1]),
        "n_dig_points": len(raw.info.get("dig") or []),
        "has_dev_head_t": raw.info.get("dev_head_t") is not None,
        "bads": list(raw.info["bads"]),
        "model": "fsaverage template BEM + recording fiducials/device-head metadata",
        "native_mri_available": False,
        "cpu_only": True,
    }
    _write_json(args.out_dir / "recording_metadata.json", meta)

    trans, fid_resid_mm = _template_head_transform(
        raw.info, args.subjects_dir / args.subject / "bem" / f"{args.subject}-fiducials.fif"
    )
    meta["fiducial_fit_residual_mm"] = fid_resid_mm
    _write_json(args.out_dir / "recording_metadata.json", meta)
    mne.write_trans(args.out_dir / "template_mri_to_head-trans.fif", trans, overwrite=True)

    # Load only MEG channels.  At 306 x ~12 min this remains below 16 GB, and
    # resampling immediately reduces subsequent inverse/application memory.
    raw_meg = raw.copy().pick("meg").load_data()
    raw_meg.filter(args.l_freq, args.h_freq, n_jobs=1, phase="zero", verbose="ERROR")
    raw_meg.resample(args.sfreq, npad="auto", n_jobs=1, verbose="ERROR")
    info = raw_meg.info.copy()

    fwd_path = args.out_dir / "forward-fwd.fif"
    if fwd_path.exists():
        fwd = mne.read_forward_solution(fwd_path, verbose="ERROR")
        src = fwd["src"]
    else:
        src = mne.setup_source_space(
            subject=args.subject, spacing=args.spacing, subjects_dir=args.subjects_dir,
            add_dist=False, n_jobs=1, verbose="ERROR"
        )
        bem = mne.read_bem_solution(
            args.subjects_dir / args.subject / "bem" / f"{args.subject}-5120-5120-5120-bem-sol.fif"
        )
        fwd = mne.make_forward_solution(
            info, trans=trans, src=src, bem=bem, meg=True, eeg=False,
            mindist=5.0, n_jobs=1, verbose="ERROR"
        )
        fwd = mne.convert_forward_solution(fwd, surf_ori=True, force_fixed=False, use_cps=True)
        mne.write_forward_solution(fwd_path, fwd, overwrite=True)
    noise_cov = mne.compute_raw_covariance(raw_meg, tmin=0, tmax=min(60.0, raw_meg.times[-1]),
                                           method="empirical", rank="info", verbose="ERROR")
    mne.write_cov(args.out_dir / "noise-cov.fif", noise_cov, overwrite=True)
    inv_path = args.out_dir / "inverse-inv.fif"
    if inv_path.exists():
        inv = mne.minimum_norm.read_inverse_operator(inv_path, verbose="ERROR")
    else:
        inv = mne.minimum_norm.make_inverse_operator(
            info, fwd, noise_cov, loose=0.2, depth=0.8, fixed=False, verbose="ERROR"
        )
        mne.minimum_norm.write_inverse_operator(inv_path, inv, overwrite=True)

    masks = _labels(args.subjects_dir, args.subject, src, args.motor_buffer_mm)
    _write_json(args.out_dir / "region_vertex_counts.json", {k: int(v.sum()) for k, v in masks.items()})
    np.savez_compressed(args.out_dir / "region_masks.npz", **masks)

    # Apply the inverse in bounded chunks and save a compact source-space result.
    # The dSPM estimate is diagnostic only; sensor reconstruction uses an
    # unnormalized MNE estimate below because dSPM amplitudes are not physical
    # source currents and must not be forward-projected as if they were.
    stcs = []
    sensor_motor = np.empty((len(info["ch_names"]), raw_meg.n_times), dtype=np.float32)
    fixed_fwd = mne.convert_forward_solution(
        fwd, surf_ori=True, force_fixed=True, use_cps=True, verbose="ERROR"
    )
    gain = fixed_fwd["sol"]["data"].astype(np.float32, copy=False)
    all_mask = masks["motor_plus_premotor_plus_somatosensory"]
    step = max(1, int(args.chunk_sec * raw_meg.info["sfreq"]))
    for start in range(0, raw_meg.n_times, step):
        stop = min(raw_meg.n_times, start + step)
        data = raw_meg.get_data(start=start, stop=stop)
        chunk_raw = mne.io.RawArray(data, info, verbose="ERROR")
        stcs.append(mne.minimum_norm.apply_inverse_raw(
            chunk_raw, inv,
            lambda2=1.0 / 9.0, method="dSPM", pick_ori="normal", verbose="ERROR"
        ).data.astype(np.float32))
        physical_stc = mne.minimum_norm.apply_inverse_raw(
            chunk_raw, inv, lambda2=1.0 / 9.0, method="MNE",
            pick_ori="normal", verbose="ERROR"
        )
        motor = physical_stc.data.astype(np.float32, copy=False)
        motor[~all_mask] = 0.0
        sensor_motor[:, start:stop] = gain @ motor
    source = np.concatenate(stcs, axis=1)
    np.savez_compressed(args.out_dir / "source_dspm.npz", data=source, sfreq=raw_meg.info["sfreq"])

    # Preserve sensor-space format: 306 MEG channels, same channel metadata and
    # time base as the filtered/resampled input. Only the modeled motor-family
    # contribution is subtracted; sensor noise and unmodeled activity remain.
    cleaned = raw_meg.get_data().astype(np.float32, copy=False) - sensor_motor
    cleaned_raw = mne.io.RawArray(cleaned, info, verbose="ERROR")
    cleaned_raw.save(args.out_dir / "meg_motor_excluded-raw.fif", overwrite=True, verbose="ERROR")
    motor_raw = mne.io.RawArray(sensor_motor, info, verbose="ERROR")
    motor_raw.save(args.out_dir / "meg_localized_motor_component-raw.fif", overwrite=True, verbose="ERROR")

    # Also preserve the original non-MEG channels (especially stimulus
    # channels, which Brain2Qwerty uses to recover event timings) in a second
    # drop-in FIF. Auxiliary channels are resampled but not MEG-filtered.
    raw_with_aux = raw.copy().load_data()
    raw_with_aux.resample(args.sfreq, npad="auto", n_jobs=1, verbose="ERROR")
    full_data = raw_with_aux.get_data().astype(np.float32, copy=True)
    full_meg_picks = mne.pick_types(raw_with_aux.info, meg=True, exclude=[])
    full_data[full_meg_picks] = cleaned
    raw_with_aux._data = full_data
    raw_with_aux.save(
        args.out_dir / "meg_motor_excluded_with_events-raw.fif",
        overwrite=True, verbose="ERROR"
    )

    baseline = np.sqrt(np.mean(source ** 2, axis=1))
    excluded = source.copy()
    excluded[all_mask] = 0
    residual = np.sqrt(np.mean(excluded ** 2, axis=1))
    report = {
        "runtime_sec": time.perf_counter() - started,
        "source_vertices": int(source.shape[0]),
        "source_samples": int(source.shape[1]),
        "memory_note": "Raw is filtered/resampled once; inverse application is chunked.",
        "uncertainty_note": "Template localization uncertainty is represented by fiducial fit residuals and is not equivalent to subject-MRI uncertainty.",
        "fiducial_fit_residual_mm": fid_resid_mm,
        "motor_region_rms_dspm": float(np.sqrt(np.mean(source[masks["motor"]] ** 2))) if masks["motor"].any() else None,
        "premotor_region_rms_dspm": float(np.sqrt(np.mean(source[masks["premotor"]] ** 2))) if masks["premotor"].any() else None,
        "somatosensory_region_rms_dspm": float(np.sqrt(np.mean(source[masks["somatosensory"]] ** 2))) if masks["somatosensory"].any() else None,
        "excluded_region_rms_dspm": float(np.sqrt(np.mean(source[all_mask] ** 2))) if all_mask.any() else None,
        "post_exclusion_global_rms_dspm": float(np.sqrt(np.mean(excluded ** 2))),
        "post_exclusion_fraction_of_global_rms": float(np.sqrt(np.mean(excluded ** 2)) / max(np.sqrt(np.mean(source ** 2)), np.finfo(float).eps)),
        "post_exclusion_per_vertex_rms_mean": float(residual.mean()),
        "sensor_space_output": "meg_motor_excluded_with_events-raw.fif",
        "sensor_space_channels": len(info["ch_names"]),
        "sensor_space_sfreq": float(info["sfreq"]),
        "sensor_space_output_meg_channels": int(len(full_meg_picks)),
        "sensor_space_output_aux_channels": int(raw_with_aux.info["nchan"] - len(full_meg_picks)),
        "sensor_motor_component_rms": float(np.sqrt(np.mean(sensor_motor ** 2))),
        "sensor_original_rms": float(np.sqrt(np.mean(raw_meg.get_data() ** 2))),
        "sensor_motor_subtraction_fraction": float(
            np.sqrt(np.mean(sensor_motor ** 2))
            / max(np.sqrt(np.mean(raw_meg.get_data() ** 2)), np.finfo(float).eps)
        ),
    }
    _write_json(args.out_dir / "localization_report.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
