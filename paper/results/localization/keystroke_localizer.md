# Keystroke-evoked localizer check of the template motor projection (2026-12-16)

**Question.** Before training `motor_proj_k` / `control_proj_k`, does projecting out the
top-k fsaverage motor lead-field directions actually remove the motor response
recorded in our data, and more than the matched visual control does?

**Method.** `source_localization/keystroke_localizer.py`: one recording per subject.
Keystroke-locked average, 2-20 Hz (at 0.1 Hz the average is dominated by slow drift),
baseline −0.5…−0.3 s. Energies in ad-hoc-whitened sensor space, from split-half products,
so trial noise does not inflate them. Operators are the same as in `build_projectors.py`
(head-shape + scale coregistration, oct6, 10 mm label buffer).

**Result: no selective removal.** The table gives the fraction of evoked energy removed
at 0–0.15 s, around the press.

| Subject | n keys | motor_20 | control_20 | motor_10 | control_10 | whole cortex explains |
|---|---|---|---|---|---|---|
| S2  | 2068 | 0.46 | 0.36 | 0.38 | 0.26 | 0.78 |
| S3  | 2044 | 0.37 | 0.63 | 0.28 | 0.53 | 0.80 |
| S5  | 2069 | 0.17 | 0.11 | 0.12 | 0.09 | 0.30 |
| S8  | 2063 | 0.00 | 0.05 | 0.00 | 0.04 | 0.06 |
| S12 | 2015 | 0.41 | 0.55 | 0.29 | 0.38 | 0.82 |
| S16 | 2047 | 0.09 | 0.13 | 0.02 | 0.07 | 0.32 |
| S20 | 1918 | 0.27 | 0.30 | 0.19 | 0.26 | 0.44 |
| S24 | 2015 | 0.68 | 0.62 | 0.53 | 0.43 | 0.94 |

- The motor projection removes 0–68% of the tap-evoked energy (median ~0.3). The visual
  control removes as much or more in 5 of 8 subjects. With a uniform-source prior, the audit
  predicted that motor_20 keeps 1% of the motor signal and control_20 keeps 54%.
- The top 60 whole-cortex lead-field directions explain only 6–44% of the evoked field in
  S5, S8, S16 and S20. A large part of the keystroke-locked field lies outside the
  template's cortical span. It may come from the template head model, from non-cortical
  sources such as the arm, hand or keyboard, or from environmental noise that the ad-hoc
  whitening over-weights.
- S2 alone shows the expected dissociation by latency. Around the press, motor removes
  more (0.46 vs 0.36). Later (0.15–0.5 s, the on-screen letter), control removes more
  (0.49 vs 0.28).

**Implication.** `motor_proj_k` vs `control_proj_k` on the template head model would not
isolate motor information, so a CER difference between them could not be interpreted.
The training runs are on hold until a design is chosen. The infrastructure is in place.

**Side findings.**
- The audit's `block*.fif` glob skipped 14 of 88 archive files (`Block1.fif`,
  `d2_block1.fif`, `bolck2.fif`, …), including all of S1. That is why the audit covered
  78 recordings. `run_projectors.sh` uses `*.fif`.
- The cache matches the archive to correlation 0.9999 (scale ratio 0.9996, 1–99%
  0.986–1.011) except in the first and last ~40 s of each recording. There, the 0.1 Hz
  high-pass of the original data, which still had DC offsets up to ~1e7× the signal, left
  large edge transients in the cache. This affects every run equally (pre-existing).

## Infrastructure (ready, tested)
- `source_localization/build_projectors.py` and `scripts_mac/run_projectors.sh` build one
  projector per recording, `diag(1/IQR(Px)) · P · D`. Applied to a cached window it gives
  exactly what the extractor would produce from projected raw data, including the
  RobustScaler. Output goes to `~/brain2qwerty_data/localization/projectors`, with
  `index.json` from `projector_index.py`. The available operators are `ssp_0` (matched
  reference: drops only the 13 SSP directions the whitener ignores), `motor_10/20` and
  `control_10/20`.
- `brain2qwerty_v1/motor_projection.py`: `ProjectedMegExtractor` reuses the plain cache
  (same uid, verified) and projects each window before the baseline and clamp. It matches
  the plain extractor exactly with an identity projector and works in DataLoader workers.
  Select it with `BRAIN2QWERTY_PROJECTION=motor_20`.
