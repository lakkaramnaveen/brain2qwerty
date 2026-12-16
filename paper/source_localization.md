# Removing motor cortex properly: review of the localization branch and the pivot

*2026-12-15. Inputs: Azeezah's `azeezah/localization` branch (merged here), an audit of
motor-removal operators on our recordings (`source_localization/motor_operator_audit.py`),
and Meta's latest work (links at the end).*

## TL;DR

All 78 recordings (19 subjects), template fitted to each head, task-independent
(ad-hoc) noise model. Median, with the 10th–90th percentile across recordings in brackets:

| Way of "removing motor cortex" | Motor signal left | Non-motor signal kept |
|---|---|---|
| Branch: subtract forward-projected motor estimate | 31% (29–33) | 84% (81–86) |
| … after a decoder's best linear undo | **100%** (100–100) | 84% |
| Our study: drop the 78 central sensors | **53%** (40–69) | 77% (70–86) |
| Project out top-10 motor lead-field directions | 9% (8–11) | 51% (46–55) |
| Project out top-20 motor directions | **1%** (1–2) | 34% (27–38) |
| Control: project out top-20 visual-cortex directions | 57% (49–65) | 22% (18–28) |

1. **The branch's motor-excluded FIF does not remove motor information.** Subtracting
   forward-projected motor sources is one fixed, well-conditioned 306×306 linear map
   per recording (whitened condition number ≈ 8). A decoder can undo it, and after
   the best linear undo **all of the motor signal is back**. The "12.4% of sensor RMS
   removed" measures remixing, not removal.
2. **Our sensor ablation leaked badly:** the kept sensors still carry about half of
   the motor-cortex signal. So "no_motor costs +0.040 CER" is a *lower bound* on how
   much the decoder relies on motor cortex.
3. **What does remove it:** projecting out the motor lead-field subspace, which
   drops dimensions and so cannot be undone. With the top 20 directions, 1% of the motor
   signal is left. The price is real: nearby non-motor sources produce similar fields,
   so only ~34% of the non-motor signal survives. A visual-cortex control of the same
   size removes *more* non-motor signal (22% kept) but leaves 57% of the motor signal.
   That asymmetry makes the experiment interpretable: if the motor projection hurts
   decoding more than the control, motor signal is what mattered.
4. **Coregistration:** fitting fsaverage to 3 fiducials gives 7.1 mm mean head-point
   error (4.9–10.3), and on 10 of 78 recordings it puts sensors inside the template
   scalp, so no forward model can be built. Fitting the ~300 digitized head-shape points
   with a uniform template scale gives **1.9 mm (1.7–2.2)** and works on every recording.
5. **Noise model:** the branch's covariance (empirical, first 60 s of the task) is
   near-singular in roughly a third of the recordings, so whitening blows up (condition
   numbers 10⁶–10⁸). Results that use it are unreliable there. The ad-hoc covariance is
   stable everywhere. A shrinkage estimate from a pre-task baseline is the alternative.
6. 11 sessions (subjects 23–25) were recorded with active shielding (IAS). They are
   included, as in training, but their forward model is less exact.

Full tables (both coregistrations × both noise models):
[results/localization/audit_summary.md](results/localization/audit_summary.md).

## What the branch does

`source_localization/localize_one_recording.py`: fsaverage template, rigid fit to
3 fiducials, ico3 source space, 3-layer BEM, empirical noise covariance from the
first 60 s, loose-orientation MNE/dSPM inverse. Motor mask = BA4a/4p + BA6 +
BA1/2/3a/3b + 10 mm Euclidean buffer. It estimates motor sources, forward-projects
them to the sensors, subtracts, and writes a 306-channel FIF with the stimulus
channels, ready for the Brain2Qwerty loader. The engineering is careful (chunked,
CPU-only, original data untouched), and the mask and inverse choices are standard.

## Issues found (in order of impact)

| # | Issue | Effect | Fix |
|---|---|---|---|
| 1 | Subtraction `y − G_m K_m y` is an invertible linear map | Motor info fully recoverable by the decoder | Rank-reducing projection `P = I − U_k U_kᵀ` (whitened) |
| 2 | Coregistration from 3 fiducials, no scaling | 7.1 mm error; forward fails on 10/78 recordings | Head-shape ICP + uniform scale (1.9 mm, all recordings) |
| 3 | Noise covariance from the first 60 s of the *task* | Near-singular in ~1/3 of recordings (whitening blows up); brain activity treated as noise | Ad-hoc covariance (stable on all 78); or shrinkage on a pre-task baseline |
| 4 | Output pre-filtered 1–40 Hz at 256 Hz; Brain2Qwerty uses 0.1–20 Hz at 50 Hz | Cleaned vs original differ in more than motor removal (0.1–1 Hz removed) | Apply the operator to the existing feature cache, after the same filters |
| 5 | Writes new FIFs per recording | Re-caching ~50 GB; our raw FIFs are truncated (only the 500 Hz archive exists) | Batch-time projection on the cache (as for sensor regions) |
| 6 | 10 mm buffer is Euclidean (crosses sulci and the midline) | Minor | Keep; report |

Issue 1 is general: **any** full-rank linear "cleaning" (forward subtraction,
regression, ICA reconstruction without dropping components) removes nothing for
a decoder that is free to learn a linear map on its input. Only dropping
dimensions does.

## How the numbers are computed

For a linear operator `M` applied to sensor data, signal from a source set `x`
is `M G_x s_x`. With noise whitener `W` and equal source power, the fraction of
signal left is `‖W M G_x‖²_F / ‖W G_x‖²_F`. "After linear undo" applies
`pinv(M)` (restricted to well-conditioned directions) first, i.e. what a
decoder could get back. Motor = the branch's mask, other sources = everything else.

## Pivot: what we do next

**Main experiment (replaces "no_motor sensors").** Same model, data, cache and
15-epoch budget as the study, with a per-recording projection applied at batch time:

- `motor_proj_k` for k ∈ {10, 20}: remove the top-k motor directions (9% / 1% motor signal left).
- `control_proj_k`: remove k directions from a non-motor region of the same size.
  The control removes *more* non-motor signal than the motor projection, so if
  motor_proj hurts more, the motor signal is what mattered.
- Same, restricted to the pre-press window (−0.5 to 0 s), so that sensory feedback
  from the key press is excluded too.

The cached features are per-channel robust-scaled, then clamped; the projection is
applied in sensor units (`D⁻¹ P D` with each recording's scaler) before the clamp.

**Built-in localizer (instead of a separate tapping run).** Each keystroke is a
finger tap. The key-press evoked field, averaged per recording, should be almost
entirely removed by `motor_proj` and mostly kept by `control_proj`. That
validates the mask and the coregistration on our own data.

**Leakage reporting.** Point-spread and cross-talk of the motor mask for the
final operator, so we can say how much "language-area" signal was also removed.

## Where this sits relative to Meta's latest work

- **Brain2Qwerty v2** (Zhang, Lévy, Rommel, Rapin et al., arXiv 2608.18114, Aug 2026):
  9 English typists, ~10 h each, WER 0.39, no keystroke timing needed (CTC, asynchronous).
  Their source reconstruction at key press is bilateral M1 + SMA, with residual
  left inferior-frontal and temporo-parietal activity. Removing sensors at random
  degrades gracefully (WER 0.433 → 0.547 from 306 to 76 sensors). CER falls
  log-linearly with hours of data (slope ≈ −0.39 per decade, no plateau at ~90 h),
  which matches our data-scaling result. They do not test removing motor
  cortex, which is the gap this project fills.
- **Hierarchy of language production** (Zhang et al., arXiv 2502.07429): context,
  word, syllable and letter codes appear in that order. Letters are decodable from
  −220 ms, and each keystroke code stays decodable from −480 to +640 ms. This is
  why the pre-press window and its motor-projected version are the informative
  conditions.
- **The English (v2) dataset is still embargoed** (Meta's project page), so
  SpanishBCBL remains the only trainable data.
- Outside Meta: MEG2text / RUNE (Yang & Duan, arXiv 2611.34686, Nov 2026) improves
  word ranking on LibriBrain (listening, not typing). It is not directly comparable.

Sources: https://facebookresearch.github.io/brain2qwerty/ ·
https://arxiv.org/abs/2608.18114 · https://arxiv.org/abs/2502.07429 ·
https://arxiv.org/abs/2611.34686 · https://arxiv.org/abs/2502.17480

## Reproduce

```bash
python source_localization/motor_operator_audit.py --raw <block.fif> --out audit.json   # ~1 min
scripts_mac/run_audit_all.sh                                                           # every recording
python source_localization/summarize_audit.py ~/brain2qwerty_data/localization/audit paper/results/localization
```
