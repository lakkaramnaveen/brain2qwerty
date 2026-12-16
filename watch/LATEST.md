# Research watch 2026-12-16 08:06 (America/Chicago)

**TL;DR**
- First digest (no earlier one found; looked back 7 days). `origin/main` and `upstream/main` are identical (5f98896, last commit 2026-07-29), with no new commits. The only activity is Azeezah's `azeezah/localization` branch: 2 new commits, 2026-12-15.
- That branch implements the forward-subtraction localization (`source_localization/localize_one_recording.py`). Our `paper/source_localization.md` argues this removes nothing a decoder can't recover, so it is the wrong control. It also uses the first 60 s of the recording for noise covariance.
- No paper found that directly tests decoding typed text with motor cortex removed. The nearest evidence is the Brain2Qwerty v2 text, which says MEG is mostly motor at keystroke time. EnglishBCBL is still unreleased. Related work on timing shortcuts and decoding scale is listed under New papers.
- **Action needed: yes.** Tell Azeezah before the subtraction output gets used for training, and consider adding a shortcut control to the eval. Details under Recommendations.
- Limitation: arxiv.org was not reachable for direct fetch (network allow-list), so paper details come from search snippets, not the full text. Verify before citing.

## Repo changes

Commits since 2026-12-09 (no earlier digest). Remotes fetched: origin, `upstream` (added; facebookresearch/brain2qwerty).

| Ref | New commits | Notes |
|---|---|---|
| `origin/main` | none | Same SHA as `upstream/main` (5f98896). |
| `upstream/main` | none | Last commit 2026-07-29 "Update AGENT_README.md". |
| `origin/azeezah/localization` | 2 | See below. |
| `origin/fix/conformer-padding-lengths`, `readme`, `dependabot/pip/{lightning-2.6.6,torch-2.13.0,transformers-5.10.1}` | none in window | Branches are new to our local clone but have no commits in the last 7 days. `fix/conformer-padding-lengths` tip is [5dee782](https://github.com/lakkaramnaveen/brain2qwerty/commit/5dee782) "Mask padded Conformer frames". The window filter showed nothing, so it is older than 7 days. Check whether the padding fix applies to our training runs. |

### `azeezah/localization`
- [b6d476c](https://github.com/lakkaramnaveen/brain2qwerty/commit/b6d476c) "Implement localization": adds `source_localization/localize_one_recording.py`, a CPU-only fsaverage-template pipeline (fiducial-only coregistration, ico3/ico4 source space, dSPM and MNE inverse, HCP-MMP1 BA4/BA6/BA1-3 masks with a 10 mm buffer).
- [ed7ccc1](https://github.com/lakkaramnaveen/brain2qwerty/commit/ed7ccc1) "Zero out the localized motor cortex signal and convert data back into sensor->amplitude mapping format": applies MNE inverse, zeroes motor/premotor/somatosensory sources, forward-projects, and **subtracts that from the sensor data**. Writes `meg_motor_excluded_with_events-raw.fif`, which is drop-in for training.

Effect on our study:
1. **Conflicts with the plan.** This is the forward-subtraction design that `paper/source_localization.md` identifies as an invertible linear remix. `cleaned = raw - G_motor · W_motor · raw` is a fixed linear map of the sensors, so a decoder can learn to undo it if the map is full rank. The plan is a rank-reducing projection of the motor lead-field subspace vs. a size-matched control. The output of this script should not be used as the "motor-removed" condition without that check.
2. **Coregistration is fiducials-only.** The plan said head-shape ICP. The script's own note says the fit is template-based with no subject MRI. Fiducial-only fits can be off by cm-scale, which leaks motor signal at the mask boundary.
3. **Noise covariance** comes from the first 60 s of the same recording (`compute_raw_covariance`, `tmax=60`), not empty-room or baseline. That includes task activity.
4. **Bandpass 1-40 Hz and 256 Hz resample** are applied before the localization, so the output differs from the original input format in more than the sensor mapping. This changes the training input distribution relative to the unprocessed baselines.
5. Useful and reusable: the label masks, fsaverage fiducial transform, and aux-channel/event preservation. `ico3` source spacing is coarse, so the BA mask area is small.
6. A diagnostic worth adding: report the rank of `I - G_motor W_motor` in sensor space and the fraction of motor-source variance removed. The script reports RMS fractions only.

## New papers

Dates are from arXiv ids and search results; I could not open arXiv directly, so check dates before citing. Not in any earlier digest (this is the first).

- **Brain2Qwerty (Nature Neuroscience, 2026)**, [s41593-026-02303-2](https://www.nature.com/articles/s41593-026-02303-2). Peer-reviewed version of [arXiv 2502.17480](https://arxiv.org/abs/2502.17480): CER 29 ± 1.7% MEG, 65 ± 0.7% EEG; best participants 18%. Relevance: baseline numbers to compare against (the preprint said 32%). Plan unchanged. Check whether any reported ablation differs from our RESULTS.md.
- **Brain2Qwerty v2, "Accurate Decoding of Natural Sentences from Non-Invasive Brain Recordings"**, [arXiv 2608.18114](https://arxiv.org/abs/2608.18114), [PDF](https://facebookresearch.github.io/brain2qwerty/assets/brain2qwerty_v2.pdf). LLM reads MEG tokens, 22,000-sentence corpus (EnglishBCBL, 9 participants). Search snippets say source reconstruction at keystroke time shows bilateral M1 and SMA, and error analyses suggest decoding depends on motor processes, but typographical errors also suggest higher-level factors. Dropping the MEG tokens gives CER 0.38, WER 0.49 (p≈0.004), which shows the MEG is used, not that it is non-motor. Relevance: supports our premise and I found no motor-removal test, so our question is still open. Worth reading the full text for any sensor/region ablation.
- **Removing Timing Shortcuts Improves Non-Invasive Brain-to-Text**, [arXiv 2609.40359](https://arxiv.org/abs/2609.40359) (Jayalath, Parker Jones, 2026-09-30). Perceived-speech word decoding; a synthetic no-brain-signal control scores 22.0% vs 22.3% on real MEG; independent windows remove the shortcut. Relevance: indirect. It is about perceived speech, but the same failure mode applies to our setting (keystroke-aligned windows leak timing). Our CER gaps from sensor ablation are fine as relative numbers, but add a shuffled-brain/synthetic control with identical timing to confirm the "no motor" condition is not decoded from timing alone. Companion: [arXiv 2611.37568](https://arxiv.org/pdf/2611.37568), same theme for auditory decoding, not read beyond title.
- **LibriBrain100**, [arXiv 2608.25204](https://arxiv.org/abs/2608.25204). ~100 h MEG of listening, 80 h from one subject + 32 subjects × ~40 min; MEG-XL fine-tuned on it. Relevance: scaling evidence (within-subject depth vs subject breadth) for our no-plateau data-scaling curve; not typing. Related: [MEG-XL, arXiv 2602.02494](https://arxiv.org/pdf/2602.02494) (long-context pretraining for data-efficient brain-to-text).
- **Not relevant, FYI:** [EEG-to-text alignment (Chinese EEG), arXiv 2611.03623](https://arxiv.org/pdf/2611.03623); [MEG-to-MEG transfer, arXiv 2602.18253](https://arxiv.org/pdf/2602.18253).
- **Datasets:** EnglishBCBL still not public. The [v2 README](https://github.com/facebookresearch/brain2qwerty/blob/main/brain2qwerty_v2/README.md) says it will be released after review, with no date. No other typing-MEG dataset found.
- **Motor/linguistic separation, source-space projection, leakage, OPM-MEG typing/handwriting:** no new relevant items found in the searches run (one pass each, standard mode).

## Recommendations
1. **Message Azeezah** that `localize_one_recording.py` produces a full-rank-ish linear remix, so its output is not a valid motor-removed condition for training. Switch the final step to project out the motor lead-field subspace (and a matched random-rank control), and log the sensor-space rank/variance removed. Use head-shape ICP, not fiducials alone, before drawing conclusions.
2. Use a baseline-period or empty-room noise covariance rather than the first 60 s of the task recording.
3. Add a timing-shortcut control (synthetic or shuffled MEG with identical keystroke timing) to the eval, per 2609.40359.
4. Read the v2 full text for any motor ablation and for the exact EnglishBCBL / SpanishBCBL split, to confirm nothing preempts our experiment.
5. Check `fix/conformer-padding-lengths` ([5dee782](https://github.com/lakkaramnaveen/brain2qwerty/commit/5dee782)) against our models; the Dependabot branches (lightning 2.6.6, torch 2.13.0, transformers 5.10.1) are untested bumps and not urgent.
6. Ask for arxiv.org to be added to this session's network allow-list so future digests can read abstracts directly.
