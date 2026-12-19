# Is Brain2Qwerty decoding motor activity? A functional motor-subspace study

![Motor study](motor_study.png)

Full table: [`table.md`](table.md) (regenerate both with `python paper/make_motor_figure.py`).

## Question

Brain2Qwerty v1 decodes typed characters from MEG windows locked to each key
press. Does it read language, or the hand movements of typing? Removing an
anatomical motor-cortex template does not answer this. The template was not
selective for the keystroke response in 4 of 8 subjects
([`../localization/keystroke_localizer.md`](../localization/keystroke_localizer.md)).
So we defined the motor signal from the data instead.

## Method

Per recording, using training sentences only (`source_localization/functional_projectors.py`):

1. Take keystroke-locked windows exactly as the network sees them (cache units,
   -0.2 to +0.3 s at 50 Hz, baseline, clamp).
2. Whiten with W = C^-1/2, where C is the shrunk sensor covariance of the training windows.
3. Average the whitened response per key over the peri-press window (-0.1 to +0.1 s),
   weighting each key by sqrt(n). The top-k singular vectors U_k are the
   **functional motor subspace**: the sensor patterns that differ most between
   keys at the moment of the press.
4. Build the operators:
   - **remove**: P = W^-1 (I - U_k U_k^T) W
   - **keep only**: P = W^-1 U_k U_k^T W
   - **controls**: the same with k random orthonormal whitened directions.
5. Rescale rows by 1/IQR as in the cache, and apply the operator inside the
   feature extractor (`brain2qwerty_v1/motor_projection.py`) before baseline and clamp.

Training: full study (19 participants, 521 test sentences), fast profile, 15
epochs, last-epoch test, identical splits. Training seeds 33 and 34 where marked.
Chance is the CER of predictions shuffled across sentences (0.715).

## Results (test CER, greedy; language model in the table)

| | Seed 33 | Seed 34 |
|---|---|---|
| Baseline, all data | 0.418 | 0.420 |
| Remove 10 random directions | 0.485 | 0.464 |
| **Remove 10 motor patterns** | **0.675** | **0.695** |
| Remove 20 motor patterns | 0.706 | 0.718 |
| Pre-press window (-0.5 to 0 s), baseline | 0.507 | 0.554 |
| Pre-press, remove 10 random | 0.539 | 0.559 |
| **Pre-press, remove 10 motor** | **0.731** | **0.720** |
| **Keep only 10 motor patterns** | **0.450** | **0.450** |
| Keep only 10 random directions | 0.766 | 0.766 |
| Keep only 5 motor patterns | 0.460 | 0.454 |
| Keep only 3 motor patterns | 0.494 | 0.490 |
| Keep only 10 motor patterns, code from another day | 0.524 | 0.518 |
| Keep only 10 motor patterns, code from another day, scale-corrected | 0.512 | (running) |

1. **Necessary.** Removing 10 motor patterns (3% of about 293 dimensions) costs
   +0.26 to +0.28 CER. Removing 10 random directions costs +0.04 to +0.07. With 20
   patterns removed, decoding is at chance. The non-overlapping CIs and the two
   seeds agree.
2. **Not just the post-press feedback.** Using only the 500 ms *before* each press,
   removing the motor patterns puts decoding at chance (0.731 / 0.720), while random
   removal costs +0.03 / +0.005. The pre-press baseline varies more between seeds
   (0.507 / 0.554) than the full-window one, but in each seed the motor patterns cost
   +0.17 to +0.22 and random directions almost nothing. What can be decoded before the press is motor preparation.
3. **Sufficient.** A decoder that sees *only* the 10 motor patterns reaches 0.450.
   That is about 90% of the baseline's gain over chance: (0.715 - 0.450) /
   (0.715 - 0.419). Ten random directions decode nothing (0.766, worse than chance). Both numbers repeat exactly with seed 34.
4. **A minimal motor code.** Recovery of the baseline's gain over chance is 90% with 10 motor
   patterns, 86-88% with 5 (0.460 / 0.454) and 75-76% with 3 (0.494 / 0.490), seeds 33 / 34. The linear check traces the same curve:
   held-out key accuracy 0.280 / 0.319 / 0.353 / 0.371 for k = 2 / 3 / 5 / 10, against 0.383 for
   all data. A handful of movement patterns carries most of what the decoder uses.
5. **The keyboard-layout error signature tracks the motor subspace.** Neighbour-key
   errors (chance 0.19) are 0.40 at baseline and 0.37 with only the motor
   patterns. They fall to 0.21-0.26 once the motor patterns are removed, and to
   0.18 with only random directions.
6. A linear check agrees (shrinkage LDA, held-out key accuracy, 81 recordings):
   all data 0.383; motor 10 only 0.371; random 10 only 0.153; majority 0.130.

7. **No separable linguistic signal after motor removal.**
   ([`context_effect.md`](context_effect.md), `python paper/context_effect.py`)
   - The measure: is a key decoded more accurately when a 6-gram character LM
     (training sentences only) finds it predictable from the preceding text?
     Each character is compared only with itself, so letter frequency can't drive it.
   - The "keep random 10 only" model has no usable brain signal. It still shows
     +5.1 pp [3.8, 6.0], which is the network's own sentence-level text prior.
   - After motor removal the effect is +6.2 to +7.2 pp, and +4.1 pp in the
     pre-press window. That is at or barely above the prior, so any residual
     linguistic information is small.
   - The baseline (+14 pp) and the motor-only model (+12 pp) show more. This
     is ambiguous. It could be language, or it could be motor fluency: predictable
     characters inside familiar words are typed as smoother, faster movements.

8. **Calibration transfer (linear check).**
   ([`../localization/transfer_check.json`](../localization/transfer_check.json),
   `source_localization/transfer_check.py`)
   - The setup: the keep-only motor operator (k = 10) built on recording A is
     applied to recording B of the same participant, and a shrinkage-LDA key
     classifier is trained and tested within B.
   - Mean held-out key accuracy: B's own code 0.371; **another block, same day:
     0.369** (paired difference -0.004, median 97% of the above-random accuracy
     kept); **another day: 0.302** (paired difference -0.067, median 69% kept);
     B's own random 10 directions 0.153.
   - The motor code is stable within a session. Across days it partly survives,
     probably because head position in the MEG helmet changes between visits.
   - **The deep decoder agrees.** It was trained on only the 10 motor patterns, each
     recording using the code learned on another day (`xkeep_10`; 77 of 81
     recordings, the other 4 use another block of the same day). It reaches
     0.524 [0.513-0.535] (seed 34: 0.518 [0.506-0.529]) against 0.450 with each
     recording's own code. That is 65-66% instead of 90% of the baseline's gain
     over chance, matching the linear 69%.
   - A practical motor-based decoder needs per-session adaptation. Section 9
     shows head-position correction does not provide it; a channel-scale
     correction partly does.

9. **Why cross-day transfer fails, and what recovers it (linear checks).**
   - *Head position is not the cause.* The head moves 5-20 mm between days
     (median 8.3 mm, 4.9°; within a day 4.6 mm). Over all pairs, the transfer
     loss correlates with the shift (Spearman ρ = -0.40). Among cross-day pairs
     alone it does not (ρ = 0.02, p = 0.85): what matters is the day, not the
     distance.
   - *Correcting head position does not help.* The SSS correction maps each
     recording's fields to the code's head position, moving only the internal
     (brain) part ([`head_align_check.json`](../localization/head_align_check.json),
     `source_localization/head_align_check.py`). It *lowers* accuracy by
     0.017-0.020, and improves only 20-25% of pairs.
   - *Correcting each channel's scale does help.* The cache normalises every
     channel by its own interquartile range per recording. Converting the new day's
     data into the code's units before applying it raises cross-day held-out key
     accuracy from 0.286 to 0.304, and same-day from 0.346 to 0.365. This needs
     only unlabelled data from the new day. In the deep decoder (`ukeep_10`) it
     lowers cross-day CER from 0.524 to 0.512 [0.502-0.522] (with LM 0.484 to 0.471;
     68% instead of 65% of the gain over chance). The direction matches the linear
     check, but the confidence intervals overlap; a second seed is running.
   - *Re-centring makes it worse.* Whitening the new day with its own covariance and
     then applying the other day's whitened motor directions (Riemannian-style
     re-centring, common in EEG transfer learning;
     [`recenter_check.json`](../localization/recenter_check.json)) drops cross-day
     accuracy to 0.229 (as-is 0.286, scale-corrected 0.304). It is worse than as-is
     in 99% of cross-day pairs and 74% of same-day pairs. The motor directions are
     tied to each day's channel space, not to its covariance geometry: a
     per-channel rescaling is the right correction and a full re-whitening is not.
   - *Recalibrating with new labelled keystrokes is slow*
     ([`calib_budget_check.json`](../localization/calib_budget_check.json),
     `source_localization/calib_budget_check.py`, 81 recordings):

     | New-day keystrokes | 50 | 100 | 200 | 400 | 800 | all (~1100) |
     |---|---|---|---|---|---|---|
     | Code from scratch | 0.213 | 0.232 | 0.260 | 0.287 | 0.321 | 0.349 |
     | Other day + new keystrokes pooled | 0.287 | 0.287 | 0.297 | 0.309 | | |

     Another day's code alone gives 0.289 (re-estimated, pooled with 0 new
     keystrokes). Only about 400 new keystrokes match it, and pooling adds +0.02 at 400.

## Interpretation

Brain2Qwerty v1's character decoding rests almost entirely on a
low-dimensional, keystroke-locked motor representation, present already during
movement preparation. This is consistent with the original paper's observation
that errors follow the keyboard layout. What remains after linear removal
(0.675-0.706 vs 0.715 chance) is an upper bound on any non-motor (e.g.
linguistic) information this decoder can use. The language model improves CER by a
similar 0.04-0.07 in every condition, even when the brain input decodes at or
below chance. That is consistent with its benefit coming from the text prior
rather than from linguistic information in the MEG.

## Caveats

- **Removal is linear and per recording.** A non-linear motor code could survive
  removal, but that would only make the non-motor bound looser, not tighter.
- **The subspace is fit on training sentences and supervised by key identity.**
  Test sentences never enter it.
- **Seeds.** Every network-level result has two training seeds. The random directions are fixed per
  recording, so seeds vary only the network.
- **Edge transients.** The first and last ~40 s of each recording carry high-pass
  edge transients in the cache (from large DC offsets). This affects all
  conditions equally.
- **Settings.** Fast profile (hidden 1024, 15 epochs). Absolute CERs are higher
  than the paper's 0.29, but the comparisons are like for like.
