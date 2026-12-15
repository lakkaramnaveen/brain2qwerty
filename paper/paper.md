# Does non-invasive typing decoding need the motor cortex? Sensor-ablation, timing and data-scaling analyses of Brain2Qwerty on a single laptop

*Draft — results sections are generated from `~/brain2qwerty_data/results/paper/*/analysis.json` by `paper/make_tables.py`.*

## Abstract

Brain2Qwerty decodes typed sentences from magnetoencephalography (MEG) with a
character error rate (CER) near 30% (Lévy et al., 2025). Its authors note that the
decoder "primarily reads motor commands for finger movements" and that decoding
peaks ~40 ms *after* each key press, when motor output and fingertip feedback
overlap. Whether anything beyond motor execution is decodable has not been tested
by removing the motor signal itself: the published ablations remove model
components, not sensors. We re-implement the V1 pipeline on the public
SpanishBCBL dataset on a single Apple M4 Pro laptop and ask four questions:
(1) does decoding survive when the sensors over sensorimotor cortex are removed,
or when only left-hemisphere language-area sensors are kept? (2) does it survive
when the analysis window ends at the key press, excluding post-press feedback?
(3) what does the decoder still know once the typing hand is given — i.e. is it
more than a left/right motor classifier? and (4) does accuracy keep improving with
more training data? Across 19 participants (521 test sentences, 19,974
keystrokes), removing the 78 sensors over sensorimotor cortex raised CER by only
0.040 (paired 95% CI 0.033–0.047; 0.418 → 0.457). Seventy-eight left
temporal/frontal sensors alone decoded slightly better than the 78 sensorimotor
sensors alone (CER 0.546 vs 0.561; paired Δ 0.014, CI 0.003–0.025). Restricting the
window to the 500 ms *before* each key press cost 0.089, and combining both
manipulations still left 43% of keys exactly right (CER 0.550; chance 0.715). Once
the typing hand was correct, the exact key was chosen 50–62% of the time (chance
≈ 8%), yet neighbour-key errors stayed at twice chance in every condition. CER fell
log-linearly with training data from 25% to 100% (≈ −0.12 per doubling) with no sign
of saturation.

## 1. Introduction

Intracortical brain–computer interfaces now restore communication at
conversational rates (Willett et al., 2021; 2023; Card et al., 2024), but require
neurosurgery. Non-invasive decoding has progressed quickly — speech perception
from MEG/EEG (Défossez et al., 2023), and typed sentences from MEG with
Brain2Qwerty v1 (Lévy et al., 2025; CER 32% preprint, ~29% published) and v2
(Zhang, Lévy et al., 2026; WER 39% with an LLM). A recurring objection is that
typing decoders may simply read out *motor execution* — which finger moves — so
they would not transfer to people who cannot move, and would not reflect
language. The Brain2Qwerty authors are explicit that their error patterns point to
motor commands, while typographical-error analyses hint at higher-level factors;
their companion study traces a hierarchy from context to word, syllable and letter
representations before each keystroke (Zhang et al., 2025).

We test the motor account directly with four manipulations that each remove a
candidate source of motor information, and we report hand-conditional metrics
that separate "which hand" from "which key".

## 2. Related work

- **Brain2Qwerty v1** (Lévy et al., 2025, arXiv:2502.17480; Nature Neuroscience
  2026): keystroke-locked conv encoder + sentence transformer + 9-gram character LM;
  MEG CER 32% vs EEG 67%; reports hand error rate (HER).
- **Brain2Qwerty v2** (Zhang, Lévy et al., 2026): asynchronous CTC encoder,
  contrastive word aligner, LoRA LLM; EnglishBCBL (embargoed); log-linear data
  scaling up to ~90 h; robust decoding with 25–50% of sensors (random subsets, not
  anatomical ones).
- **Hierarchy of production dynamics** (Zhang et al., 2025, arXiv:2502.07429):
  context, word, syllable and letter codes appear successively before typing.
- **Non-invasive language decoding with LMs**: semantic reconstruction from MEG,
  character-level decoding with generative LMs, LLM rescoring (arXiv:2309.07701,
  2403.11183, 2505.13446).
- **Wearable MEG**: optically-pumped magnetometers (Boto et al., 2018) motivate
  knowing *which* sensors matter, since OPM arrays are sparse.

## 3. Methods

### 3.1 Data
SpanishBCBL (`bcbl190626/SpanishBCBL`, MEG part): 306-channel MEGIN system
(102 magnetometers, 204 planar gradiometers) sampled at 2048 Hz; participants
type Spanish sentences heard beforehand. The release contains 25 recording IDs.
Following the authors' preprocessing we drop the left-handed S13 and the excluded
S23, and merge IDs that belong to the same person (S18→S1, S14→S4, S10/S21→S5):
**19 unique participants**. Splits are by
sentence with TF-IDF clustering so near-paraphrases never cross splits (80/10/10
by keystrokes); all scenarios share the same split.

### 3.2 Preprocessing and model (unchanged from V1)
Band-pass 0.1–20 Hz, resample to 50 Hz, robust scaling and clamping per recording,
window −0.2…+0.3 s around each key press. Encoder: subject-specific 2D-Fourier
channel merger → dilated residual conv stack → attention pooling (one embedding per
keystroke); a 4-layer ALiBi transformer over the keystrokes of a sentence; 29-way
softmax (26 letters, space, special, number); AdamW + OneCycle.

For laptop-scale sweeps we use a **fast profile** (encoder width 1024 instead of
2048, batch 256 instead of 64; 292 M vs 623 M parameters), measured at 375 vs 105
samples/s on the M4 Pro GPU (MPS). All scenarios use the same profile and a fixed
budget of 15 epochs, so comparisons are matched; absolute CERs are therefore not
the paper's.

### 3.3 Scenarios
| Scenario | Manipulation | Question |
|---|---|---|
| all | 306 sensors | reference |
| no_motor | drop VectorView *Vertex*, *Left/Right-parietal* groups (78 sensors over central sulcus, M1/S1/SMA) → 228 sensors | is decoding motor-only? |
| language | keep *Left-temporal* + *Left-frontal* (78 sensors; Broca/Wernicke territory) | can language-area sensors alone decode? |
| motor | keep only the 78 sensorimotor sensors | how much do they carry alone? |
| prepress_all / prepress_no_motor | window −0.5…0.0 s (ends at key press) | is post-press execution/feedback necessary? |
| frac 0.1/0.25/0.5/1.0 | subsample training sentences, test set fixed | data scaling |

Sensor regions are applied at batch time on the all-sensor cache (the channel
merger receives the matching subset of positions), so every scenario sees
identical preprocessing. **Caveat:** MEG fields spread several centimetres;
sensor-level exclusion attenuates but cannot eliminate sensorimotor sources.

### 3.4 Metrics and controls
- **CER** per sentence (Levenshtein / length vs the *typed* keys), mean with 95%
  bootstrap CI over sentences.
- **Hand error rate (HER)**: fraction of letter keystrokes whose predicted key is on
  the wrong hand (touch-typing assignment); **within-hand accuracy**: accuracy among
  keystrokes whose hand was predicted correctly. A pure left/right motor classifier
  would have low HER but chance-level within-hand accuracy (~1/13).
- **Chance controls**: constant most-frequent key; another sentence's keystrokes;
  **LM-only** decoding (flat brain evidence — what the language model alone guesses).
- **Language model**: Witten–Bell interpolated character 6-gram trained on Spanish
  Wikipedia (one shard, ~30 M characters) plus the *training-split* sentences;
  any corpus line containing a test sentence is removed. Beam search (beam 16,
  top-6 keys/step) maximises log p(brain) + λ·log p(LM); λ is chosen on one half of
  the test sentences and scored on the other (2-fold cross-fitting), never on the
  sentences it is evaluated on.

### 3.5 Laptop engineering (reproducibility notes)
- The upstream trainer only checked CUDA and silently trained on CPU on a Mac; we
  add MPS. bf16 autocast brought only ~8% on MPS; the bottleneck is model size.
- **Storage**: the MEG part is 268 GB (188 GB used). We stream: download a subject,
  build the 50 Hz cache (~60 MB/recording), write a 500 Hz archive, truncate the raw
  files, then re-verify from cache. Footprint ≈ 46 GB archive + ~6 GB cache.
- **A pitfall worth reporting**: the head-position (cHPI) coils run at
  182–198 Hz with ~60 dB more power than brain signal. Archiving at 200 Hz folds
  them into 2–18 Hz — the decoding band — producing 7.5% feature error; at 500 Hz
  the features match the original pipeline (median per-channel r = 0.99993,
  keystroke events identical: 1299/1299, onsets within 1.8 ms). Lossless
  compression of neural data yields only ~2–3×.
- Running two archive workers next to training pushed 16 GB into swap and slowed
  training 14×; one low-priority worker avoids it on 48 GB unified memory.

## 4. Results

### 4.1 Pilot (S1 + S2; 54 test sentences, 2013 keystrokes)

| Scenario | CER | CER + LM | Δ CER vs all (paired) | Top-1 | HER | Within-hand acc. | Neighbour-key errors (chance) |
|---|---|---|---|---|---|---|---|
| All 306 sensors | 0.519 [0.488, 0.552] | 0.468 [0.426, 0.507] | — | 47.1% | 11.1% | 53.0% | 37.8% (19.4%) |
| Without sensorimotor (228) | 0.559 [0.530, 0.589] | 0.496 [0.461, 0.530] | +0.040 [+0.019, +0.063] | 43.6% | 13.8% | 51.2% | 37.0% (19.4%) |

Chance controls on the same sentences: constant key 0.873, another sentence's keys
0.690, LM alone 0.831. The LM weight chosen by cross-fitting was λ = 1 in both folds.
11% of test sentences miss some leading keystrokes (MEG–log alignment upstream);
CER is computed against the keystrokes present, as in the original metric.

### 4.2 Full study (19 participants; 521 test sentences, 19,974 keystrokes)

Generated by `paper/make_tables.py paper/results/full`; per-keystroke outputs and
training curves for every scenario are in `paper/results/full/<scenario>/`.

#### Sensor regions and time windows (test set; 95% bootstrap CI)

| Scenario | CER | CER + LM | Δ CER vs all (paired) | Top-1 | Hand errors | Within-hand acc. | Neighbour-key errors (chance) |
|---|---|---|---|---|---|---|---|
| All 306 sensors | 0.418 [0.407, 0.428] | 0.366 [0.354, 0.378] | — | 57.4% | 8.9% | 61.6% | 40.1% (19.4%) |
| Without sensorimotor sensors (228) | 0.457 [0.447, 0.468] | 0.404 [0.392, 0.417] | +0.040 [+0.033, +0.047] | 53.4% | 10.5% | 58.9% | 37.6% (19.4%) |
| Left language-area sensors only (78) | 0.546 [0.536, 0.556] | 0.513 [0.501, 0.524] | +0.129 [+0.120, +0.138] | 43.1% | 16.1% | 50.7% | 33.7% (19.4%) |
| Sensorimotor sensors only (78) | 0.561 [0.551, 0.570] | 0.536 [0.525, 0.546] | +0.143 [+0.133, +0.153] | 41.8% | 17.8% | 50.3% | 32.6% (19.4%) |
| All sensors, window ends at key press | 0.507 [0.497, 0.517] | 0.460 [0.449, 0.472] | +0.089 [+0.081, +0.098] | 47.6% | 16.4% | 56.5% | 34.0% (19.4%) |
| Without sensorimotor, window ends at key press | 0.550 [0.540, 0.560] | 0.499 [0.487, 0.511] | +0.133 [+0.124, +0.141] | 42.9% | 18.7% | 52.2% | 32.7% (19.4%) |

#### Chance-level controls (same test sentences)

| Decoder that ignores the brain | CER |
|---|---|
| Always the most frequent key | 0.871 [0.870, 0.873] |
| Keys of a different sentence | 0.715 [0.700, 0.731] |
| Language model alone | 0.830 [0.826, 0.834] |

#### Data scaling (fixed test set)

| Fraction of training sentences | CER | CER + LM | Top-1 |
|---|---|---|---|
| 0.1 | 0.831 [0.825, 0.836] | 0.761 [0.754, 0.769] | 14.7% |
| 0.25 | 0.664 [0.656, 0.672] | 0.619 [0.610, 0.628] | 31.4% |
| 0.5 | 0.542 [0.533, 0.550] | 0.504 [0.493, 0.515] | 44.8% |
| 1 | 0.418 [0.407, 0.428] | 0.366 [0.354, 0.378] | 57.4% |

Additional paired contrasts (same sentences): motor-only − language-only =
+0.014 [+0.003, +0.025]; prepress_no_motor − prepress_all = +0.043 [+0.037, +0.050],
the same cost of removing sensorimotor sensors as in the full window (+0.040).
Top-5 accuracy of the all-sensor model is 88.6%. The cross-fitted LM weight
ranged from λ = 0.25 (motor-only) to 1 (all, no_motor).

**Training progress.** Validation CER decreased steadily in every scenario
(all sensors: 0.861 after epoch 1, 0.592 after 4, 0.472 after 8, 0.440 after 15)
and was still decreasing at the 15-epoch budget (Fig. `learning_curves.png`).

**Data scaling.** Training subsets are nested (each fraction is a prefix of one
fixed permutation of training sentences) and the test set is fixed.
CER was 0.831, 0.664, 0.542 and 0.418 at 10, 25, 50 and 100% of training
sentences (CER + LM 0.761, 0.619, 0.504, 0.366). At 10% the model barely exceeds
the constant-key control; from 25% onward CER falls by ≈ 0.12 per doubling, with no
sign of saturation. Because the budget is fixed in epochs, smaller subsets also
receive proportionally fewer optimiser steps (885 vs 9,015); a step-matched 25% run
is queued to separate data from compute.

## 5. Discussion

**Sensorimotor sensors are not necessary.** Removing the 78 sensors over the
central sulcus costs 0.040 CER, about a tenth of the distance between the
all-sensor model and chance, and the cost is the same with the pre-press window
(0.043). Within-hand accuracy stays at 59% (chance ≈ 8%), so the remaining sensors
carry key identity, not only laterality.

**Language-area sensors carry as much as sensorimotor ones.** With equal sensor
counts, left temporal/frontal sensors decode slightly better than sensorimotor
sensors. This is hard to reconcile with a decoder that reads only finger motor
commands, but sensor-level regions overlap in the cortex they see.

**Information is available before the press.** A window ending at the key press
excludes fingertip feedback and most of the motor execution peak (~40 ms after the
press in Lévy et al.). It costs 0.089 CER, consistent with the published timing,
yet without sensorimotor sensors and without any post-press signal 43% of keys are
still exactly right.

**But the motor signature persists.** Neighbour-key errors remain at 33–40%
(chance 19%) in every scenario, including language-only and pre-press models. Two
accounts remain: (i) field spread lets sensorimotor sources reach distant sensors,
and (ii) keyboard topography is represented beyond primary motor cortex (e.g.
premotor or parietal planning). Sensor ablation cannot separate them; a
source-space analysis (projecting out the forward-model subspace of sensorimotor
cortex on a template brain coregistered with the digitised head shape, with a
size-matched control region and leakage estimates) is the natural next test.

**Data, not architecture, is the bottleneck at this scale.** The log-linear data
curve shows no saturation, in line with the scaling reported for Brain2Qwerty v2,
and validation CER was still falling at our epoch budget.

## 6. Limitations
- Sensor-space regions are coarse; source localisation (individual MRIs are not
  public) would be needed to attribute signal to cortex.
- Fast profile and a fixed 15-epoch budget: absolute CERs are higher than the
  paper's; conclusions concern *relative* differences between matched scenarios.
- Healthy typists: decoding in people who cannot move remains untested; removing
  motor sensors is a proxy, not a substitute.
- A single seed per scenario (laptop budget); bootstrap CIs reflect test-sentence
  variability, not training variability.

## 7. Reproducibility
Branch `mac-mps-research`: `SETUP_MAC.md`, `scripts_mac/stream_pipeline.py`
(data), `scripts_mac/run_queue.sh` (all scenarios), `brain2qwerty_v1/scripts/analyze.py`
(metrics, LM), `paper/make_tables.py` (this document's tables).

## References
- Boto E. et al. (2018). Moving magnetoencephalography towards real-world applications with a wearable system. *Nature* 555, 657–661.
- Card N. S. et al. (2024). An accurate and rapidly calibrating speech neuroprosthesis. *NEJM* 391, 609–618.
- Défossez A. et al. (2023). Decoding speech perception from non-invasive brain recordings. *Nature Machine Intelligence* 5, 1097–1107.
- Lévy J. et al. (2025). Brain-to-Text Decoding: A Non-invasive Approach via Typing. arXiv:2502.17480 (Nature Neuroscience, 2026).
- Willett F. R. et al. (2021). High-performance brain-to-text communication via handwriting. *Nature* 593, 249–254.
- Willett F. R. et al. (2023). A high-performance speech neuroprosthesis. *Nature* 620, 1031–1036.
- Zhang M., Lévy J. et al. (2025). From Thought to Action: How a Hierarchy of Neural Dynamics Supports Language Production. arXiv:2502.07429.
- Zhang M., Lévy J. et al. (2026). Accurate Decoding of Natural Sentences from Non-Invasive Brain Recordings (Brain2Qwerty v2), preprint.
