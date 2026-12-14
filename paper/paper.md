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
more training data? In a two-participant pilot, removing the 78 sensors over
sensorimotor cortex raised CER by only 0.040 (paired 95% CI 0.019–0.063; 0.519 → 0.559),
and the decoder kept selecting the exact key 51% of the time once the typing hand
was known (chance ≈ 8%). Full 19-participant results are pending.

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

### 4.2 Full study (19 participants)

Pending — generated by `paper/make_tables.py paper/results/full`.

## 5. Discussion

*Preliminary, based on the pilot.* Removing sensorimotor sensors costs little
accuracy, and within-hand key identity stays far above chance, so the decoder is not
a left/right-hand classifier. However, the neighbour-key error signature of motor
topography (37–38% vs 19% chance) is unchanged without those sensors: either motor
fields reach the remaining sensors by spread, or key layout is coded beyond primary
motor cortex. The pre-press window and region-restricted models in the full study
are designed to separate these accounts.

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
