# Can we read typing from the brain without the motor cortex?

*Independent study built on Meta's open-source [Brain2Qwerty](https://github.com/facebookresearch/brain2qwerty)
code and the public [SpanishBCBL](https://huggingface.co/datasets/bcbl190626/SpanishBCBL)
dataset recorded at the [BCBL](https://www.bcbl.eu/). Not affiliated with Meta or the BCBL.
Everything here ran on one laptop (Apple M4 Pro, 48 GB).*

> **Status:** full study done (19 people, 9 experiments, 521 test sentences,
> 19,974 test keystrokes). Paper draft: [paper/paper.md](paper/paper.md).
> Full tables: [paper/results/full/results.md](paper/results/full/results.md).

## The question, in plain words

People typed sentences while a **magnetoencephalography (MEG)** scanner recorded the
tiny magnetic fields their brains produce, using 306 sensors around the head.
Meta's Brain2Qwerty model learns to guess, from that brain activity alone, which key
was pressed.

It works surprisingly well, but there is a catch the authors themselves point out:
the model may mostly be reading the **motor cortex**, the strip of brain that moves
the fingers. If so, it would be decoding *finger movements*, not *language*, and it
might not help people who cannot move, who are the people brain-computer
interfaces are meant for.

So we asked three things:

1. **What happens if we take the motor-cortex sensors away**, or keep only the
   sensors over the brain's language areas?
2. **Does training make steady progress?**
3. **Does more data keep helping?**

## How to read the numbers

- **Character error rate (CER):** the fraction of characters the model gets wrong.
  0 is perfect. Decoders that ignore the brain score 0.72–0.87.
- **Hand errors:** how often the model picks a key typed by the *wrong hand*.
- **Within-hand accuracy:** among keystrokes where the hand is right, how often the
  exact key is right. Chance is about 8%.
- **Language model (LM):** like a phone keyboard's autocorrect, a model of which
  letters usually follow which in Spanish. It is never shown the test sentences.
- **[a, b]** is a 95% confidence interval. **Δ** compares each experiment with the
  all-sensor model *on the same sentences*, which makes small differences measurable.

## 1. Removing the motor-cortex sensors

![CER by scenario](paper/results/full/figures/cer_by_scenario.png)

| Which sensors the model sees | Error rate | … with LM | Δ vs all sensors | Exact key right | Wrong hand | Right key, given right hand |
|---|---|---|---|---|---|---|
| All 306 | **0.418** | **0.366** | — | 57% | 9% | 62% |
| All except the 78 over motor cortex | **0.457** | **0.404** | +0.040 [+0.033, +0.047] | 53% | 11% | 59% |
| Only 78 over left language areas | 0.546 | 0.513 | +0.129 [+0.120, +0.138] | 43% | 16% | 51% |
| Only the 78 over motor cortex | 0.561 | 0.536 | +0.143 [+0.133, +0.153] | 42% | 18% | 50% |
| All 306, but only brain activity **before** the key press | 0.507 | 0.460 | +0.089 [+0.081, +0.098] | 48% | 16% | 57% |
| No motor sensors **and** only before the key press | 0.550 | 0.499 | +0.133 [+0.124, +0.141] | 43% | 19% | 52% |

For comparison: always guessing the most common key scores 0.871, using another
sentence's keys 0.715, and the language model alone 0.830.

**What we found:**

1. **Decoding barely needs the motor-cortex sensors.** Removing them raises the
   error rate by only 0.04, from 0.418 to 0.457. The model is still far better than
   chance.
2. **Language-area sensors on their own decode typing**, and slightly *better*
   than the same number of motor-cortex sensors (0.546 vs 0.561; paired
   difference 0.014 [0.003, 0.025]).
3. **The brain announces the key before the finger moves.** With only the half
   second *before* each key press, and with no motor-cortex sensors at all, the
   model still gets 43% of keys exactly right (0.550 error rate). Activity after
   the press helps (0.418 vs 0.507), but is not required.
4. **It is not just "left hand or right hand".** Even when the hand is known, the
   model picks the exact key 50–62% of the time, versus about 8% by chance.
5. **A motor fingerprint remains everywhere.** When wrong, every model picks a
   physically neighbouring key 33–40% of the time (chance: 19%). Magnetic fields
   spread across the head, so sensors far from motor cortex still pick up some of
   it; or the keyboard layout is also represented outside motor cortex. Sensor
   groups cannot tell these apart; that is the next step (below).

## 2. Training makes steady progress

![Learning curves](paper/results/full/figures/learning_curves.png)

Each line is one experiment. The error rate on held-out sentences falls with every
epoch (one pass through the training data): from 0.86 to 0.44 for the all-sensor
model. Most curves are still sloping down at epoch 15, the laptop budget, so longer
training should help further.

## 3. More data keeps helping

![Data scaling](paper/results/full/figures/data_scaling.png)

| Training sentences used | Error rate | … with LM | Exact key right |
|---|---|---|---|
| 10% | 0.831 | 0.761 | 15% |
| 25% | 0.664 | 0.619 | 31% |
| 50% | 0.542 | 0.504 | 45% |
| 100% | **0.418** | **0.366** | **57%** |

The test sentences are identical in every row, and each smaller training set is
contained in the larger ones. With 10% of the sentences the model barely learns
(0.83, about chance). From 25% on, every doubling of the data lowers the error rate
by about 0.12, and the line shows no sign of flattening: recording more typing
would likely improve the decoder further.

One caveat: every run trained for 15 passes over *its own* data, so smaller sets
also got fewer training steps (885 at 10% vs 9,015 at 100%). A follow-up gives the
25% set as many steps as the full set, to separate "more data" from "more training".

## How this compares with Meta's paper

Meta reports an error rate of about 0.32 on this dataset with a model twice as wide
trained much longer on GPUs. Our laptop runs (smaller model, 15 epochs) reach 0.37
with the language model. All experiments here use the same settings, so the
*differences* between them are what matter.

## Caveats

- Sensor groups are a coarse stand-in for brain areas, because magnetic fields
  spread several centimetres. A lead-field audit (see
  [paper/source_localization.md](paper/source_localization.md)) puts a number on it:
  the sensors kept in "no motor" still carry roughly 40–65% of the motor-cortex
  signal. The +0.040 cost of removing them is therefore a **lower bound** on how much
  the decoder relies on motor cortex.
- One training run per experiment; the confidence intervals reflect variation
  across test sentences, not across training runs.
- Participants are healthy typists. Removing motor sensors is a proxy for, not a
  test of, decoding in people who cannot move.

## What's next

- **Source-space analysis (in progress):** use the head-shape points stored with each
  recording to place the sensors on a template brain, then project out every signal
  direction that motor cortex can produce, with a same-size control. Plan, audit and
  a review of the forward-subtraction approach:
  [paper/source_localization.md](paper/source_localization.md).
- **A size-matched control:** remove 78 sensors *away* from motor cortex, to check
  that the 0.04 cost comes from losing motor information and not just from losing
  sensors.
- **Longer training and Meta's full-size model** (running now on the same laptop).

## Reproduce it

[SETUP_MAC.md](SETUP_MAC.md) covers installation, the data pipeline (188 GB
download reduced to ~50 GB and checksum-verified), every experiment and the
analysis. Each result folder in [paper/results](paper/results) contains the
per-keystroke model outputs and training curves, so the numbers can be re-analysed
without retraining.

## Credits

Code: Lévy, Zhang, Pinet, Rapin, Banville, d'Ascoli, King (Meta), CC BY-NC 4.0.
Data: Pinet et al., BCBL. Papers: [Brain2Qwerty v1](https://arxiv.org/abs/2502.17480),
[Brain2Qwerty v2](https://facebookresearch.github.io/brain2qwerty/assets/brain2qwerty_v2.pdf).
