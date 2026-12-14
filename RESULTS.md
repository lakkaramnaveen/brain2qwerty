# Can we read typing from the brain without the motor cortex?

*Independent study built on Meta's open-source [Brain2Qwerty](https://github.com/facebookresearch/brain2qwerty)
code and the public [SpanishBCBL](https://huggingface.co/datasets/bcbl190626/SpanishBCBL)
dataset recorded at the [BCBL](https://www.bcbl.eu/). Not affiliated with Meta or the BCBL.
Everything here ran on one laptop (Apple M4 Pro).*

> **Status:** the results below are a **pilot** (2 people, ~100 training sentences).
> The full study (19 people, 9 experiments) is running; this page will be updated
> as each experiment finishes. Paper draft: [paper/paper.md](paper/paper.md).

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

So we asked: **what happens if we take the motor-cortex sensors away?**

## How to read the numbers

- **Character error rate (CER):** the fraction of characters the model gets wrong.
  0 is perfect. Guessing gives about 0.7–0.9.
- **Hand errors:** how often the model picks a key typed by the *wrong hand*.
  If the model only knew "left or right hand moved", this would be its only skill.
- **Within-hand accuracy:** among keystrokes where the hand is right, how often the
  exact key is right. Chance is about 8%.
- **Language model (LM):** like a phone keyboard's autocorrect, a model of which
  letters usually follow which in Spanish. It is never shown the test sentences.

## Pilot results

![CER by scenario](paper/results/pilot/figures/cer_by_scenario.png)

| | All 306 sensors | Without the 78 sensors over motor cortex |
|---|---|---|
| Character error rate | **0.52** | **0.56** |
| … with language model | **0.47** | **0.50** |
| Exact key correct | 47% | 44% |
| Wrong hand | 11% | 14% |
| Right key, given the right hand | 53% | 51% |

For comparison, decoders that ignore the brain score 0.69 (another sentence's
keys) and 0.83 (language model alone).

**What this suggests (preliminary):**

1. **Decoding survives without the motor-cortex sensors.** Removing them costs
   4 percentage points of CER (paired 95% CI: +1.9 to +6.3), far less than the gap
   to chance.
2. **It is not just "which hand".** Even when the hand is known, the model picks
   the exact key 51–53% of the time, versus ~8% by chance.
3. **The motor fingerprint persists.** When the model is wrong, it picks a
   physically neighbouring key 37% of the time (chance: 19%), with or without the
   motor-cortex sensors. Either motor signals still reach the remaining sensors
   (magnetic fields spread), or the keyboard layout is also represented outside
   primary motor cortex. The full study tests this with a window that **ends at the
   key press**, before any feedback from the fingertip.

**Caveats.** Two people only; one training run per condition; sensor groups are a
coarse proxy for brain areas. Full tables: [pilot/results.md](paper/results/pilot/results.md).

## The full study (running)

| Experiment | What it tests |
|---|---|
| All sensors | reference |
| Without motor cortex | is decoding motor-only? |
| Left language areas only | can language regions alone decode typing? |
| Motor cortex only | how much do motor sensors carry by themselves? |
| Window ends at key press (with/without motor) | is the movement itself or its feedback needed? |
| 10%, 25%, 50%, 100% of training data | does more data keep helping? |

## Reproduce it

[SETUP_MAC.md](SETUP_MAC.md) covers installation, the data pipeline (188 GB
download reduced to ~50 GB and checksum-verified), every experiment and the
analysis. Each result folder in [paper/results](paper/results) contains the
per-keystroke model outputs, so the numbers can be re-analysed without retraining.

## Credits

Code: Lévy, Zhang, Pinet, Rapin, Banville, d'Ascoli, King (Meta), CC BY-NC 4.0.
Data: Pinet et al., BCBL. Papers: [Brain2Qwerty v1](https://arxiv.org/abs/2502.17480),
[Brain2Qwerty v2](https://facebookresearch.github.io/brain2qwerty/assets/brain2qwerty_v2.pdf).
