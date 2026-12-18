#!/usr/bin/env python3
"""Does any linguistic (context) information survive motor removal?

For each test keystroke: is the decoder's top-1 key correct, and how predictable
was the typed character from the preceding typed text (6-gram character LM fit
on the training sentences only)? The *context effect* is the accuracy gain on
high- vs low-predictability keystrokes, computed **within each character** (a
median split per character, averaged with keystroke weights), so letter
frequency cannot produce it. A decoder of pure finger movements should show
none beyond what the network's own sentence-level layers learn from text, which
the "random 10 only" model (no usable brain signal) measures.

Usage: python paper/context_effect.py  ->  paper/results/motor_study/context_effect.{md,json}
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain2qwerty_v1.lm import CharNgram  # noqa: E402
from brain2qwerty_v1.scripts.analyze import ALPHABET, normalize  # noqa: E402

R = Path(__file__).resolve().parent / "results"
RUNS = {
    "baseline (s33)": "full/all", "baseline (s34)": "motor_func_seeds/all_s34",
    "remove random 10": "motor_func/rand_10", "remove motor 10": "motor_func/mfunc_10",
    "remove motor 10 (s34)": "motor_func_seeds/mfunc_10_s34", "remove motor 20": "motor_func/mfunc_20",
    "pre-press baseline": "full/prepress_all", "pre-press remove motor 10": "motor_func/prepress_mfunc_10",
    "keep motor 10 only": "motor_keep/mkeep_10", "keep random 10 only": "motor_keep/rkeep_10",
}


def keystrokes(run: str, lm: CharNgram):
    d = json.load(gzip.open(R / run / "test_predictions.json.gz"))
    sent, char, correct, lp = [], [], [], []
    for si, v in enumerate(d.values()):
        typed = json.loads(v["typed"]) if isinstance(v["typed"], str) else v["typed"]
        pred = json.loads(v["pred"]) if isinstance(v["pred"], str) else v["pred"]
        text = ""
        for t, p in zip(typed, pred):
            c = ALPHABET[t]
            sent.append(si); char.append(c); correct.append(t == p)
            lp.append(lm.logp(lm.context(text), c))
            text += c
    return np.array(sent), np.array(char), np.array(correct, float), np.array(lp)


def effect(char, correct, lp, idx=None):
    if idx is not None:
        char, correct, lp = char[idx], correct[idx], lp[idx]
    num = den = 0.0
    for c in np.unique(char):
        m = char == c
        if m.sum() < 40:
            continue
        hi = lp[m] > np.median(lp[m])
        if hi.sum() < 10 or (~hi).sum() < 10:
            continue
        num += m.sum() * (correct[m][hi].mean() - correct[m][~hi].mean())
        den += m.sum()
    return num / den


def main() -> None:
    train = Path.home() / "brain2qwerty_data/lm/train_all.txt"
    lm = CharNgram(6).fit(normalize(x) for x in train.read_text().splitlines() if x.strip())
    out, lines = {}, ["| Model | Top-1 key acc | Context effect (within-character, pp) [95% CI] |", "|---|---|---|"]
    rng = np.random.default_rng(0)
    for name, run in RUNS.items():
        if not (R / run / "test_predictions.json.gz").exists():
            continue
        sent, char, correct, lp = keystrokes(run, lm)
        e = effect(char, correct, lp)
        ids = np.unique(sent)
        by = {s: np.flatnonzero(sent == s) for s in ids}
        boots = [effect(char, correct, lp, np.concatenate([by[s] for s in rng.choice(ids, len(ids))]))
                 for _ in range(300)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        out[name] = {"run": run, "top1": float(correct.mean()), "context_effect": e, "ci": [lo, hi]}
        lines.append(f"| {name} | {correct.mean():.3f} | {100 * e:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] |")
        print(lines[-1], flush=True)
    OUT = R / "motor_study"
    (OUT / "context_effect.json").write_text(json.dumps(out, indent=1))
    (OUT / "context_effect.md").write_text(
        "Accuracy on high- minus low-predictability keystrokes of the same character "
        "(6-gram LM on training sentences; median split per character; 95% CI by "
        "bootstrapping test sentences).\n\n" + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
