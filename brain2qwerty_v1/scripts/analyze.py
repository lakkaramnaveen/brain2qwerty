import argparse
import json
import multiprocessing as mp
import random
import re
from collections import Counter
from pathlib import Path

import Levenshtein
import numpy as np

from ..lm import ALPHABET, CharNgram, beam_decode, greedy_text, normalize

# Touch-typing hand assignment on a (Spanish) QWERTY layout. Space, special and
# number keys belong to neither hand and are excluded from hand metrics.
LEFT, RIGHT = set("qwertasdfgzxcvb"), set("yuiophjklnm")
_ROWS, _STAGGER = ["qwertyuiop", "asdfghjkl", "zxcvbnm"], [0.0, 0.25, 0.75]
KEY_POS = {
    c: (r, j + _STAGGER[r]) for r, row in enumerate(_ROWS) for j, c in enumerate(row)
}


def hand(c: str) -> str | None:
    return "L" if c in LEFT else "R" if c in RIGHT else None


def neighbours(a: str, b: str) -> bool:
    """Physically adjacent letter keys (same or adjacent row, < 1.3 keys apart)."""
    if a not in KEY_POS or b not in KEY_POS or a == b:
        return False
    (ra, ca), (rb, cb) = KEY_POS[a], KEY_POS[b]
    return abs(ra - rb) <= 1 and abs(ca - cb) < 1.3


def cer(pred: str, true: str) -> float:
    return Levenshtein.distance(pred, true) / max(len(true), 1)


def bootstrap(values, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean and 95% bootstrap confidence interval (resampling sentences)."""
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (n, len(v)))].mean(axis=1)
    return (
        float(v.mean()),
        float(np.percentile(means, 2.5)),
        float(np.percentile(means, 97.5)),
    )


def load_predictions(path: Path) -> list[dict]:
    """Read the test-time callback output into per-sentence log-probabilities."""
    sents = []
    for uid, d in json.loads(path.read_text()).items():
        logits = np.asarray(d["logits"], dtype=np.float64)
        sents.append(
            {
                "uid": uid,
                "logp": logits - np.logaddexp.reduce(logits, axis=1, keepdims=True),
                "typed": "".join(ALPHABET[i] for i in d["typed"]),
                "true": d["true"],
            }
        )
    return sents


def keystroke_metrics(sents: list[dict]) -> dict:
    """Top-k accuracy, hand error rate, within-hand accuracy, neighbour errors."""
    c = Counter()
    for s in sents:
        ranked = np.argsort(s["logp"], axis=1)[:, ::-1]
        for k, true in enumerate(s["typed"]):
            idx, pred = ALPHABET.index(true), ALPHABET[ranked[k, 0]]
            c["n"] += 1
            c["top1"] += ranked[k, 0] == idx
            c["top5"] += idx in ranked[k, :5]
            if pred != true and true in KEY_POS and pred in KEY_POS:
                c["letter_err"] += 1
                c["neighbour_err"] += neighbours(true, pred)
            if hand(true) and hand(pred):
                c["hand_n"] += 1
                if hand(true) != hand(pred):
                    c["hand_err"] += 1
                else:
                    c["within_ok"] += pred == true
    letters = list(KEY_POS)
    chance = np.mean(
        [np.mean([neighbours(a, b) for b in letters if b != a]) for a in letters]
    )
    within_n = c["hand_n"] - c["hand_err"]
    return {
        "top1_acc": c["top1"] / c["n"],
        "top5_acc": c["top5"] / c["n"],
        "hand_error_rate": c["hand_err"] / max(c["hand_n"], 1),
        "within_hand_acc": c["within_ok"] / max(within_n, 1),
        "neighbour_error_frac": c["neighbour_err"] / max(c["letter_err"], 1),
        "neighbour_error_chance": float(chance),
        "n_keystrokes": c["n"],
    }


def chance_controls(sents: list[dict]) -> dict:
    """CER of decoders that ignore the brain signal."""
    typed = [s["typed"] for s in sents]
    prior = Counter("".join(typed)).most_common(1)[0][0]
    shuffled = typed[:]
    random.Random(0).shuffle(shuffled)  # another sentence's keys, length-matched
    return {
        "cer_prior_constant": bootstrap([cer(prior * len(t), t) for t in typed]),
        "cer_shuffled_sentence": bootstrap(
            [cer((o * 10)[: len(t)], t) for o, t in zip(shuffled, typed)]
        ),
    }


def build_corpus(
    train_sentences: Path | None, lm_corpus: list[Path], exclude: set[str], max_chars: int
) -> tuple[list[str], int]:
    """LM training text; any line containing a test sentence is dropped (leakage)."""
    guard = re.compile(
        "|".join(re.escape(t) for t in sorted(exclude) if len(t) > 15) or "$^"
    )
    corpus = []
    if train_sentences:
        corpus += [
            normalize(x) for x in train_sentences.read_text().splitlines() if x.strip()
        ]
    total = dropped = 0
    for f in lm_corpus:
        if f.suffix == ".parquet":
            import pandas as pd

            texts = pd.read_parquet(f, columns=["text"])["text"]
        else:
            texts = f.read_text().splitlines()
        for text in texts:
            for line in map(normalize, text.split("\n")):
                if len(line) < 20:
                    continue
                if guard.search(line):
                    dropped += 1
                    continue
                corpus.append(line)
                total += len(line)
            if total > max_chars:
                break
    return corpus, dropped


_WORKER_LM: CharNgram | None = None


def _init_worker(lm: CharNgram) -> None:
    global _WORKER_LM
    _WORKER_LM = lm


def _decode(job: tuple) -> str:
    logprobs, weight, topk = job
    return beam_decode(logprobs, _WORKER_LM, weight, topk=topk)


def lm_decoding(
    sents: list[dict], lm: CharNgram, weights: list[float], workers: int
) -> dict:
    """Beam search with the LM; the LM weight is chosen by 2-fold cross-fitting.

    Sentences are split in two halves: the weight that is best on one half is
    scored on the other, so no sentence is scored with a weight tuned on itself.
    """
    # spawn: fork is unsafe once torch threads exist; the LM is sent once per worker
    with mp.get_context("spawn").Pool(workers, _init_worker, (lm,)) as pool:
        decoded = {
            w: pool.map(_decode, [(s["logp"], w, 6) for s in sents], chunksize=8)
            for w in weights
        }
        # LM-only control: flat brain evidence, every key is a candidate
        flat = [(np.zeros_like(s["logp"]), 1.0, len(ALPHABET)) for s in sents]
        lm_only = pool.map(_decode, flat, chunksize=8)
    per_w = {
        w: np.array([cer(d, s["typed"]) for d, s in zip(decoded[w], sents)])
        for w in weights
    }
    order = list(range(len(sents)))
    random.Random(1).shuffle(order)
    folds, final, chosen = [order[::2], order[1::2]], np.empty(len(sents)), []
    for k in range(2):
        tune, test = folds[k], folds[1 - k]
        w = min(weights, key=lambda w: per_w[w][tune].mean())
        chosen.append(w)
        final[test] = per_w[w][test]
    best = min(weights, key=lambda w: per_w[w].mean())
    return {
        "cer_by_weight": {str(w): float(v.mean()) for w, v in per_w.items()},
        "lm_weight_chosen": chosen,
        "cer_lm_crossfit": bootstrap(final),
        "cer_lm_only_control": bootstrap(
            [cer(d, s["typed"]) for d, s in zip(lm_only, sents)]
        ),
        "examples": [
            {
                "typed": s["typed"],
                "greedy": greedy_text(s["logp"]),
                "lm": decoded[best][j],
            }
            for j, s in enumerate(sents[:8])
        ],
    }


def analyze(
    sents: list[dict],
    train_sentences: Path | None = None,
    lm_corpus: list[Path] = (),
    order: int = 6,
    weights=(0, 0.5, 1, 2),
    workers: int = 8,
    max_corpus_chars: int = 30_000_000,
) -> dict:
    res = {
        "n_sentences": len(sents),
        **keystroke_metrics(sents),
        **chance_controls(sents),
    }
    res["cer_greedy"] = bootstrap(
        [cer(greedy_text(s["logp"]), s["typed"]) for s in sents]
    )
    if train_sentences or lm_corpus:
        test_texts = {s["typed"] for s in sents} | {normalize(s["true"]) for s in sents}
        corpus, dropped = build_corpus(
            train_sentences, list(lm_corpus), test_texts, max_corpus_chars
        )
        lm = CharNgram(order).fit(corpus)
        res["lm_corpus_chars"] = sum(map(len, corpus))
        res["lm_corpus_lines_dropped_leakage"] = dropped
        res.update(lm_decoding(sents, lm, list(weights), workers))
    return res


def main(argv=None):
    p = argparse.ArgumentParser(description="CER/HER analysis + n-gram LM decoding")
    p.add_argument("--input", type=Path, required=True, help="test_all_sentences.json")
    p.add_argument(
        "--lm-corpus",
        type=Path,
        nargs="*",
        default=[],
        help="text/parquet files for the LM (test sentences are removed)",
    )
    p.add_argument("--train-sentences", type=Path, help="one training sentence per line")
    p.add_argument("--order", type=int, default=6)
    p.add_argument("--max-corpus-chars", type=int, default=30_000_000)
    p.add_argument("--weights", default="0,0.25,0.5,0.75,1,1.5,2")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    res = analyze(
        load_predictions(a.input),
        a.train_sentences,
        a.lm_corpus,
        a.order,
        [float(w) for w in a.weights.split(",")],
        a.workers,
        a.max_corpus_chars,
    )
    text = json.dumps(res, indent=1)
    print(text)
    if a.out:
        a.out.write_text(text)


if __name__ == "__main__":
    main()
