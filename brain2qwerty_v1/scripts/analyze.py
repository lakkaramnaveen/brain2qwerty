import argparse
import json
import math
import random
import unicodedata
from collections import Counter, defaultdict
from functools import lru_cache
import multiprocessing as mp
from pathlib import Path

import Levenshtein
import numpy as np

from ..utils import CHAR_INDEX

ALPHABET = [CHAR_INDEX[i] for i in range(len(CHAR_INDEX))]  # index -> char
SPACE, SPECIAL, NUMBER = 8, 13, 28
# Touch-typing hand assignment on a (Spanish) QWERTY layout; space/special/number
# keys are excluded from hand metrics.
LEFT = set("qwertasdfgzxcvb")
RIGHT = set("yuiophjklnm")


_ROWS = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]
_OFFSET = [0.0, 0.25, 0.75]  # physical stagger of QWERTY rows
KEY_POS = {c: (r, j + _OFFSET[r]) for r, row in enumerate(_ROWS) for j, c in enumerate(row)}


def neighbours(a: str, b: str) -> bool:
    """Physically adjacent letter keys (same or adjacent row, < 1.3 keys apart)."""
    if a not in KEY_POS or b not in KEY_POS or a == b:
        return False
    (ra, ca), (rb, cb) = KEY_POS[a], KEY_POS[b]
    return abs(ra - rb) <= 1 and abs(ca - cb) < 1.3


def hand(c: str) -> str | None:
    return "L" if c in LEFT else "R" if c in RIGHT else None


def normalize(text: str) -> str:
    """Map free text onto the decoder's 29-symbol alphabet."""
    out = []
    for ch in unicodedata.normalize("NFD", text.lower()):
        if unicodedata.category(ch) == "Mn":
            continue  # strip accents (á -> a), as the study preprocessing does
        if "a" <= ch <= "z" or ch == " ":
            out.append(ch)
        elif ch.isdigit():
            out.append("9")
        elif ch.isspace():
            out.append(" ")
        else:
            out.append("@")
    return " ".join("".join(out).split())


class CharNgram:
    """Interpolated Witten-Bell character n-gram LM (pure Python)."""

    def __init__(self, order: int = 6):
        self.order = order
        self.counts: list[dict[str, Counter]] = [defaultdict(Counter) for _ in range(order)]
        self.V = len(ALPHABET)

    def fit(self, sentences):
        for s in sentences:
            s = "^" * (self.order - 1) + s
            for i in range(self.order - 1, len(s)):
                for n in range(self.order):
                    self.counts[n][s[i - n : i]][s[i]] += 1
        self.totals = [{h: sum(c.values()) for h, c in cn.items()} for cn in self.counts]
        self.types = [{h: len(c) for h, c in cn.items()} for cn in self.counts]
        return self

    @lru_cache(maxsize=2_000_000)
    def logp(self, hist: str, ch: str) -> float:
        p = 1.0 / self.V
        for n in range(self.order):
            h = hist[len(hist) - n :] if n else ""
            if len(h) < n:
                break
            tot = self.totals[n].get(h)
            if not tot:
                continue
            t = self.types[n][h]
            lam = tot / (tot + t)
            p = lam * self.counts[n][h][ch] / tot + (1 - lam) * p
        return math.log(p)


_LM: CharNgram | None = None


def beam_decode(logprobs: np.ndarray, weight: float, beam: int = 16, topk: int = 6) -> str:
    """Per-keystroke beam search: log p(brain) + weight * log p(LM)."""
    pad = "^" * (_LM.order - 1)
    hyps = [(0.0, "")]
    for lp in logprobs:
        cand_idx = np.argsort(lp)[::-1][:topk] if weight > 0 else [int(np.argmax(lp))]
        new = []
        for score, text in hyps:
            hist = (pad + text)[-(_LM.order - 1) :]
            for i in cand_idx:
                ch = ALPHABET[i]
                lm = _LM.logp(hist, ch) if weight > 0 else 0.0
                new.append((score + lp[i] + weight * lm, text + ch))
        new.sort(key=lambda x: -x[0])
        hyps = new[:beam]
    return hyps[0][1]


def _init_worker(lm):
    global _LM
    _LM = lm


def _decode_job(args):
    logprobs, weight, *rest = args
    return beam_decode(logprobs, weight, topk=rest[0] if rest else 6)


def cer(pred: str, true: str) -> float:
    return Levenshtein.distance(pred, true) / max(len(true), 1)


def bootstrap(values, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    v = np.asarray(values)
    means = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)]
    return float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def load_predictions(path: Path):
    data = json.loads(path.read_text())
    sents = []
    for uid, d in data.items():
        logits = np.asarray(d["logits"], dtype=np.float64)
        logp = logits - np.logaddexp.reduce(logits, axis=1, keepdims=True)
        typed = "".join(ALPHABET[i] for i in d["typed"])
        sents.append({"uid": uid, "logp": logp, "typed": typed, "true": d["true"]})
    return sents


def keystroke_metrics(sents):
    top1 = top5 = n = 0
    hand_n = hand_err = within_n = within_ok = 0
    err_n = err_nb = 0
    letters = list(KEY_POS)
    chance_nb = np.mean([np.mean([neighbours(a, b) for b in letters if b != a]) for a in letters])
    for s in sents:
        order = np.argsort(s["logp"], axis=1)[:, ::-1]
        for k, c in enumerate(s["typed"]):
            idx = ALPHABET.index(c)
            n += 1
            top1 += order[k, 0] == idx
            top5 += idx in order[k, :5]
            pred_c = ALPHABET[order[k, 0]]
            if c in KEY_POS and pred_c in KEY_POS and pred_c != c:
                err_n += 1
                err_nb += neighbours(c, pred_c)
            h_true, h_pred = hand(c), hand(pred_c)
            if h_true and h_pred:
                hand_n += 1
                hand_err += h_true != h_pred
                if h_true == h_pred:
                    within_n += 1
                    within_ok += order[k, 0] == idx
    return {
        "top1_acc": top1 / n,
        "top5_acc": top5 / n,
        "hand_error_rate": hand_err / max(hand_n, 1),
        "within_hand_acc": within_ok / max(within_n, 1),
        "neighbour_error_frac": err_nb / max(err_n, 1),
        "neighbour_error_chance": float(chance_nb),
        "n_keystrokes": n,
    }


def main(argv=None):
    global _LM
    p = argparse.ArgumentParser(description="CER/HER analysis + n-gram LM decoding")
    p.add_argument("--input", type=Path, required=True, help="test_all_sentences.json")
    p.add_argument("--lm-corpus", type=Path, nargs="*", default=[],
                   help="text/parquet files for the LM (test sentences are removed)")
    p.add_argument("--train-sentences", type=Path, help="one training sentence per line")
    p.add_argument("--order", type=int, default=6)
    p.add_argument("--max-corpus-chars", type=int, default=30_000_000)
    p.add_argument("--weights", default="0,0.25,0.5,0.75,1,1.5,2")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)

    sents = load_predictions(a.input)
    test_texts = {s["typed"] for s in sents} | {normalize(s["true"]) for s in sents}
    res = {"n_sentences": len(sents), **keystroke_metrics(sents)}

    # chance-level controls
    freq = Counter("".join(s["typed"] for s in sents))
    prior = freq.most_common(1)[0][0]
    res["cer_prior_constant"] = bootstrap([cer(prior * len(s["typed"]), s["typed"]) for s in sents])
    rng = random.Random(0)
    shuffled = [s["typed"] for s in sents]
    rng.shuffle(shuffled)  # another sentence's typing, length-matched by truncation/padding
    res["cer_shuffled_sentence"] = bootstrap(
        [cer((o * 10)[: len(s["typed"])], s["typed"]) for o, s in zip(shuffled, sents)]
    )
    res["cer_greedy"] = bootstrap(
        [cer("".join(ALPHABET[i] for i in s["logp"].argmax(1)), s["typed"]) for s in sents]
    )

    if a.lm_corpus or a.train_sentences:
        import re

        guard = re.compile("|".join(re.escape(t) for t in sorted(test_texts) if len(t) > 15) or "$^")
        corpus, total, dropped = [], 0, 0
        if a.train_sentences:
            corpus += [normalize(l) for l in a.train_sentences.read_text().splitlines() if l.strip()]
        for f in a.lm_corpus:
            if f.suffix == ".parquet":
                import pandas as pd
                texts = pd.read_parquet(f, columns=["text"])["text"]
            else:
                texts = f.read_text().splitlines()
            for t in texts:
                for line in t.split("\n"):
                    line = normalize(line)
                    if len(line) < 20:
                        continue
                    # leakage guard: drop any corpus line containing a test sentence
                    if guard.search(line):
                        dropped += 1
                        continue
                    corpus.append(line)
                    total += len(line)
                if total > a.max_corpus_chars:
                    break
        _LM = CharNgram(a.order).fit(corpus)
        res["lm_corpus_chars"] = sum(map(len, corpus))
        res["lm_corpus_lines_dropped_leakage"] = dropped
        weights = [float(w) for w in a.weights.split(",")]

        # 2-fold cross-fitting: choose the LM weight on one half, score the other
        idx = list(range(len(sents)))
        random.Random(1).shuffle(idx)
        folds = [idx[::2], idx[1::2]]
        # spawn (fork is unsafe once torch threads exist); LM shipped once per worker
        with mp.get_context("spawn").Pool(a.workers, _init_worker, (_LM,)) as pool:
            decoded = {
                w: pool.map(_decode_job, [(s["logp"], w) for s in sents], chunksize=8)
                for w in weights
            }
            # LM-only control: flat brain evidence, LM picks the string
            # all 29 keys must be candidates, else top-k of a flat row is arbitrary
            flat = [(np.zeros_like(s["logp"]), 1.0, len(ALPHABET)) for s in sents]
            lm_only = pool.map(_decode_job, flat, chunksize=8)
        per_w = {w: np.array([cer(d, s["typed"]) for d, s in zip(decoded[w], sents)]) for w in weights}
        res["cer_by_weight"] = {str(w): float(v.mean()) for w, v in per_w.items()}
        final = np.empty(len(sents))
        chosen = []
        for k in range(2):
            tune, test = folds[k], folds[1 - k]
            w = min(weights, key=lambda w: per_w[w][tune].mean())
            chosen.append(w)
            final[test] = per_w[w][test]
        res["lm_weight_chosen"] = chosen
        res["cer_lm_crossfit"] = bootstrap(final)
        res["cer_lm_only_control"] = bootstrap([cer(d, s["typed"]) for d, s in zip(lm_only, sents)])
        best = min(weights, key=lambda w: per_w[w].mean())
        res["examples"] = [
            {"typed": s["typed"], "greedy": "".join(ALPHABET[i] for i in s["logp"].argmax(1)),
             "lm": decoded[best][j]}
            for j, s in enumerate(sents[:8])
        ]

    text = json.dumps(res, indent=1)
    print(text)
    if a.out:
        a.out.write_text(text)


if __name__ == "__main__":
    main()
