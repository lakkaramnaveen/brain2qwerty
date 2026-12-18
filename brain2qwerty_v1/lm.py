import math
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable

import numpy as np

from .utils import CHAR_INDEX

ALPHABET: list[str] = [CHAR_INDEX[i] for i in range(len(CHAR_INDEX))]  # class -> char
_BOS = "^"


def normalize(text: str) -> str:
    """Map free text onto the decoder's 29-symbol alphabet.

    Lower-case, strip accents (as the study preprocessing does), digits -> ``9``,
    other symbols -> ``@``, collapse whitespace.
    """
    out = []
    for ch in unicodedata.normalize("NFD", text.lower()):
        if unicodedata.category(ch) == "Mn":
            continue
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
    """Interpolated Witten-Bell character n-gram language model (pure Python).

    ``logp(history, char)`` is a proper distribution over ``ALPHABET`` for any
    history; unseen contexts back off to lower orders and finally to uniform.
    """

    def __init__(self, order: int = 6):
        self.order = order
        self._counts: list[dict[str, Counter]] = [
            defaultdict(Counter) for _ in range(order)
        ]
        self._totals: list[dict[str, int]] = []
        self._types: list[dict[str, int]] = []
        self._cache: dict[tuple[str, str], float] = {}

    def fit(self, sentences: Iterable[str]) -> "CharNgram":
        pad = _BOS * (self.order - 1)
        for sentence in sentences:
            s = pad + sentence
            for i in range(self.order - 1, len(s)):
                for n in range(self.order):
                    self._counts[n][s[i - n : i]][s[i]] += 1
        self._totals = [
            {h: sum(c.values()) for h, c in cn.items()} for cn in self._counts
        ]
        self._types = [{h: len(c) for h, c in cn.items()} for cn in self._counts]
        self._cache.clear()
        return self

    def context(self, text: str) -> str:
        """The history string to condition on after ``text`` has been produced."""
        return (_BOS * (self.order - 1) + text)[-(self.order - 1) :]

    def logp(self, history: str, char: str) -> float:
        key = (history, char)
        if key not in self._cache:
            p = 1.0 / len(ALPHABET)
            for n in range(self.order):
                h = history[len(history) - n :] if n else ""
                total = self._totals[n].get(h)
                if len(h) < n or not total:
                    continue
                lam = total / (total + self._types[n][h])
                p = lam * self._counts[n][h][char] / total + (1 - lam) * p
            self._cache[key] = math.log(p)
        return self._cache[key]


def greedy_text(logprobs: np.ndarray) -> str:
    return "".join(ALPHABET[i] for i in logprobs.argmax(axis=1))


def beam_decode(
    logprobs: np.ndarray,
    lm: CharNgram,
    weight: float,
    beam: int = 16,
    topk: int = 6,
) -> str:
    """Decode one sentence of per-keystroke log-probabilities.

    Maximises ``sum_k log p_brain(c_k) + weight * log p_LM(c_k | c_<k)``; each
    keystroke expands its ``topk`` most likely keys. ``weight == 0`` is greedy.
    """
    if weight == 0:
        return greedy_text(logprobs)
    hyps = [(0.0, "")]
    for lp in logprobs:
        candidates = np.argsort(lp)[::-1][:topk]
        expanded = []
        for score, text in hyps:
            ctx = lm.context(text)
            for i in candidates:
                ch = ALPHABET[i]
                expanded.append((score + lp[i] + weight * lm.logp(ctx, ch), text + ch))
        expanded.sort(key=lambda x: -x[0])
        hyps = expanded[:beam]
    return hyps[0][1]
