import json
import math

import numpy as np

import brain2qwerty_v1.scripts.analyze as an
from brain2qwerty_v1.lm import ALPHABET, CharNgram, beam_decode, greedy_text, normalize


def _logp(text, peak=8.0, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    out = rng.normal(0, noise, (len(text), len(ALPHABET)))
    for k, c in enumerate(text):
        out[k, ALPHABET.index(c)] += peak
    return out - np.logaddexp.reduce(out, axis=1, keepdims=True)


def test_normalize_maps_to_alphabet():
    assert normalize("¡Hola, Señor 2024!") == "@hola@ senor 9999@"
    assert set(normalize("Árbol déjà-vu")) <= set(ALPHABET)


def test_ngram_is_a_distribution():
    lm = CharNgram(4).fit(["la casa es roja", "el perro come", "la mesa"])
    for hist in ["^^^", "la ", "zzz"]:
        assert abs(sum(math.exp(lm.logp(hist, c)) for c in ALPHABET) - 1) < 1e-6


def test_lm_prefers_language():
    lm = CharNgram(5).fit(["el caballo recorre la casilla"] * 20)

    def score(s):
        return sum(lm.logp(lm.context(s[:i]), s[i]) for i in range(len(s)))

    assert score("el caballo") > score("xq zvkwpjh")


def test_beam_weight_zero_is_greedy_and_lm_repairs_a_key():
    lm = CharNgram(5).fit(["la casa es bonita"] * 50 + ["el gato come pescado"] * 50)
    target = "la casa es bonita"
    logp = _logp(target, peak=3.0)
    k = target.index("b")  # brain prefers the neighbouring key 'v'
    logp[k] = math.log(0.2 / 27)
    logp[k, ALPHABET.index("v")] = math.log(0.5)
    logp[k, ALPHABET.index("b")] = math.log(0.3)
    assert beam_decode(logp, lm, 0.0) == greedy_text(logp) == target.replace("b", "v", 1)
    assert beam_decode(logp, lm, 1.0) == target


def test_flat_evidence_lets_lm_choose_any_key():
    lm = CharNgram(4).fit(["zzz yyy"] * 30)
    flat = np.zeros((3, len(ALPHABET)))
    assert beam_decode(flat, lm, 1.0, topk=len(ALPHABET)) == "zzz"


def test_hand_and_neighbours():
    assert an.hand("a") == "L" and an.hand("k") == "R" and an.hand(" ") is None
    assert an.neighbours("f", "g") and an.neighbours("f", "r") and an.neighbours("f", "v")
    assert not an.neighbours("q", "p")
    assert not an.neighbours("a", "a")
    assert not an.neighbours("a", " ")


def test_keystroke_metrics_perfect_and_wrong_hand():
    perfect = an.keystroke_metrics([{"logp": _logp("hola mundo"), "typed": "hola mundo"}])
    assert perfect["top1_acc"] == 1 and perfect["hand_error_rate"] == 0
    assert perfect["within_hand_acc"] == 1
    wrong = an.keystroke_metrics([{"logp": _logp("kkkk"), "typed": "aaaa"}])
    assert wrong["hand_error_rate"] == 1 and wrong["top1_acc"] == 0


def test_bootstrap_ci_contains_mean():
    mean, lo, hi = an.bootstrap(np.linspace(0, 1, 101))
    assert lo < mean < hi and abs(mean - 0.5) < 1e-9


def test_main_end_to_end(tmp_path):
    texts = ["la casa es bonita", "el gato come pescado", "hola mundo cruel"] * 4
    data = {}
    for i, t in enumerate(texts):
        lp = _logp(t, peak=2.0, noise=1.5, seed=i)
        data[f"s{i}"] = {
            "logits": lp.tolist(),
            "typed": [ALPHABET.index(c) for c in t],
            "true": t,
            "pred": lp.argmax(1).tolist(),
        }
    pred = tmp_path / "test_all_sentences.json"
    pred.write_text(json.dumps(data))
    train = tmp_path / "train.txt"
    train.write_text(
        "\n".join(["la casa es bonita y grande", "el gato come pescado frito"] * 20)
    )
    out = tmp_path / "res.json"
    an.main(
        ["--input", str(pred), "--train-sentences", str(train), "--order", "5",
         "--workers", "2", "--weights", "0,1", "--out", str(out)]
    )  # fmt: skip
    res = json.loads(out.read_text())
    assert res["n_sentences"] == 12
    assert res["cer_lm_crossfit"][0] <= res["cer_greedy"][0] + 1e-9
    assert res["cer_prior_constant"][0] > res["cer_greedy"][0]


def test_train_subsample_is_nested():
    import pandas as pd

    from brain2qwerty_v1.transforms import TrainSubsample

    sents = [f"frase {i}" for i in range(102)]
    n = len(sents) + 2
    events = pd.DataFrame(
        {
            "type": ["Sentence"] * n,
            "start": np.arange(n, dtype=float),
            "duration": 1.0,
            "timeline": "t",
            "sentence": sents + ["test a", "test b"],
            "split": ["train"] * 102 + ["test"] * 2,
        }
    )

    def kept(f):
        out = TrainSubsample(fraction=f)._run(events.copy())
        assert (out["split"] == "test").sum() == 2  # test set untouched
        return set(out.loc[out["split"] == "train", "sentence"])

    k10, k25, k50 = kept(0.1), kept(0.25), kept(0.5)
    assert len(k10) == 10 and len(k25) == 26 and len(k50) == 51
    assert k10 <= k25 <= k50
