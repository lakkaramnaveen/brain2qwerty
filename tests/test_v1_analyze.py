import json
import math

import numpy as np

import brain2qwerty_v1.scripts.analyze as an


def _onehot_logp(text, peak=8.0, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    out = rng.normal(0, noise, (len(text), len(an.ALPHABET))) if noise else np.zeros((len(text), len(an.ALPHABET)))
    for k, c in enumerate(text):
        out[k, an.ALPHABET.index(c)] += peak
    return out - np.logaddexp.reduce(out, axis=1, keepdims=True)


def test_normalize_maps_to_alphabet():
    assert an.normalize("¡Hola, Señor 2024!") == "@hola@ senor 9999@"
    assert set(an.normalize("Árbol déjà-vu")) <= set(an.ALPHABET)


def test_hand_assignment():
    assert an.hand("a") == "L" and an.hand("k") == "R" and an.hand(" ") is None


def test_ngram_is_a_distribution():
    lm = an.CharNgram(4).fit(["la casa es roja", "el perro come", "la mesa"])
    for hist in ["^^^", "la ", "zzz"]:
        total = sum(math.exp(lm.logp(hist, c)) for c in an.ALPHABET)
        assert abs(total - 1) < 1e-6


def test_beam_weight_zero_equals_greedy_and_lm_repairs():
    an._LM = an.CharNgram(5).fit(["la casa es bonita"] * 50 + ["el gato come pescado"] * 50)
    target = "la casa es bonita"
    logp = _onehot_logp(target, peak=3.0)
    k = target.index("b")  # corrupt one keystroke: brain says 'v' (neighbour key)
    logp[k] = math.log(0.2 / 27)
    logp[k, an.ALPHABET.index("v")] = math.log(0.5)
    logp[k, an.ALPHABET.index("b")] = math.log(0.3)
    greedy = an.beam_decode(logp, 0.0)
    assert greedy == target.replace("b", "v", 1)
    assert an.beam_decode(logp, 1.0) == target


def test_keystroke_metrics_perfect(tmp_path):
    sents = [{"logp": _onehot_logp("hola mundo"), "typed": "hola mundo"}]
    m = an.keystroke_metrics(sents)
    assert m["top1_acc"] == 1 and m["hand_error_rate"] == 0 and m["within_hand_acc"] == 1


def test_main_end_to_end(tmp_path):
    texts = ["la casa es bonita", "el gato come pescado", "hola mundo cruel"] * 4
    data = {}
    for i, t in enumerate(texts):
        lp = _onehot_logp(t, peak=2.0, noise=1.5, seed=i)
        data[f"s{i}"] = {"logits": lp.tolist(), "typed": [an.ALPHABET.index(c) for c in t],
                         "true": t, "pred": lp.argmax(1).tolist()}
    pj = tmp_path / "test_all_sentences.json"
    pj.write_text(json.dumps(data))
    train = tmp_path / "train.txt"
    train.write_text("\n".join(["la casa es bonita y grande", "el gato come pescado frito"] * 20))
    out = tmp_path / "res.json"
    an.main(["--input", str(pj), "--train-sentences", str(train), "--order", "5",
             "--workers", "2", "--weights", "0,1", "--out", str(out)])
    res = json.loads(out.read_text())
    assert res["n_sentences"] == 12
    assert res["cer_lm_crossfit"][0] <= res["cer_greedy"][0] + 1e-9
    assert res["cer_prior_constant"][0] > res["cer_greedy"][0]


def test_lm_only_control_uses_all_keys():
    an._LM = an.CharNgram(4).fit(["zzz yyy"] * 30)
    flat = np.zeros((3, len(an.ALPHABET)))
    assert an._decode_job((flat, 1.0, len(an.ALPHABET))) == "zzz"


def test_neighbours():
    assert an.neighbours("f", "g") and an.neighbours("f", "r") and an.neighbours("f", "v")
    assert not an.neighbours("q", "p") and not an.neighbours("a", "a") and not an.neighbours("a", " ")
