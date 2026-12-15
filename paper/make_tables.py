"""Tables and figures for one result set (e.g. ``paper/results/pilot``).

Each scenario folder holds ``analysis.json`` and ``test_predictions.json.gz``.
Writes ``<set>/results.md`` and ``<set>/figures/*.png``.

    python paper/make_tables.py paper/results/full
"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

ORDER = ["all", "no_motor", "language", "motor", "prepress_all", "prepress_no_motor"]
LABEL = {
    "frac0.1": "10% of training sentences",
    "frac0.25": "25% of training sentences",
    "frac0.5": "50% of training sentences",
    "all": "All 306 sensors",
    "no_motor": "Without sensorimotor sensors (228)",
    "language": "Left language-area sensors only (78)",
    "motor": "Sensorimotor sensors only (78)",
    "prepress_all": "All sensors, window ends at key press",
    "prepress_no_motor": "Without sensorimotor, window ends at key press",
}
FRACTIONS = {"frac0.1": 0.1, "frac0.25": 0.25, "frac0.5": 0.5, "all": 1.0}


def ci(x) -> str:
    return f"{x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}]"


def per_sentence_cer(folder: Path) -> dict[str, float] | None:
    """Greedy CER of every test sentence, keyed by sentence id."""
    import Levenshtein

    path = folder / "test_predictions.json.gz"
    if not path.exists():
        return None
    out = {}
    for uid, d in json.loads(gzip.decompress(path.read_bytes())).items():
        pred = [int(i) for i in np.asarray(d["logits"]).argmax(1)]
        out[uid] = Levenshtein.distance(pred, list(d["typed"])) / max(len(d["typed"]), 1)
    return out


def paired_delta(
    a: dict, b: dict, n: int = 5000, seed: int = 0
) -> tuple[float, float, float]:
    """Mean CER(b) - CER(a) over shared sentences, with a 95% bootstrap CI."""
    keys = sorted(set(a) & set(b))
    d = np.array([b[k] - a[k] for k in keys])
    boots = d[np.random.default_rng(seed).integers(0, len(d), (n, len(d)))].mean(axis=1)
    return (
        float(d.mean()),
        float(np.percentile(boots, 2.5)),
        float(np.percentile(boots, 97.5)),
    )


def tables(res: dict, cers: dict) -> str:
    out = [
        "### Sensor regions and time windows (test set; 95% bootstrap CI)",
        "",
        "| Scenario | CER | CER + LM | Δ CER vs all (paired) | Top-1 | Hand errors | "
        "Within-hand acc. | Neighbour-key errors (chance) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for k in [k for k in ORDER if k in res]:
        r = res[k]
        delta = "—"
        if k != "all" and cers.get(k) and cers.get("all"):
            delta = "{:+.3f} [{:+.3f}, {:+.3f}]".format(
                *paired_delta(cers["all"], cers[k])
            )
        out.append(
            f"| {LABEL[k]} | {ci(r['cer_greedy'])} | {ci(r['cer_lm_crossfit'])} | {delta} | "
            f"{r['top1_acc']:.1%} | {r['hand_error_rate']:.1%} | {r['within_hand_acc']:.1%} | "
            f"{r['neighbour_error_frac']:.1%} ({r['neighbour_error_chance']:.1%}) |"
        )
    if "all" in res:
        r = res["all"]
        out += [
            "",
            "### Chance-level controls (same test sentences)",
            "",
            "| Decoder that ignores the brain | CER |",
            "|---|---|",
            f"| Always the most frequent key | {ci(r['cer_prior_constant'])} |",
            f"| Keys of a different sentence | {ci(r['cer_shuffled_sentence'])} |",
            f"| Language model alone | {ci(r['cer_lm_only_control'])} |",
        ]
    scaling = sorted((f, res[k]) for k, f in FRACTIONS.items() if k in res)
    if len(scaling) > 1:
        out += [
            "",
            "### Data scaling (fixed test set)",
            "",
            "| Fraction of training sentences | CER | CER + LM | Top-1 |",
            "|---|---|---|---|",
        ]
        out += [
            f"| {f:g} | {ci(r['cer_greedy'])} | {ci(r['cer_lm_crossfit'])} | {r['top1_acc']:.1%} |"
            for f, r in scaling
        ]
    return "\n".join(out) + "\n"


def figures(res: dict, dirs: dict[str, Path], figdir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    figdir.mkdir(exist_ok=True)
    keys = [k for k in ORDER if k in res]
    if keys:
        fig, ax = plt.subplots(figsize=(7.5, 0.55 * len(keys) + 2.2))
        y = np.arange(len(keys))
        for key, color, label, off in [
            ("cer_greedy", "#4C72B0", "brain signal only", -0.18),
            ("cer_lm_crossfit", "#DD8452", "+ language model", 0.18),
        ]:
            m = np.array([res[k][key][0] for k in keys])
            lo = m - np.array([res[k][key][1] for k in keys])
            hi = np.array([res[k][key][2] for k in keys]) - m
            ax.barh(
                y + off,
                m,
                height=0.34,
                xerr=[lo, hi],
                color=color,
                capsize=2,
                label=label,
            )
        if "all" in res:
            for key, ls, label in [
                ("cer_shuffled_sentence", "--", "chance: another sentence's keys"),
                ("cer_lm_only_control", ":", "chance: language model alone"),
            ]:
                ax.axvline(res["all"][key][0], color="#444", ls=ls, lw=1, label=label)
        ax.set_yticks(y, [LABEL[k] for k in keys], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_xlabel("Character error rate (lower is better)")
        ax.legend(fontsize=7, frameon=False, loc="upper center",
                  bbox_to_anchor=(0.5, -0.14), ncol=2)  # fmt: skip
        ax.spines[["top", "right"]].set_visible(False)
        fig.savefig(figdir / "cer_by_scenario.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
    scaling = sorted((f, res[k]) for k, f in FRACTIONS.items() if k in res)
    if len(scaling) > 1:
        fig, ax = plt.subplots(figsize=(4.6, 3.4))
        f = [s[0] for s in scaling]
        for key, label, color in [
            ("cer_greedy", "brain signal only", "#4C72B0"),
            ("cer_lm_crossfit", "+ language model", "#DD8452"),
        ]:
            v = np.array([s[1][key] for s in scaling])
            ax.errorbar(f, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], marker="o",
                        capsize=3, label=label, color=color)  # fmt: skip
        ax.set_xscale("log")
        ax.set_xticks(f, [f"{x:.0%}" for x in f])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("Training data used (log scale)")
        ax.set_ylabel("Test character error rate")
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(figdir / "data_scaling.png", dpi=200)
        plt.close(fig)
    curves = {k: c for k in ORDER + list(FRACTIONS) if (c := val_curve(dirs.get(k)))}
    if curves:
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        for k, c in curves.items():
            ax.plot(range(1, len(c) + 1), c, marker=".", label=LABEL.get(k, k))
        ax.set_xlabel("Training epoch (one pass over the training data)")
        ax.set_ylabel("Validation character error rate")
        ax.legend(fontsize=6, frameon=False, loc="center left", bbox_to_anchor=(1, 0.5))
        ax.spines[["top", "right"]].set_visible(False)
        fig.savefig(figdir / "learning_curves.png", dpi=200, bbox_inches="tight")
        plt.close(fig)


def val_curve(d: Path | None) -> list[float]:
    """Validation CER at the end of each epoch, from Lightning's metrics.csv."""
    f = d and d / "training_metrics.csv"
    if not f or not f.exists():
        return []
    import csv

    rows = [r for r in csv.DictReader(f.open()) if r.get("val_CER")]
    return [float(r["val_CER"]) for r in sorted(rows, key=lambda r: int(r["epoch"]))]


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("results", type=Path, help="folder of scenario folders")
    a = p.parse_args()
    dirs = {
        d.name: d for d in sorted(a.results.iterdir()) if (d / "analysis.json").exists()
    }
    res = {k: json.loads((d / "analysis.json").read_text()) for k, d in dirs.items()}
    cers = {k: per_sentence_cer(d) for k, d in dirs.items()}
    text = tables(res, cers)
    (a.results / "results.md").write_text(text)
    figures(res, dirs, a.results / "figures")
    print(text)


if __name__ == "__main__":
    main()
