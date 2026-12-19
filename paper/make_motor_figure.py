#!/usr/bin/env python3
"""Motor-subspace study: figure + table from paper/results (all seeds found).

Usage: python paper/make_motor_figure.py   ->  paper/results/motor_study/{motor_study.png,table.md}
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path(__file__).resolve().parent / "results"
OUT = R / "motor_study"
BLUE, ORANGE, BASE, TEXT2 = "#257de0", "#f47230", "#191919", "#666666"  # validated slots 1, 2

# panel -> rows of (label, colour, [run dirs, one per seed])
PANELS = {
    "Remove directions\n(window -0.2..+0.3 s)": [
        ("none removed", BASE, ["full/all", "motor_func_seeds/all_s34"]),
        ("random 10", ORANGE, ["motor_func/rand_10", "motor_func_seeds/rand_10_s34"]),
        ("motor 10", BLUE, ["motor_func/mfunc_10", "motor_func_seeds/mfunc_10_s34"]),
        ("motor 20", BLUE, ["motor_func/mfunc_20", "motor_func_seeds/mfunc_20_s34"]),
    ],
    "Remove directions\n(pre-press window -0.5..0 s)": [
        ("none removed", BASE, ["full/prepress_all", "motor_func_seeds/prepress_all_s34"]),
        ("random 10", ORANGE, ["motor_func/prepress_rand_10", "motor_func_seeds/prepress_rand_10_s34"]),
        ("motor 10", BLUE, ["motor_func/prepress_mfunc_10", "motor_func_seeds/prepress_mfunc_10_s34"]),
    ],
    "Keep only directions\n(window -0.2..+0.3 s)": [
        ("all kept", BASE, ["full/all", "motor_func_seeds/all_s34"]),
        ("motor 10 only", BLUE, ["motor_keep/mkeep_10", "motor_keep/mkeep_10_s34"]),
        ("motor 5 only", BLUE, ["motor_keep/mkeep_5", "motor_keep/mkeep_5_s34"]),
        ("motor 3 only", BLUE, ["motor_keep/mkeep_3", "motor_keep/mkeep_3_s34"]),
        ("motor 10, other-day code", BLUE, ["motor_keep/xkeep_10", "motor_keep/xkeep_10_s34"]),
        ("motor 10, other-day code, scale-corrected", BLUE, ["motor_keep/ukeep_10"]),
        ("random 10 only", ORANGE, ["motor_keep/rkeep_10", "motor_keep/rkeep_10_s34"]),
    ],
}


def load(run: str) -> dict | None:
    f = R / run / "analysis.json"
    return json.loads(f.read_text()) if f.exists() else None


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    chance = load("full/all")["cer_shuffled_sentence"][0]
    neigh_chance = load("full/all")["neighbour_error_chance"]
    fig, axes = plt.subplots(len(PANELS), 1, figsize=(7.2, 6.4), sharex=True,
                             gridspec_kw={"height_ratios": [len(v) for v in PANELS.values()]})
    rows_md = ["| Analysis | Condition | Seed | CER greedy [95% CI] | CER + LM | Top-1 key acc | Neighbour-key errors |",
               "|---|---|---|---|---|---|---|"]
    for ax, (title, rows) in zip(axes, PANELS.items()):
        for i, (label, colour, runs) in enumerate(rows):
            y = len(rows) - 1 - i
            for j, run in enumerate(runs):
                d = load(run)
                if d is None:
                    continue
                m, lo, hi = d["cer_greedy"]
                dy = (j - (len(runs) - 1) / 2) * 0.22
                ax.errorbar(m, y + dy, xerr=[[m - lo], [hi - m]], fmt="o", ms=7, color=colour,
                            mec="white", mew=1.5, elinewidth=2, capsize=0, zorder=3)
                seed = "34" if "s34" in run else "33"
                rows_md.append(f"| {title.splitlines()[0]} {title.splitlines()[1]} | {label} | {seed} | "
                               f"{m:.3f} [{lo:.3f}-{hi:.3f}] | {d['cer_lm_crossfit'][0]:.3f} | "
                               f"{d['top1_acc']:.3f} | {d['neighbour_error_frac']:.3f} |")
        ax.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)], color=BASE)
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.axvline(chance, color=TEXT2, ls="--", lw=1, zorder=1)
        ax.set_title(title.replace("\n", "  "), loc="left", fontsize=10, color=BASE)
        ax.grid(axis="x", color="#e6e6e6", lw=0.8, zorder=0)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(colors=TEXT2)
    axes[0].text(chance, len(PANELS[next(iter(PANELS))]) - 0.45, "chance ",
                 color=TEXT2, fontsize=8, va="bottom", ha="right")
    axes[-1].set_xlabel("Test character error rate, greedy (lower is better)\n"
                        "dashed line = chance (shuffled sentences)\ndots = training seeds 33/34, bars = 95% bootstrap CI", color=TEXT2, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "motor_study.png", dpi=200)
    (OUT / "table.md").write_text(
        f"Chance: CER {chance:.3f} (shuffled sentences); neighbour-key errors {neigh_chance:.3f}.\n\n"
        + "\n".join(rows_md) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
