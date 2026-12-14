"""Build the paper's results tables and figures from analysis.json files.

Usage: python paper/make_tables.py --results ~/brain2qwerty_data/results/paper
Writes paper/results.md (tables, pasted into paper.md) and paper/figures/*.png.
"""
import argparse
import json
from pathlib import Path

ORDER = ["all", "no_motor", "language", "motor", "prepress_all", "prepress_no_motor"]
LABEL = {
    "all": "All 306 sensors",
    "no_motor": "No sensorimotor sensors (228)",
    "language": "Left language areas only (78)",
    "motor": "Sensorimotor sensors only (78)",
    "prepress_all": "All sensors, window ends at key press",
    "prepress_no_motor": "No sensorimotor, window ends at key press",
}
FRACS = {"frac0.1": 0.1, "frac0.25": 0.25, "frac0.5": 0.5, "all": 1.0}


def ci(x):
    return f"{x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}]"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path(__file__).parent)
    a = p.parse_args()
    res = {d.name: json.loads((d / "analysis.json").read_text())
           for d in a.results.iterdir() if (d / "analysis.json").exists()}
    lines = ["### Table 1 — sensor regions and time windows (test set, 95% bootstrap CI)\n",
             "| Scenario | CER (brain only) | CER (+ LM) | Top-1 | Top-5 | HER | Within-hand acc | Neighbour-key errors (chance) |",
             "|---|---|---|---|---|---|---|---|"]
    for k in ORDER:
        if k in res:
            r = res[k]
            lines.append(f"| {LABEL[k]} | {ci(r['cer_greedy'])} | {ci(r['cer_lm_crossfit'])} | "
                         f"{r['top1_acc']:.3f} | {r['top5_acc']:.3f} | {r['hand_error_rate']:.3f} | "
                         f"{r['within_hand_acc']:.3f} | {r.get('neighbour_error_frac', float('nan')):.2f} "
                         f"({r.get('neighbour_error_chance', float('nan')):.2f}) |")
    if "all" in res:
        r = res["all"]
        lines += ["", "### Table 2 — chance-level controls (same test sentences)\n",
                  "| Control | CER |", "|---|---|",
                  f"| Constant most-frequent key | {ci(r['cer_prior_constant'])} |",
                  f"| Another sentence's keystrokes | {ci(r['cer_shuffled_sentence'])} |",
                  f"| Language model only (flat brain evidence) | {ci(r['cer_lm_only_control'])} |"]
    scal = [(f, res[k]) for k, f in FRACS.items() if k in res]
    if scal:
        lines += ["", "### Table 3 — data scaling (fixed test set)\n",
                  "| Training fraction | CER (brain only) | CER (+ LM) | Top-1 |", "|---|---|---|---|"]
        for f, r in sorted(scal, key=lambda x: x[0]):
            lines.append(f"| {f:g} | {ci(r['cer_greedy'])} | {ci(r['cer_lm_crossfit'])} | {r['top1_acc']:.3f} |")
    (a.out / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        return
    figs = a.out / "figures"
    figs.mkdir(exist_ok=True)
    ks = [k for k in ORDER if k in res]
    if ks:
        fig, ax = plt.subplots(figsize=(7.5, 3.6))
        y = np.arange(len(ks))
        m = [res[k]["cer_greedy"][0] for k in ks]
        err = [[m[i] - res[k]["cer_greedy"][1] for i, k in enumerate(ks)],
               [res[k]["cer_greedy"][2] - m[i] for i, k in enumerate(ks)]]
        ax.barh(y, m, height=0.6, xerr=err, color="#4C72B0", capsize=3)
        if "all" in res:
            for key, ls, lab in [("cer_shuffled_sentence", "--", "shuffled-sentence control"),
                                 ("cer_lm_only_control", ":", "LM-only control")]:
                ax.axvline(res["all"][key][0], color="#555", ls=ls, lw=1, label=lab)
            ax.legend(loc="lower right", fontsize=8, frameon=False)
        ax.set_yticks(y, [LABEL[k] for k in ks], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("Character error rate (lower is better)")
        ax.set_xlim(0, 1)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        fig.tight_layout()
        fig.savefig(figs / "fig1_regions.png", dpi=200)
    if len(scal) >= 2:
        scal.sort(key=lambda x: x[0])
        fig, ax = plt.subplots(figsize=(4.5, 3.4))
        f = [s[0] for s in scal]
        for key, lab, c in [("cer_greedy", "brain only", "#4C72B0"), ("cer_lm_crossfit", "+ LM", "#DD8452")]:
            v = [s[1][key] for s in scal]
            ax.errorbar(f, [x[0] for x in v], yerr=[[x[0] - x[1] for x in v], [x[2] - x[0] for x in v]],
                        marker="o", capsize=3, label=lab, color=c)
        ax.set_xscale("log")
        ax.set_xticks(f, [f"{x:g}" for x in f])
        ax.set_xlabel("Fraction of training sentences (log scale)")
        ax.set_ylabel("Test CER")
        ax.legend(frameon=False)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        fig.tight_layout()
        fig.savefig(figs / "fig2_scaling.png", dpi=200)


if __name__ == "__main__":
    main()
