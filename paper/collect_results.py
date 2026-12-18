"""Copy finished runs into the repository's results layout.

For every ``<runs>/<scenario>`` with an ``analysis.json``, writes
``<dest>/<scenario>/{analysis.json,test_predictions.json.gz,training_metrics.csv}``
(small files only; checkpoints stay out of git).

    python paper/collect_results.py ~/brain2qwerty_data/results/paper paper/results/full
"""

import argparse
import gzip
import shutil
from pathlib import Path


def collect(runs: Path, dest: Path) -> list[str]:
    done = []
    for run in sorted(p for p in runs.iterdir() if (p / "analysis.json").exists()):
        out = dest / run.name
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy(run / "analysis.json", out / "analysis.json")
        preds = next(run.rglob("test_all_sentences.json"), None)
        if preds:
            (out / "test_predictions.json.gz").write_bytes(
                gzip.compress(preds.read_bytes())
            )
        metrics = sorted(run.rglob("metrics.csv"))
        if metrics:
            shutil.copy(metrics[-1], out / "training_metrics.csv")
        done.append(run.name)
    return done


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("runs", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    print("collected:", ", ".join(collect(a.runs, a.dest)) or "nothing yet")


if __name__ == "__main__":
    main()
