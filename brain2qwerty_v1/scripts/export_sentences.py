import argparse
from pathlib import Path


def main(argv=None):
    """Write the unique sentences of one split (same config/env vars as training)."""
    import studies  # noqa: F401

    from ..config.xp_config import apply_local_overrides, experiment_config
    from ..main import Experiment

    p = argparse.ArgumentParser()
    p.add_argument("--split", default="train")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    events = Experiment(**apply_local_overrides(experiment_config())).data.build_events()
    keys = events[(events.type == "Keystroke") & (events.split == a.split)]
    sentences = sorted(keys["sentence"].dropna().unique())
    a.out.write_text("\n".join(sentences))
    print(f"{len(sentences)} {a.split} sentences -> {a.out}")


if __name__ == "__main__":
    main()
