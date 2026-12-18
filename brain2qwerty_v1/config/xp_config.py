# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os
from pathlib import Path

from ..utils import BUTTON_MAPPING, NUM_CLASSES
from .model_config import ENCODER, TRANSFORMER

STUDY_PATH = os.environ.get(
    "BRAIN2QWERTY_STUDIES", str(Path.home() / "brain2qwerty_data" / "studies")
)
CACHE = os.environ.get("BRAIN2QWERTY_CACHE", str(Path.home() / ".cache" / "brain2qwerty"))
RESULTS = os.environ.get("BRAIN2QWERTY_RESULTS", str(Path(CACHE) / "results"))


def experiment_config() -> dict:
    """Full Brain2Qwerty V1 configuration (SpanishBCBL, MEG)."""
    return {
        "output_dir": RESULTS,
        "seed": 33,
        "n_epochs": 300,
        "patience": 30,
        "save_checkpoints": True,
        "data": {
            "study": {
                "name": "Pinet2024Meg",
                "path": STUDY_PATH,
                "infra": {"folder": CACHE},
                "infra_timelines": {"folder": CACHE, "cluster": None},
            },
            "transforms": [
                {"name": "SpanishBCBLPreprocessing"},
                {"name": "Brain2QwertyV1Splitter", "seed": 1},
            ],
            "neuro": {
                "name": "MegExtractor",
                "frequency": 50,
                "filter": (0.1, 20.0),
                "baseline": (0.0, 0.2),
                "apply_proj": False,
                "clamp": 5,
                "scaler": "RobustScaler",
                "allow_maxshield": True,  # some SpanishBCBL recordings are MaxShield raw
                "infra": {"folder": CACHE, "cluster": None},
            },
            "feature": {
                "name": "LabelEncoder",
                "aggregation": "trigger",
                "predefined_mapping": BUTTON_MAPPING,
                "event_types": "Keystroke",
                "event_field": "button",
                "return_one_hot": False,
            },
            "num_classes": NUM_CLASSES,
            "start": -0.2,
            "duration": 0.5,
            "batch_size": 64,
            "val_batch_size": 2048,
            "test_batch_size": 2048,
            "num_workers": 16,
            "pin_memory": True,
            "persistent_workers": True,
        },
        "brain_model_config": ENCODER,
        "transformer_config": TRANSFORMER,
        "loss": {"name": "CrossEntropyLoss"},
        "optimizer": {
            "name": "LightningOptimizer",
            "optimizer": {"name": "AdamW", "lr": 5e-5, "kwargs": {"weight_decay": 1e-4}},
            "scheduler": {
                "name": "OneCycleLR",
                # we found this LR to be more stable than the one reported in paper
                "kwargs": {"max_lr": 5e-5, "pct_start": 0.1},
            },
            "interval": "step",
        },
    }


def apply_local_overrides(cfg: dict) -> dict:
    """Machine/experiment overrides read from env vars (no-ops when unset).

    - Apple Silicon: fewer loader workers, no pinned memory (unsupported on MPS).
    - ``BRAIN2QWERTY_SENSORS``: sensor-region preset (see ``sensor_regions.py``),
      e.g. ``no_motor`` or ``language``; default keeps all MEG sensors.
    - ``BRAIN2QWERTY_PROJECTION``: per-recording source-subspace projection
      applied at batch time (see ``motor_projection.py``), e.g. ``motor_20``,
      ``control_20`` or ``ssp_0`` (the matched nothing-removed reference).
    - ``BRAIN2QWERTY_SUBJECTS``: comma-separated subjects to train on, e.g.
      ``S1,S2,S3`` (changes the test set too).
    - ``BRAIN2QWERTY_TRAIN_FRACTION``: keep this fraction of training sentences,
      test set fixed (the clean data-scaling curve).
    - ``BRAIN2QWERTY_WINDOW=start,duration``: keystroke-locked window (default
      -0.2,0.5). ``-0.5,0.5`` ends at the key press (no post-press feedback).
    - ``BRAIN2QWERTY_PROFILE=fast``: encoder width 1024, batch 256 (sweeps).
    - ``BRAIN2QWERTY_EPOCHS`` / ``BRAIN2QWERTY_WORKERS``: quick overrides.
    - ``BRAIN2QWERTY_SEED``: training seed (default 33; the split seed is fixed,
      so the test set stays the same). Replicates a run.
    - ``BRAIN2QWERTY_RESUME_CKPT=path``: continue an interrupted fit from a
      full Lightning checkpoint. ``BRAIN2QWERTY_SAVE_LAST=1`` also keeps
      last.ckpt each epoch on the Mac, so any crash can be resumed.
    - ``BRAIN2QWERTY_TEST_CKPT=best``: test the best-validation checkpoint
      instead of the last epoch.
    """
    import sys

    import torch

    data = cfg["data"]
    if sys.platform == "darwin" and not torch.cuda.is_available():
        data["num_workers"] = int(os.environ.get("BRAIN2QWERTY_WORKERS", 6))
        data["pin_memory"] = False
        # best.ckpt only by default: each checkpoint is 3-7 GB
        cfg["save_last"] = os.environ.get("BRAIN2QWERTY_SAVE_LAST") == "1"
        # The MPS allocator may otherwise cache up to 1.7x the GPU working-set
        # limit (68 GB on a 48 GB Mac) and swap. Read on first MPS allocation;
        # the low watermark (default 1.4) must not exceed the high one.
        os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "1.0")
        os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.8")
    elif "BRAIN2QWERTY_WORKERS" in os.environ:
        data["num_workers"] = int(os.environ["BRAIN2QWERTY_WORKERS"])
    if data["num_workers"] == 0:
        data["persistent_workers"] = False
    if os.environ.get("BRAIN2QWERTY_RESUME_CKPT"):
        cfg["resume_ckpt"] = os.environ["BRAIN2QWERTY_RESUME_CKPT"]
    region = os.environ.get("BRAIN2QWERTY_SENSORS", "all")
    if region != "all":
        data["sensor_region"] = region
        cfg["output_dir"] = str(Path(cfg["output_dir"]) / f"sensors_{region}")
    projection = os.environ.get("BRAIN2QWERTY_PROJECTION")
    if projection:
        data["neuro"] = dict(data["neuro"], name="ProjectedMegExtractor", projection=projection)
        if os.environ.get("BRAIN2QWERTY_PROJECTOR_DIR"):
            data["neuro"]["projector_dir"] = os.environ["BRAIN2QWERTY_PROJECTOR_DIR"]
        cfg["output_dir"] = str(Path(cfg["output_dir"]) / f"proj_{projection}")
    subjects = os.environ.get("BRAIN2QWERTY_SUBJECTS")
    if subjects:
        subs = [s.strip() for s in subjects.split(",") if s.strip()]
        name = cfg["data"]["study"]["name"]
        query = f"subject in {[f'{name}/{s}' for s in subs]!r}"
        old = cfg["data"]["study"].get("query")
        cfg["data"]["study"]["query"] = f"({old}) and {query}" if old else query
        cfg["output_dir"] = str(Path(cfg["output_dir"]) / f"n{len(subs)}subj")
    frac = float(os.environ.get("BRAIN2QWERTY_TRAIN_FRACTION", 1.0))
    if frac < 1.0:
        data["transforms"].append({"name": "TrainSubsample", "fraction": frac})
        cfg["output_dir"] = str(Path(cfg["output_dir"]) / f"train_frac{frac:g}")
    if os.environ.get("BRAIN2QWERTY_PROFILE") == "fast":
        # ~3.5x higher throughput on an M4 Pro (MPS); for relative comparisons.
        cfg["brain_model_config"] = dict(cfg["brain_model_config"], hidden=1024)
        data["batch_size"] = 256
        cfg["output_dir"] = str(Path(cfg["output_dir"]) / "fast")
    window = os.environ.get("BRAIN2QWERTY_WINDOW")  # "start,duration" in s
    if window:
        start, duration = (float(x) for x in window.split(","))
        data["start"], data["duration"] = start, duration
        cfg["output_dir"] = str(Path(cfg["output_dir"]) / f"win{start:+g}_{duration:g}")
    if os.environ.get("BRAIN2QWERTY_SEED"):
        cfg["seed"] = int(os.environ["BRAIN2QWERTY_SEED"])
        cfg["output_dir"] = str(Path(cfg["output_dir"]) / f"seed{cfg['seed']}")
    if "BRAIN2QWERTY_EPOCHS" in os.environ:
        cfg["n_epochs"] = int(os.environ["BRAIN2QWERTY_EPOCHS"])
    if os.environ.get("BRAIN2QWERTY_TEST_CKPT"):  # "best": test the best-val weights
        cfg["test_ckpt"] = os.environ["BRAIN2QWERTY_TEST_CKPT"]
    return cfg


def debug_config() -> dict:
    """Smoke-test config: one timeline, 2 epochs, single GPU, no checkpoints."""
    cfg = experiment_config()
    cfg["data"]["study"]["query"] = "timeline_index == 0"
    cfg["n_epochs"] = 2
    cfg["patience"] = 2
    cfg["devices"] = 1
    cfg["save_checkpoints"] = False
    return cfg
