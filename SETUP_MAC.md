# Running Brain2Qwerty V1 on Apple Silicon (M-series Mac)

Trains on the Mac GPU through PyTorch **MPS**. Tested on M4 Pro (20-core GPU, 48 GB).

## Install
```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements-mac.lock
uv pip install -e . --no-deps
pytest tests -q
```

## Data (SpanishBCBL, ~188 GB of MEG actually used)
Public on HuggingFace: `bcbl190626/SpanishBCBL`. Only the files the loader uses are
needed (tapping / empty-room / known-bad recordings and subject S13 are skipped).
Data root: `~/brain2qwerty_data/studies` (override with `BRAIN2QWERTY_STUDIES`).

> V2 (the "Accurate Decoding of Natural Sentences" paper in `docs/paper/`) needs the
> EnglishBCBL dataset, which is still embargoed. V1 is what runs on public data.

## Run
```bash
export BRAIN2QWERTY_CACHE=~/brain2qwerty_data/cache PYTORCH_ENABLE_MPS_FALLBACK=1
python -m brain2qwerty_v1.main debug           # 1 recording, 2 epochs smoke test
python -m brain2qwerty_v1.main cache           # pre-extract MEG features once (CPU-bound)
scripts_mac/run_experiments.sh baseline        # full V1 training
```

## Research knobs (environment variables)
| Var | Effect |
|---|---|
| `BRAIN2QWERTY_SENSORS` | `all` (default), `no_motor` (228 sensors, drops vertex+parietal), `language` (78, left temporal+frontal), `motor` (78) |
| `BRAIN2QWERTY_TRAIN_FRACTION` | keep this fraction of training sentences, test set fixed (data-scaling curve) |
| `BRAIN2QWERTY_SUBJECTS` | e.g. `S1,S2,S3` |
| `BRAIN2QWERTY_PROFILE` | `fast`: encoder width 1024, batch 256, ~3.5x throughput (default for sweeps) |
| `BRAIN2QWERTY_EPOCHS`, `BRAIN2QWERTY_WORKERS` | quick overrides |

`scripts_mac/run_experiments.sh regions` compares sensor regions;
`scripts_mac/run_experiments.sh scaling` produces the data-scaling curve.

Sensor regions are applied at batch time on the all-sensor feature cache, so one
cache serves every region. Once features are cached (~43 MB per recording vs ~4 GB raw),
the raw `.fif` files can be replaced by zero-byte placeholders (`scripts_mac/park_raw.sh`).

Measured on M4 Pro: paper config 609 ms/step @ batch 64 (105 samples/s, 17 GB);
fast profile 683 ms/step @ batch 256 (375 samples/s). bf16 autocast gave only ~8%.

Caveat: sensor regions are sensor-level approximations (MNE VectorView selections).
MEG fields spread, so `no_motor` *reduces* rather than eliminates motor-cortex signal.

## Mac-specific changes
- `main.py`: picks the `mps` accelerator when CUDA is absent (previously fell back to CPU).
- `xp_config.apply_local_overrides`: 6 loader workers, no pinned memory on macOS.
