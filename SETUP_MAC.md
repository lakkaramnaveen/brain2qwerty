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
cache serves every region.

## Storage: stream, cache, archive, truncate
`scripts_mac/stream_pipeline.py` runs alongside the download. For each fully
downloaded subject it (1) builds the 50 Hz training cache from the originals,
(2) writes a **500 Hz archive** (`~/brain2qwerty_data/archive500`, `slim_fif.py`),
(3) truncates the raw `.fif` to zero-byte placeholders (filenames are how the study
discovers recordings), (4) re-runs the cache step to prove training works with raw gone.
Resumable via `~/brain2qwerty_data/pipeline_state.json`. Footprint: ~188 GB raw ->
~46 GB archive + ~6 GB cache.

Why 500 Hz and not lower: the raw data is 2048 Hz, and the head-position (cHPI) coils
emit at 182-198 Hz with ~60 dB more power than brain signal. A 200 Hz archive aliases
them into 2-18 Hz (we measured 7.5% feature error). At 500 Hz they stay below Nyquist
and the standard pipeline removes them. Lossless compression only gets ~2-3x on
neural signals. Per-channel DC is removed before float32 storage (some channels sit
on offsets 1e7x their signal).

Validation on S1/S2 (0.1-20 Hz, 50 Hz features): per-channel corr median 0.99993,
min 0.9966; keystroke events re-derived from the archive identical (1299/1299,
onsets within 1.8 ms). To re-preprocess (e.g. 100 Hz for V2-style models), point
`BRAIN2QWERTY_STUDIES=~/brain2qwerty_data/archive500` at a fresh `BRAIN2QWERTY_CACHE`.

Measured on M4 Pro: paper config 609 ms/step @ batch 64 (105 samples/s, 17 GB);
fast profile 683 ms/step @ batch 256 (375 samples/s). bf16 autocast gave only ~8%.

Caveat: sensor regions are sensor-level approximations (MNE VectorView selections).
MEG fields spread, so `no_motor` *reduces* rather than eliminates motor-cortex signal.

## Mac-specific changes
- `main.py`: picks the `mps` accelerator when CUDA is absent (previously fell back to CPU).
- `xp_config.apply_local_overrides`: 6 loader workers, no pinned memory on macOS.
