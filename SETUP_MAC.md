# Running Brain2Qwerty V1 on an Apple Silicon Mac

Everything below runs on one laptop (tested: M4 Pro, 20-core GPU, 48 GB unified
memory) using the PyTorch **MPS** backend. Results: [RESULTS.md](RESULTS.md).

## 1. Install

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements-mac.lock      # requirements.lock minus CUDA-only wheels
uv pip install -e . --no-deps
pytest tests -q
```

## 2. Get the data (~188 GB downloaded, ~50 GB kept)

The MEG part of [SpanishBCBL](https://huggingface.co/datasets/bcbl190626/SpanishBCBL)
is public. `scripts_mac/stream_pipeline.py` runs next to the download and, per
subject: builds the 50 Hz training cache from the original recordings, writes a
500 Hz archive, replaces the raw `.fif` files with zero-byte placeholders (the
loader discovers recordings by filename) and re-runs the cache step to prove the
subject now loads from cache alone. It is resumable and clears stale cache locks.

```bash
python scripts_mac/stream_pipeline.py --workers 1     # 1 worker: avoids swapping
python scripts_mac/verify_data.py local               # SHA-256 of files on disk
python scripts_mac/verify_data.py recheck --n 3       # processed files: bit-identical archive
```

**Why the archive is 500 Hz, not lower.** The recordings are 2048 Hz and the
head-position (cHPI) coils emit at 182–198 Hz with ~60 dB more power than brain
signal. Below ~400 Hz they alias into 2–18 Hz, the decoding band (a 200 Hz archive
gave 7.5% feature error). At 500 Hz features match the original pipeline (median
per-channel r = 0.99993; keystroke events identical, onsets within 1.8 ms).
Lossless compression of neural data only reaches ~2–3×.

## 3. Train and analyse

```bash
export BRAIN2QWERTY_STUDIES=~/brain2qwerty_data/studies BRAIN2QWERTY_CACHE=~/brain2qwerty_data/cache
python -m brain2qwerty_v1.main debug                  # 1 recording, 2 epochs
scripts_mac/run_queue.sh                              # every scenario in RESULTS.md
```

`run_queue.sh` waits for the data pipeline, trains each scenario (one GPU job at a
time), analyses each finished run on the CPU while the next one trains, and
deletes checkpoints once predictions are saved. It skips finished scenarios.

Single runs are configured with environment variables:

| Variable | Effect |
|---|---|
| `BRAIN2QWERTY_SENSORS` | `all` (default), `no_motor` (228 sensors), `language` (78, left temporal + frontal), `motor` (78) |
| `BRAIN2QWERTY_WINDOW` | `start,duration` in s around each key press; default `-0.2,0.5`; `-0.5,0.5` ends at the press |
| `BRAIN2QWERTY_TRAIN_FRACTION` | keep this fraction of training sentences; test set fixed |
| `BRAIN2QWERTY_SUBJECTS` | e.g. `S1,S2` |
| `BRAIN2QWERTY_PROFILE` | `fast`: encoder width 1024, batch 256 (~3.5× throughput) |
| `BRAIN2QWERTY_EPOCHS`, `BRAIN2QWERTY_WORKERS` | overrides |

Analysis of one run (CER with bootstrap CIs, hand metrics, chance controls,
character n-gram LM with cross-fitted weight):

```bash
python -m brain2qwerty_v1.scripts.export_sentences --out train.txt
python -m brain2qwerty_v1.scripts.analyze --input <run>/callbacks/test_all_sentences.json \
    --train-sentences train.txt --lm-corpus eswiki.parquet --out analysis.json
```

## 4. Mac-specific notes

- Upstream only checked CUDA and silently trained on the CPU; `main.py` now uses `mps`.
- Throughput (M4 Pro): paper config 105 samples/s (17 GB); fast profile 375
  samples/s. bf16 autocast gives ~8%: the bottleneck is model size, not precision.
- DataLoader workers could keep a finished run alive for hours on macOS;
  `main.py` exits explicitly after a successful run.
- Only `best.ckpt` is saved on macOS (each checkpoint is 3–7 GB).
- Sensor regions are applied at batch time on the all-sensor cache, so one cache
  serves every region. They are sensor-level approximations: MEG fields spread,
  so excluding sensors attenuates, but does not remove, sensorimotor sources.
