# Results

Each folder holds one trained model's outputs on the held-out test sentences:

- `analysis.json`: metrics from `brain2qwerty_v1/scripts/analyze.py`
  (CER with 95% bootstrap CI, with and without the language model; top-1/top-5
  key accuracy; hand error rate; within-hand accuracy; neighbour-key error
  fraction; chance-level controls)
- `test_predictions.json.gz`: per sentence, the typed keys, predicted keys and the
  full 29-way logits for every keystroke (re-analyse without retraining)
- `training_metrics.csv`: per-epoch train/validation loss and CER

`pilot/`: 2 subjects (S1, S2), fast profile, 40 epochs.
`full/`: all 24 subjects, fast profile, 15 epochs (paper results).

Trained checkpoints (3-7 GB each) are not stored in git.
