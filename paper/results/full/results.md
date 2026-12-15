### Sensor regions and time windows (test set; 95% bootstrap CI)

| Scenario | CER | CER + LM | Δ CER vs all (paired) | Top-1 | Hand errors | Within-hand acc. | Neighbour-key errors (chance) |
|---|---|---|---|---|---|---|---|
| All 306 sensors | 0.418 [0.407, 0.428] | 0.366 [0.354, 0.378] | — | 57.4% | 8.9% | 61.6% | 40.1% (19.4%) |
| Without sensorimotor sensors (228) | 0.457 [0.447, 0.468] | 0.404 [0.392, 0.417] | +0.040 [+0.033, +0.047] | 53.4% | 10.5% | 58.9% | 37.6% (19.4%) |
| Left language-area sensors only (78) | 0.546 [0.536, 0.556] | 0.513 [0.501, 0.524] | +0.129 [+0.120, +0.138] | 43.1% | 16.1% | 50.7% | 33.7% (19.4%) |
| Sensorimotor sensors only (78) | 0.561 [0.551, 0.570] | 0.536 [0.525, 0.546] | +0.143 [+0.133, +0.153] | 41.8% | 17.8% | 50.3% | 32.6% (19.4%) |
| All sensors, window ends at key press | 0.507 [0.497, 0.517] | 0.460 [0.449, 0.472] | +0.089 [+0.081, +0.098] | 47.6% | 16.4% | 56.5% | 34.0% (19.4%) |
| Without sensorimotor, window ends at key press | 0.550 [0.540, 0.560] | 0.499 [0.487, 0.511] | +0.133 [+0.124, +0.141] | 42.9% | 18.7% | 52.2% | 32.7% (19.4%) |

### Chance-level controls (same test sentences)

| Decoder that ignores the brain | CER |
|---|---|
| Always the most frequent key | 0.871 [0.870, 0.873] |
| Keys of a different sentence | 0.715 [0.700, 0.731] |
| Language model alone | 0.830 [0.826, 0.834] |

### Data scaling (fixed test set)

| Fraction of training sentences | CER | CER + LM | Top-1 |
|---|---|---|---|
| 0.1 | 0.831 [0.825, 0.836] | 0.761 [0.754, 0.769] | 14.7% |
| 0.25 | 0.664 [0.656, 0.672] | 0.619 [0.610, 0.628] | 31.4% |
| 0.5 | 0.542 [0.533, 0.550] | 0.504 [0.493, 0.515] | 44.8% |
| 1 | 0.418 [0.407, 0.428] | 0.366 [0.354, 0.378] | 57.4% |
