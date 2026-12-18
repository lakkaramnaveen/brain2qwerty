### Sensor regions and time windows (test set; 95% bootstrap CI)

| Scenario | CER | CER + LM | Δ CER vs all (paired) | Top-1 | Hand errors | Within-hand acc. | Neighbour-key errors (chance) |
|---|---|---|---|---|---|---|---|
| All 306 sensors | 0.519 [0.488, 0.552] | 0.468 [0.426, 0.507] | — | 47.1% | 11.1% | 53.0% | 37.8% (19.4%) |
| Without sensorimotor sensors (228) | 0.559 [0.530, 0.589] | 0.496 [0.461, 0.530] | +0.040 [+0.019, +0.063] | 43.6% | 13.8% | 51.2% | 37.0% (19.4%) |

### Chance-level controls (same test sentences)

| Decoder that ignores the brain | CER |
|---|---|
| Always the most frequent key | 0.873 [0.869, 0.877] |
| Keys of a different sentence | 0.690 [0.626, 0.746] |
| Language model alone | 0.831 [0.819, 0.843] |
