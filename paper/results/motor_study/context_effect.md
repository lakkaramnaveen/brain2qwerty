Accuracy on high- minus low-predictability keystrokes of the same character (6-gram LM on training sentences; median split per character; 95% CI by bootstrapping test sentences).

| Model | Top-1 key acc | Context effect (within-character, pp) [95% CI] |
|---|---|---|
| baseline (s33) | 0.574 | +14.3 [+12.5, +15.2] |
| baseline (s34) | 0.573 | +13.5 [+11.7, +14.7] |
| remove random 10 | 0.503 | +12.7 [+10.7, +13.5] |
| remove motor 10 | 0.278 | +7.2 [+5.5, +8.3] |
| remove motor 10 (s34) | 0.258 | +6.2 [+4.7, +7.2] |
| remove motor 20 | 0.245 | +6.1 [+4.5, +7.2] |
| pre-press baseline | 0.476 | +11.2 [+9.5, +12.5] |
| pre-press remove motor 10 | 0.214 | +4.1 [+2.5, +4.9] |
| keep motor 10 only | 0.540 | +11.9 [+10.0, +12.7] |
| keep random 10 only | 0.193 | +5.1 [+3.8, +6.0] |
