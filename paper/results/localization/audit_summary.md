# Motor-removal audit (78 recordings)

- Coregistration `fiducials_only`: mean head-point distance 7.1 mm (median over recordings; p10–p90 4.9–10.3), template scale 1.00.
- Coregistration `headshape_scaled`: mean head-point distance 1.9 mm (median over recordings; p10–p90 1.7–2.2), template scale 0.97.
- Forward model failed (sensors inside template scalp): {'fiducials_only': 10}.

## headshape_scaled/empirical_60s

Branch operator condition number (whitened): median 19.5 (max p90 6131882.1); a well-conditioned map is invertible.

| Operator | Motor signal left (lower = better) | Non-motor signal kept (higher = better) |
|---|---|---|
| Branch: subtract forward-projected motor estimate (as applied) | 35% (26–58) | 85% (68–91) |
| Branch: same, after a decoder's best linear undo | 100% (0–100) | 85% (68–91) |
| Our sensor ablation (drop 78 central sensors) | 34% (0–66) | 61% (0–87) |
| Project out top-10 motor lead-field directions | 8% (0–27) | 30% (0–84) |
| Project out top-20 motor directions | 2% (0–8) | 25% (0–69) |
| Project out top-40 motor directions | 0% (0–1) | 16% (0–48) |
| Control: project out top-20 visual-cortex directions | 33% (0–91) | 16% (0–47) |
| Control: project out top-40 visual-cortex directions | 24% (0–77) | 9% (0–29) |

## headshape_scaled/adhoc

Branch operator condition number (whitened): median 8.0 (max p90 8.4); a well-conditioned map is invertible.

| Operator | Motor signal left (lower = better) | Non-motor signal kept (higher = better) |
|---|---|---|
| Branch: subtract forward-projected motor estimate (as applied) | 31% (29–33) | 84% (81–86) |
| Branch: same, after a decoder's best linear undo | 100% (100–100) | 84% (81–86) |
| Our sensor ablation (drop 78 central sensors) | 53% (40–69) | 77% (70–86) |
| Project out top-10 motor lead-field directions | 9% (8–11) | 51% (46–55) |
| Project out top-20 motor directions | 1% (1–2) | 34% (27–38) |
| Project out top-40 motor directions | 0% (0–0) | 18% (12–21) |
| Control: project out top-20 visual-cortex directions | 57% (49–65) | 22% (18–28) |
| Control: project out top-40 visual-cortex directions | 27% (22–34) | 9% (7–12) |

## fiducials_only/empirical_60s

Branch operator condition number (whitened): median 27.9 (max p90 7145508.0); a well-conditioned map is invertible.

| Operator | Motor signal left (lower = better) | Non-motor signal kept (higher = better) |
|---|---|---|
| Branch: subtract forward-projected motor estimate (as applied) | 36% (26–61) | 90% (63–95) |
| Branch: same, after a decoder's best linear undo | 100% (0–100) | 90% (63–95) |
| Our sensor ablation (drop 78 central sensors) | 33% (0–74) | 65% (0–91) |
| Project out top-10 motor lead-field directions | 4% (0–25) | 36% (0–87) |
| Project out top-20 motor directions | 1% (0–7) | 30% (0–79) |
| Project out top-40 motor directions | 0% (0–1) | 23% (0–62) |
| Control: project out top-20 visual-cortex directions | 31% (0–91) | 15% (0–30) |
| Control: project out top-40 visual-cortex directions | 17% (0–75) | 6% (0–15) |

## fiducials_only/adhoc

Branch operator condition number (whitened): median 8.4 (max p90 9.4); a well-conditioned map is invertible.

| Operator | Motor signal left (lower = better) | Non-motor signal kept (higher = better) |
|---|---|---|
| Branch: subtract forward-projected motor estimate (as applied) | 32% (29–34) | 87% (84–89) |
| Branch: same, after a decoder's best linear undo | 100% (100–100) | 87% (84–89) |
| Our sensor ablation (drop 78 central sensors) | 64% (48–78) | 85% (74–92) |
| Project out top-10 motor lead-field directions | 9% (8–11) | 59% (50–63) |
| Project out top-20 motor directions | 1% (1–2) | 43% (33–49) |
| Project out top-40 motor directions | 0% (0–0) | 25% (17–31) |
| Control: project out top-20 visual-cortex directions | 58% (53–66) | 19% (15–25) |
| Control: project out top-40 visual-cortex directions | 32% (27–41) | 7% (6–10) |

Median across recordings, 10th–90th percentile in brackets. Signal = noise-whitened lead-field energy of the motor (BA4/6/1/2/3 + 10 mm) or of all other cortical sources, assuming equal source power.
