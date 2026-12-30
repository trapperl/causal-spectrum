# 173 · Two neural JEPAs, side by side

**Complete.** Both models trained in lockstep on training recordings 0–1199 and stopped on the plateau rule after **6 passes, 4,048 updates each, 13.7 minutes**. Both are saved together, reload, and keep their optimizer state for further training. Monitoring used recordings 1200–1599 (400 recordings, 398 with a caption). The 61-record tail, validation and test stayed closed.

## Result

| On the 400 monitoring recordings, after pass 6 | Enhanced (owner's mathematics) | Reference (plain JEPA) |
|---|---|---|
| Image prediction loss (cosine, lower is better) | **0.180** | 0.239 |
| Sound prediction loss | 0.705 | 0.708 |
| Caption prediction from sight and sound | **0.917** | 0.942 |
| Within-recording image matching, 1 s ahead | 80.2% | 80.2% |
| The same model's own carry-forward | 83.3% | 82.3% |
| Within-recording sound matching | 50.4% | 53.9% |

- The enhanced model predicts its image and caption targets with lower loss than the reference at every pass. Sound is level. The two models have separate teacher spaces, so this difference is suggestive, not a strict ranking.
- **Neither model beats carrying the last scene forward** on within-recording image matching (80.2% against 82–83%). Sound matching is near chance (50%) for both.
- Monitored loss was lowest after pass 1 for both models and rose slowly afterwards, so the plateau rule stopped at its minimum of six passes. The 7½-hour budget was not needed.

## Curve

Each cell is enhanced / reference. Losses are cosine; matching is a percentage, with ties counted as half.

| Pass | Updates | Image loss | Sound loss | Caption loss | Image match | Image carry | Sound match |
|---|---|---|---|---|---|---|---|
| 1 | 1,048 | 0.184 / 0.226 | 0.748 / 0.747 | 0.748 / 0.843 | 75.8 / 81.0 | 84.2 / 84.8 | 50.6 / 48.4 |
| 2 | 1,648 | 0.168 / 0.239 | 0.741 / 0.720 | 0.847 / 0.896 | 80.8 / 81.0 | 83.2 / 85.5 | 51.4 / 49.9 |
| 3 | 2,248 | 0.166 / 0.253 | 0.723 / 0.711 | 0.883 / 0.912 | 80.0 / 80.5 | 82.8 / 82.5 | 54.6 / 50.9 |
| 4 | 2,848 | 0.172 / 0.246 | 0.714 / 0.701 | 0.892 / 0.923 | 79.8 / 81.0 | 83.2 / 83.0 | 51.9 / 49.4 |
| 5 | 3,448 | 0.175 / 0.252 | 0.707 / 0.702 | 0.910 / 0.955 | 79.5 / 82.8 | 83.5 / 82.0 | 50.4 / 48.6 |
| 6 | 4,048 | 0.180 / 0.239 | 0.705 / 0.708 | 0.917 / 0.942 | 80.2 / 80.2 | 83.2 / 82.2 | 50.4 / 53.9 |

## Run

Pin `771e666`, split prefix, seed 173. Python 3.12.3, torch 2.16.0+cu132, NumPy 2.3.5, on one RTX 4090. Peaks: GPU allocator 1.91 GB, host 2.76 GB, combined worker estimate 7.05 GB, all within limits. Paired snapshot 65 MB. Per-process driver telemetry was not available. No weights, logs, recordings or paths are published.
