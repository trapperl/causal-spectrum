# 169 stage 1 · Can one swap learner connect real captions, pictures and sound?

**No, not with this build.** On 99 blind pairs of real video clips, the full model picked the right pictures **and** the right sound for a human caption 30.1% of the time. Chance is 25%, and the 0.25% lower bound is 23.9%. Every simpler version landed within a few points of it. No mandatory bar was met. This tests the build, which turned real media into very coarse integer measurements. It is not a test that rules out the owner's rule: the learner itself checked out exactly (below), but the measurements it was given carry little of what the captions describe.

| Version | Four-way exact (chance 25%) | Caption → pictures (chance 50%) | Caption → sound (chance 50%) | Full minus this (points) |
|---|---:|---:|---:|---:|
| Full model: your swap rule, learned classes on learned classes | 30.1% | 54.2% | 50.2% | — |
| Flat: raw tests only, no learned classes | 31.8% | 53.4% | 54.0% | -1.7 (-5.2 to +1.7) |
| One level of learned classes | 29.5% | 52.4% | 52.2% | +0.7 (-2.4 to +3.7) |
| No merging (every spelling its own class) | 32.2% | 56.6% | 53.2% | -2.0 (-5.2 to +1.2) |
| Training clips scrambled across senses | 26.9% | 49.8% | 51.9% | +3.2 (-3.2 to +9.6) |
| Three separate two-sense models | 31.8% | 54.5% | 54.2% | -1.7 (-5.4 to +2.0) |
| Full, first level switched off | 29.0% | 52.4% | 53.0% | +1.2 (-1.9 to +4.0) |
| Full, second level switched off | 31.6% | 55.4% | 52.2% | -1.5 (-3.7 to +0.7) |
| Full, classes shared across senses switched off | 31.5% | 53.7% | 52.5% | -1.3 (-3.5 to +0.8) |

Full minus each version is in percentage points, with an unadjusted 95% interval over pairs. None is reliably positive.

**What the model did learn.** On the training stream it published 1,030 maps across three waves, with 209 at depth 2 and 52 at depth 3 (two successive promotions). Ten of its classes were read by more than one output sense. Each map had to beat its incumbent on both halves of an unseen wave of 192 clips before it was kept. On the blind clips, that learning mostly didn't carry over. Mean gain over root per reading (in units of L²): {'I': '+0.0009', 'S': '+0.0018', 'T': '-0.0006'} for text, pictures and sound targets. The lift from each input was also not reliably positive: {'I': '+0.0015', 'S': '+0.0007', 'T': '+0.0045'}.

**Verdicts.** Grounding no. Compounding no (it needs grounding). Useful sharing no. Pooling no: merged and unmerged used similar bytes (198,488 vs 196,088) and scored about the same. The noise gate and forecast walk are stage 2 and were not tested.

## Why I think the build fell short

- **Coarse measurements.** Pictures became region colour, brightness, edge and motion averages at three thresholds. Sound became level, roughness, zero-crossing and loudness-shape statistics. Captions became 3–6 byte runs. That is far from "a dog in water" or "people talking".
- **Weak targets.** The 64 text targets picked by the balance rule are mostly function-word fragments (such as "the"), which pictures and sound cannot predict. Sound yielded only 19 balanced targets, not 64, so that direction is underpowered.
- **Small data for exact counting.** 891 discovery and 576 confirmation clips, with one caption each. Exact row equality on noisy counts rarely merges, so pooling had little to work with. That is what the stage 2 noise rule is for.
- **The trace criterion was too weak to mean anything.** Every correct query had at least one of its 192 forecasts on a depth-3 route that read both visible senses (179 of 179), because a deep route somewhere is common. It does not show that the deep route caused the correct choice, and the cut results say it didn't.

## Integrity

- Learner integer-only (Python integers), no pretrained encoders, word lists, labels or GPT captions. Frames and audio were decoded by ffmpeg 7.0.2 (area scaling, 8 kHz mono), outside the learner.
- Each forecast is computed from a fresh state with the target packet absent; the code asserts the visible set. 21,609 training forecasts were recomputed by the per-query path and matched the training partitions exactly.
- Splits: official train/test. 3 exact duplicate clips (decoded frames) were removed; one test clip was dropped to make 99 pairs. Grouping by original source was not verifiable, so the pairs are treated as deduplicated recordings. The validation split was untouched and is free for development.
- The test set has now been used once. Any rebuild should be developed on the validation split, then scored once on test.

## Run

AVCaps (TUT-ARG), CC BY-NC 4.0, pinned dataset revision, used for noncommercial research. Media, captions, features and models stay local. CPU only, 8 workers, total 80 s after decoding (decoding took about 3 minutes). Code: [binary/av](../../binary/av/).
