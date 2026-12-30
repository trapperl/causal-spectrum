# 170 · First CSWORLD8 checkpoint on real streams

**Complete.** One model trained once on AVCaps training records 0–1599 (caption bytes, 48×48 RGB pixels, 8 kHz PCM), in four resumed chunks of 400. The final checkpoint reloads, with `sources_started 1600` and `open 0`. The next cursor is 1600. **Quality: no.** On unseen training records the learned maps make pixels and sound worse than the model's own raw path. Both get worse as training continues, and both lose to xz. The learned maps help on caption text.

## Run

| | |
|---|---|
| Code | `world grow` at `a3f1dc5`. The grow sources and adapter are unchanged through `db82352`. |
| Trigger | The owner's local instruction. Request 170 pinned the same job. No relaunch, retry or rescore. |
| Order | `stream.py av --order rotate`, training records [0,400), [400,800), [800,1200), [1200,1600) |
| Frozen reads | Training records [1600,1661), 61 clips: 3,397 text, 3,373,056 image and 7,808,000 sound bytes. Read after every chunk, so this is not an independent final test. |
| Time | Training 260, 280, 293 and 305 s. Scoring 59–63 s each. 24.6 min wall clock in total. CPU only, one process. |
| Peak memory | 2.37 GB resident. The address limit was 10 GiB. |
| Snapshot | 453–454 MB each. All local files came to 1.8 GB. |
| Closed | Validation, test, other recordings and labels. No duplicate check was done, and no independence of sources is claimed. |

## Frozen bits per byte on the 61 clips

Lower is better. "Model" uses the learned maps. "Raw" is the same checkpoint's raw path without them.

| After records | Text model | Text raw | Image model | Image raw | Sound model | Sound raw |
|---|---|---|---|---|---|---|
| 400 | 1.973 | 1.973 | 6.540 | 6.329 | 6.780 | 6.511 |
| 800 | 1.954 | 2.047 | 6.694 | 6.496 | 7.076 | 6.658 |
| 1,200 | 1.946 | 2.117 | 6.821 | 6.638 | 7.193 | 6.785 |
| 1,600 | **1.960** | 2.177 | **6.929** | 6.760 | **7.369** | 6.902 |

Reference on the same image and sound bytes: xz (preset 9e) gives **5.609** for images and **5.724** for sound. A same-pixel-one-frame-earlier predictor with adaptive counts gives 7.511 for images. The frames are one second apart. A same-byte-lane predictor gives 6.312 for sound.

## What the model built (after 1,600 records)

| | |
|---|---|
| Definitions | 3,423 versions, 58 withdrawn, 1,049 recursive, maximum depth 5, 9 full scopes |
| Pooled maps | 2 |
| Trials | 541 pending, 37,050 rejected |
| Noise rule | 289 calibrated panels, cutoff **0**, so no fitted statistical pooling |
| Frozen reads | On images: 3.06 M rule reads, 0.16 M recursive, 0.99 M cross-channel. On sound: 7.26 M rule reads, 2.51 M recursive, 2.95 M cross-channel. On text: 1,521 rule reads, 19 shared. |
| Path memory | **Full at 4 GiB during the first 400 records** (19.9 M suffixes). 404,640,020 new-path refusals by the end. Graph refusals: 0. |

## Reading

- The learned maps help on caption text: 1.96 against 2.18 bits per byte. They hurt on pixels (+0.17) and sound (+0.47). Reads, recursion and cross-channel use alone do not make predictions better.
- The raw path gets worse with every chunk, on images from 6.33 to 6.76. Its path table filled inside the first chunk and refused new paths after that. The later records only changed the counts on paths already stored. Memory runs out long before the stream ends.
- The noise rule never set a cutoff, so the statistical part of the design was not active on this data.
- This is a property of this build on this stream. It does not test the mathematics' limits. The next build questions are: (1) eviction or compaction for the path table, (2) why the learned rows lose to the raw path on pixels and PCM after they pass confirmation, (3) why no cutoff fitted from 289 panels.

The checkpoint, cursor record, logs and all media stay private.
