# 126 · One experiment in an unfamiliar world

**Failed, 8 of 10 comparisons.** The 102.9M spatial network chose a better extra observation than random choice and improved on no extra observation, on both test streams. It beat the transformer on both. On familiar worlds it also beat coverage and the 7.1M network. On regional worlds, where the command pairing changes across half the board, it did not beat coverage, and the small network beat it.

[Protocol](../../binary/INQUIRY126.md) · [Request](../../requests/126-inquiry.md) · [Frozen code](https://github.com/trapperl/causal-spectrum/commit/f1e38374ee6171f2681f9e56ab84ccc1096410fb) · [Score](summary.json)

## Run

| Item | Value |
|---|---|
| Commit | `f1e38374ee6171f2681f9e56ab84ccc1096410fb` |
| Versions | Python 3.12.3, NumPy 2.3.5, PyTorch 2.16.0+cu132, CUDA 13.2, RTX 4090 |
| Tests | 22 of 22 passed, none skipped |
| Smoke input digest | `bee95c74…` matched |
| Tiny FP32 CPU/GPU agreement | max absolute difference 2.5e-7 (spatial), 2.9e-7 (transformer) |
| Projected time from smoke | 2,312 s, including 30% and 600 s |
| Total elapsed | 1,365 s, one uninterrupted run, no resume |
| Peak GPU memory | 5.18 GB allocated, 5.60 GB reserved |
| Peak host memory | 2.53 GB |
| Local output | 0.84 GB |
| Energy | Not measured |

| Model | Parameters | Seed | Training s | Worlds/s in smoke | Final loss | Weight SHA-256 |
|---|---:|---:|---:|---:|---:|---|
| Large spatial | 102,876,034 | 126013 | 584 | 902 | 0.0951 | `d947194a313fec30…` |
| Small spatial | 7,100,546 | 126011 | 105 | 4,981 | 0.0971 | `3f6816b4f5c300d6…` |
| Transformer | 99,353,858 | 126012 | 591 | 891 | 0.1073 | `b0a270736cbdc404…` |

Each model saw the same 524,288 training worlds once. Full digests are in `summary.json`. The weights remain on the local machine only.

## Primary test: motion IoU, large active minus each control

4,096 worlds per stream. Supported means the gain exceeds two paired standard errors. No adjustment for multiple comparisons.

| Control | Familiar gain ± SE | Result | Regional gain ± SE | Result |
|---|---:|---|---:|---|
| Large, no question | +0.0300 ± 0.0007 | supported | +0.0241 ± 0.0010 | supported |
| Large, random | +0.0088 ± 0.0007 | supported | +0.0027 ± 0.0011 | supported |
| Large, coverage | +0.0055 ± 0.0006 | supported | +0.0009 ± 0.0009 | inconclusive |
| Small, active | +0.0009 ± 0.0004 | supported | −0.0200 ± 0.0010 | adverse |
| Transformer, active | +0.0075 ± 0.0006 | supported | +0.0189 ± 0.0012 | supported |

| Decision | Result |
|---|---|
| Useful intervention (beats random and none on both streams) | yes |
| Learned prioritization (beats coverage on both) | no, regional inconclusive |
| Added capacity (beats small active on both) | no, regional adverse |
| Beats transformer (on both) | yes |
| Overall (all ten) | **no** |

## Secondary measures, active policy

| Model | Stream | Motion IoU | Link accuracy | Brier | Exact one-step boards | Exact 8-step paths | Endpoint cells | Four-step goals | Exact forecasts |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Large | familiar | 0.951 | 0.968 | 0.0223 | 0.349 | 0.086 | 0.903 | 0.999 | 0.134 |
| Small | familiar | 0.950 | 0.967 | 0.0230 | 0.333 | 0.078 | 0.901 | 0.999 | 0.123 |
| Transformer | familiar | 0.944 | 0.963 | 0.0261 | 0.301 | 0.054 | 0.891 | 0.997 | 0.094 |
| Large | regional | 0.741 | 0.794 | 0.1668 | 0.000 | 0.000 | 0.731 | 0.766 | 0.000 |
| Small | regional | 0.761 | 0.815 | 0.1365 | 0.000 | 0.000 | 0.735 | 0.775 | 0.000 |
| Transformer | regional | 0.722 | 0.780 | 0.1676 | 0.000 | 0.000 | 0.718 | 0.690 | 0.000 |

All twelve model and policy arms for both streams, with paired contrasts for every metric, are in `summary.json`.

## What the numbers show

- One extra board helped every model on both streams. For the large model, active choice beat random choice on both streams.
- On familiar worlds the large model's lead over the small model was small: +0.0009 motion IoU.
- Regional worlds were much harder for every model. Link accuracy fell from about 0.97 to about 0.79, and no model produced an exact one-step board pair or an exact eight-step path. The small model was better calibrated there (Brier 0.137 against 0.167). One reading is that the larger network relied more on a board-wide pairing that the regional stream breaks. This run cannot separate that from differences between single initializations.
- The large model's validation motion IoU with active choice reached 0.949 by update 1,024 and ended at 0.952. Most of the later training changed little on the validation worlds.
- The transformer's average training loss was 0.326, against 0.109 for the large spatial network, so it started learning more slowly. It finished with a higher loss (0.107) and lower scores on both streams.
- The four-step goals and exact forecasts are dependent on the eight-step trajectory, as the protocol states. No planning claim follows from motion alone.

## CPU demonstration

After sealing, `binary/play126.py --model large --example 0` loaded the saved large export on CPU in FP32 and ran one unscored demo world. It chose panel 4 (command 1). Link accuracy rose from 0.972 to 0.986, motion IoU from 0.978 to 1.000, and forecast errors fell from 4 cells to 2. Both plans reached the goal. The small and transformer exports also loaded and ran.
