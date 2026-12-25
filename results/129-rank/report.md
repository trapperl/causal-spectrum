# 129 · Learning which experiment to run

**Failed.** The learned ranker cut 16-step forecast errors against count and random choice on both streams. Against the variance rule it gained 4.0 errors per world on familiar worlds, below the 1% check, and lost 2.1 errors on transfer worlds. On transfer worlds it picked the vertical board in 16,380 of 16,384 worlds, which is also what the variance rule picked in every one.

[Protocol](../../binary/RANK129.md) · [Request](../../requests/129-rank.md) · [Frozen code](https://github.com/trapperl/causal-spectrum/commit/b9fa4925d61a1587f4b554f3c69c84186c2febd2) · [Score](summary.json)

## Run

| Item | Value |
|---|---|
| Commit | `b9fa4925d61a1587f4b554f3c69c84186c2febd2` |
| Versions | Python 3.12.3, NumPy 2.3.5, PyTorch 2.16.0+cu132, CUDA 13.2, RTX 4090 |
| Tests | 43 of 43 passed, none skipped |
| Practice digest | `9e7ccaaa…` matched |
| CPU/GPU agreement | Motion, menu and trajectories exact, zero mismatches. Tiny FP32 networks max absolute difference 1.8e-7 (decoder), 2.4e-7 (ranker) |
| Projection from smoke | 18,712 s, including 30% and 600 s |
| Total elapsed | 13,750 s (3 h 49 min), one uninterrupted run, no resume |
| Checkpoints | Written on schedule; final checkpoint and both exports retained locally |
| Peak GPU memory | 7.18 GB allocated, 7.32 GB reserved |
| Peak host memory | 2.15 GB |
| Energy | Not measured |

| Model | Parameters | Seed | Updates × worlds | Training s | Worlds/s | Final loss | Export SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---|
| Decoder | 39,381,122 | 129011 | 8,192 × 64 | 883 | 593.6 | 0.1574 | `4d41ff4bbe11d27c…` |
| Ranker | 6,576,001 | 129012 | 24,576 × 16 | 12,530 | 31.4 | 0.2645 | `6406901d11c25ba6…` |

Full digests are in `summary.json`. Weights stay on the local machine.

**GPU utilization.** The job's built-in sampler recorded "unavailable", because the NVML Python binding is not installed in this environment. Separately, `nvidia-smi` was sampled every five minutes during the run:

| Stage | Samples | Utilization mean (range) | Power mean | Memory in use (whole card) |
|---|---:|---:|---:|---:|
| Decoder training | 3 | 95% (94–96) | 354 W, one reading during warm-up at 224 W | 9.4 GB |
| Ranker training | 42 | 94.5% (82–98) | 402 W | 7.2 GB |
| Final evaluation | 1 | 90% | 384 W | 3.4 GB |

These are spot readings, not an energy measurement.

## Primary test: 16-step cell errors avoided by the learned choice

16,384 worlds per stream. Gain = control errors minus learned errors, per world. Supported means the gain exceeds two paired standard errors. No adjustment for multiple comparisons.

| Control | Familiar gain ± SE | Relative | Wins / ties / losses | Transfer gain ± SE | Relative | Wins / ties / losses |
|---|---:|---:|---|---:|---:|---|
| Variance | +4.02 ± 0.54 ✓ | 0.95% | 4,051 / 8,768 / 3,565 | −2.12 ± 0.52 **adverse** | −0.35% | 4,197 / 7,507 / 4,680 |
| Count | +412.2 ± 1.9 ✓ | 49.4% | 15,752 / 132 / 500 | +282.8 ± 2.0 ✓ | 31.8% | 14,053 / 26 / 2,305 |
| Random | +175.4 ± 1.9 ✓ | 29.4% | 10,803 / 2,758 / 2,823 | +119.6 ± 1.7 ✓ | 16.5% | 10,637 / 1,744 / 4,003 |
| Horizontal (fixed) | +269.1 ± 2.1 ✓ | 39.0% | 12,568 / 2,110 / 1,706 | +158.1 ± 2.0 ✓ | 20.7% | 12,114 / 55 / 4,215 |
| Vertical (fixed) | +7.74 ± 0.64 ✓ | 1.8% | 4,799 / 7,617 / 3,968 | −2.11 ± 0.52 **adverse** | −0.35% | 4,202 / 7,501 / 4,681 |

| Decision | Result |
|---|---|
| Beats variance, count and random on both streams (overall) | **no** |
| Beats variance on both | no, transfer adverse |
| Relative reduction over variance at least 1% on both | no (0.95% and −0.35%) |
| Beats both fixed axes on both | no, transfer vertical adverse |

## Secondary measures

| Policy | Stream | Mean errors (16 steps) | Last-step errors | Exact 16-step paths | First-step motion IoU | Link accuracy | Vertical choices | Same slot as learned |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Learned | familiar | 421.6 | 42.8 | 1,159 | 0.9814 | 0.9878 | 14,293 | 16,384 |
| Variance | familiar | 425.6 | 43.1 | 1,134 | 0.9813 | 0.9878 | 14,403 | 2,985 |
| Vertical | familiar | 429.3 | 43.5 | 951 | 0.9812 | 0.9877 | 16,384 | 2,728 |
| Random | familiar | 597.0 | 56.7 | 744 | 0.9707 | 0.9806 | 8,170 | 492 |
| Horizontal | familiar | 690.7 | 63.9 | 957 | 0.9652 | 0.9768 | 0 | 396 |
| Count | familiar | 833.8 | 75.1 | 88 | 0.9546 | 0.9695 | 0 | 0 |
| Learned | transfer | 605.3 | 57.2 | 47 | 0.9678 | 0.9780 | 16,380 | 16,384 |
| Variance | transfer | 603.2 | 57.1 | 48 | 0.9682 | 0.9784 | 16,384 | 3,279 |
| Vertical | transfer | 603.2 | 57.1 | 48 | 0.9682 | 0.9784 | 16,384 | 3,279 |
| Random | transfer | 724.9 | 67.4 | 13 | 0.9606 | 0.9731 | 8,192 | 563 |
| Horizontal | transfer | 763.4 | 71.3 | 0 | 0.9592 | 0.9721 | 0 | 1 |
| Count | transfer | 888.2 | 80.4 | 0 | 0.9496 | 0.9655 | 0 | 0 |

Every board measured exactly 144 new directions in every world, as designed. The run raised no certificate or reading failure.

## What the numbers show

- The choice of axis carried most of the effect. Vertical boards were far better than horizontal ones on both streams, and the learned ranker and the variance rule both chose vertical most of the time.
- On familiar worlds the ranker beat variance by about 1%. It agreed with variance's slot in only 2,985 of 16,384 worlds, so it was picking different vertical boards and doing slightly better with them.
- On the Voronoi transfer worlds the variance rule chose vertical in every world and the vertical control matched it almost exactly. The ranker also chose vertical in all but four worlds but picked different slots, and lost about 2 errors per world.
- The ranker's validation advantage over variance (128 worlds per check, SE about 6.5) fell from about 10–12 errors mid-training to 1.5 at the end. These checks were too small to tell real change from noise, and the final export was kept as required.
- The decoder's accuracy on unknown directions reached 0.928 after 1,024 updates and 0.933 at the end.
- Each network has one initialization. Variability between training runs is not measured.
