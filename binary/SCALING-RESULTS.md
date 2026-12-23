# 060 · The learned scaling rule worked on the first swing

[Study plan](SCALING.md) · [Estimator](SCALING-FIT.md) · [Host report](../results/060-scaling-first-swing/report.md) · [All 16 families](../results/060-scaling-first-swing/evidence.json) · [Independent check](scaling-results/review.json)

**The model swung up and held 107 of 128 new simulated pendulums on the first attempt.** Each learner started with 17 source bodies. For each new body it received the two rod lengths and committed to a feedback policy before any target movement. It had one motor, a passive elbow and no demonstration or practice attempt.

The strongest evidence that the learned rule mattered came from changing just one coefficient. Outside the training range the learned model balanced **76 of 96**. Keeping its direct shoulder torque coefficient at the reference value and replanning with every other coefficient unchanged balanced **0 of 96**.

## What it inferred

Write $a$ for upper length and $b$ for lower length. We supplied a family of equations in which a coefficient could vary as $C a^x b^y$ or as a sum of two such terms. The learner estimated the exponents across the 174 numerator positions without term labels or a list of candidate exponents. The evaluator checked the direct torque term against the [hypothesis from 059](LIVING-RESULTS.md#a-physics-check-on-the-two-recorded-examples).

| Exponent | Mean over 16 fits | Minimum | Maximum |
|---|---:|---:|---:|
| Upper rod | −1.999977 | −2.000244 | −1.999777 |
| Lower rod | −0.0000004 | −0.000312 | +0.000258 |

All 16 families recovered both exponents within 0.10 of $(-2,0)$. With shuffled source lengths, none did. At a fixed elbow angle and payload, doubling the upper length would reduce the predicted shoulder response to the same torque to about a quarter. The lower length cancels in that response. It still affects other terms in the equations.

Every target passed the 2% torque response check across 33 elbow angles. The worst relative error over those tests was 0.0208%. All 128 also passed the separate 10% acceleration forecast check on 128 queries per body.

## Where first swings worked

| Geometry | Learned | One term fixed | Nearest equation | Affine fit | True dynamics |
|---|---:|---:|---:|---:|---:|
| Inside training range | 31/32 | 2/32 | 30/32 | 30/32 | 31/32 |
| Longer rods | 18/32 | 0/32 | 3/32 | 4/32 | 16/32 |
| Shorter rods | 30/32 | 0/32 | 1/32 | 16/32 | 30/32 |
| One longer, one shorter | 28/32 | 0/32 | 8/32 | 0/32 | 30/32 |
| Outside training range | **76/96** | **0/96** | **12/96** | **20/96** | **76/96** |
| Overall | **107/128** | **2/128** | **42/128** | **50/128** | **107/128** |

On the 96 extrapolations the gain was 79.17 ± 5.79 percentage points over fixing one term, 66.67 ± 4.56 over nearest, 58.33 ± 4.03 over affine and 78.12 ± 5.64 over shuffled labels. Each exceeded twice its paired standard error over the 16 independent families. The shuffled model settled 1/96, the nominal model 0/96. All prespecified tests passed. The study was exploratory with no multiple-testing correction.

**Long rods account for 14 of the 21 misses.** The planner with true accelerations succeeded on only 16/32 long bodies. Across all geometries the two planners both succeeded on 105 targets, each succeeded alone on two and both missed 19. The equal totals give no evidence of an overall performance difference. They do not establish equivalence. Eleven learned swings crossed the speed limit. No source exploration did.

The next useful test is to vary planning time and initialization on long rods while holding the learned equations and motor limits fixed. Comparing against the same changes with true dynamics would help distinguish planning failures from remaining model error.

## Other patterns worth testing

After scoring, we inspected three other fitted coefficient positions in the two available models. These are exploratory observations from two families. The values below are exponents of $(a,b)$ in each coefficient. Angles $q,r$ describe the shoulder and relative elbow, and $v,w$ are their rates.

| Numerator term and channel | First family | Independent sample | Suggested scaling |
|---|---:|---:|---:|
| $\tau\cos r$ in elbow acceleration | (−0.99862, −1.00059) | (−0.99981, −1.00029) | $1/(ab)$ |
| $\sin q$ in shoulder acceleration | (−0.99998, +0.00009) | (−0.99995, −0.00002) | $1/a$ |
| $vw\sin r$ in shoulder acceleration | (−1.00035, +0.99956) | (−0.99991, +1.00008) | $b/a$ |

The [review](scaling-results/review.json) preserves these values at zero-based row and channel positions (9,1), (38,0) and (5,0). The common Fourier denominator is assumed constant across geometries in each family. The learner had exact lengths and precise sensors. Training and new bodies within a family shared hidden tip mass and friction. The results do not establish transfer to a new load or to hardware.

## Watch every first swing in family one

The [recording](../results/060-scaling-first-swing/model.json) contains both policies on all eight targets from block zero. The learned model settled 4/8 in this family and the fixed-term model settled 0/8. The first family had a lower success rate than the study overall. The two longer pairs start at 17.4 and 23.6 seconds, the shorter ones at 29.8 and 36.0, and the mixed pairs at 42.2 and 48.4.

The [optional renderer](scaling_film.py) uses Pillow and ffmpeg with libx264. It reads the actual recorded joint angles and commands. Every swing and hold plays at 50 frames per second, one frame per simulated step. Use an unused output path.

~~~sh
python binary/scaling_film.py --model results/060-scaling-first-swing/model.json --out runs/first-swings.mp4
~~~

## Timing and verification

Claude reported 168.58 seconds from smoke through scoring, including 147.29 seconds of scored computation. Simulation, fitting and trajectory optimization ran on CPU. CUDA ranked candidate motor commands on the RTX 4090. All 11 host tests passed, and 606,960 integer costs matched the CPU exactly.

The host reproduced block zero and its model. Independent review verified code and model digests, all 87 scores and 73 paired statistics, checked the records of all 16 families against their score counts, and reproduced preselected block 1 on CPU. All 87 sampled scores and the sampled family evidence matched exactly. We also checked the full torque response against the analytic expression for both available models. No other blocks or previous experiments were replayed.
