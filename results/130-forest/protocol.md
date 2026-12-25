# 130 · Which grains should be allowed to touch?

Can we lower 16-step forecast error by allowing every placement guaranteed to reveal its directions, including placements with adjacent grains?

## Fixed design

Use the [129 world generator](../../binary/world129.py) and [16-step scorer](../../binary/reference129.py) on disjoint seeds. We keep four calibration panels, one paid follow-up, 24 × 24 boards, 144 grains and exactly six previously unmeasured directions per movement line. The two command options are horizontal and vertical. The scorer alone has the true map, fresh starting board and future commands. Each policy commits to one board before any replies. Decoders using the same question share that reply. Check every reading and reject any unidentifiable placement, inconsistent reply, false certificate or repeated link.

The [129 GPU study](../../binary/RANK129.md) uses a neural decoder and a ranker over 32 candidates. Here a new integer CPU learner provides the same site priorities and completion rule to three policies. We hold the decoder fixed and change the possible placements. This is a test of the placement rule, with no head-to-head claim against the 129 networks.

| Policy | Admissible placements in each cyclic line |
|---|---|
| parity | All six sites even or all six odd, as in 129 |
| separated | Either parity at any site, with no adjacent grains including at the seam |
| forest | Any placement satisfying the [127 theorem](../127-anchor/math.md) |

There are 1,848, 24,752 and 103,816 such patterns respectively before excluding measured directions. Maximize the sum of integer variances on each line and take the better axis. Prefer the parity solution on a line tie, then fewer adjacent pairs, then the lexicographically first ordered sites. For parity alone prefer even on a parity tie and smaller coordinates on site ties. Prefer the horizontal axis on a board tie. Parity gives the optimum of the 129 variance rule for the same probabilities. Every question remains readable even when its reply contains collisions.

![Six grains and three optima](line.svg)

## Learning and inference

Fit three tables of 954 unsigned 16-bit entries on 8,192 training worlds. The fields are the horizontal direction A, the vertical direction B and their pairing D = A XOR B. Learn from unknown centers and the observed ternary neighborhood at the eight immediate surrounding sites. The pairing is observed only at sites read under both commands. Pool rotations and reflections and use simultaneous sign reversal of each field's neighbors and target. Add one count to each outcome and round to a scale of 4,096, ties to even. Use the four initial observations and include one extra random observation in every odd-indexed training world.

During evaluation clamp measured bits. If 16 or more observed pairings all agree, set each unmeasured pairing to that value with a remaining disagreement score of 1/4,096. Give each pair (a,b) weight proportional to the product of its three table scores for a, b and a XOR b. Normalize by summing the four weights and marginalize for each direction. Clamp unmeasured scores to 1 through 4,095. These are estimates under an independence approximation. The solver receives no mask family. Rank each link with integer utility floor(q(4,096−q)/1,024), using the estimated direction score q before the reply. Recompute the estimates after the reply, resolving exact 0.5 ties toward the positive axis. The forecasting program uses the frozen [110 graph](../110-probes/summary.json).

Supplementary arms are the 129 practice neighbor vote with parity placement (vote), parity maximization with all utilities zero and the coupled decoder (count), a vertical-only pair of parity and forest optimizers, two decoders on the full forest's exact reply (direct single-field table or neighbor vote), and the coupled decoder on the vote's placement. These separate changes to the placement, command choice and completion. None affect the primary decision.

## Streams and decision

Generate each batch of 64 using NumPy 2.3.5 with [root, batch index, substream] as in 129. Substreams 0, 1 and 2 draw fields, panels and a private future independently.

| Use | Roots | Batch indices |
|---|---|---|
| Fit | 18000130 | 0–127 |
| Pilot and transfer practice | 16000130, 16000131 | 0–3 |
| Familiar and transfer tests | 23000000, 23000001 | 0–127 |

The familiar generator mixes globally aligned and smoothly varying regions. The transfer generator assigns each site to the nearest of eight seeds on a torus and colors the eight regions in two groups of four. Each forecast starts with 144 grains and executes 16 commands using its own previous output. Count all incorrect cells over those steps, out of 9,216 per world.

**Pass only if forest reduces mean error by more than two paired standard errors against parity and against separated on both streams.** Use individual worlds as pairs. For control minus forest differences with sum S, sum of squares T and sample size n, require S > 0 and (n−1)S² > 4(nT−S²). Report wins, ties and losses. The four tests are unadjusted and use one fitted model. A miss completes the study. Secondary diagnostics include link mistakes, endpoint error, perfect paths, first-step motion counts, selected axis, adjacency and mixed-parity lines.

[The pilot](pilot.json) preceded this freeze. An earlier development check used 512 training worlds on the same practice roots. No final cases were used in development. Run [the study](../../binary/run130.py) from the project root with one NumPy thread.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest discover -s binary -p 'test_*130.py'
python binary/test_read130.py --exhaustive
python binary/run130.py results/130-forest --pilot --audit
python binary/run130.py results/130-forest --audit
python binary/plot130.py | cmp - results/130-forest/line.svg
~~~

A fresh run uses a new destination without the audit flag. The audit refits the tables from scratch and checks the model bytes, source hashes, exact metrics, decisions and a digest of each stream's evidence, choices, replies, maps and scores. Timings and machine details are excluded from the digest.
