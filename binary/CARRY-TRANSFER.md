# 061 · Can two new bodies be enough after learning from other families?

[060 results](SCALING-RESULTS.md) · [Transfer code](carry_transfer.py) · [Tests](test_carry_transfer.py) · [Runner](carry_experiment.py)

In 060 each family started over with 17 calibration bodies. Here three families teach a common rule for how equation coefficients vary with length. The test is whether this rule reduces calibration in a fourth family with an independently drawn payload and two friction coefficients.

## Decisions fixed before scoring

1. **Useful transfer.** On the 96 targets outside the source range, require at least 60% settled for `carry2` and gains greater than two paired standard errors over **each** of `fresh2` and `near2`. All three receive exactly the same two new source histories. A loss beyond two errors is adverse. Report comparisons within two errors as inconclusive. Failure of any requirement leaves the primary claim unsupported.
2. **Approaches the 17-body benchmark.** Also require the outside settlement difference `carry2` minus `full17`, less twice its standard error, to exceed −10 percentage points. Over all 128 targets require at least 90% of `carry2` acceleration forecasts to pass and the overspeed rate difference `carry2` minus `full17`, plus twice its standard error, to be below +5 percentage points. Report each condition separately. These are operational margins for this study. A tie alone cannot establish comparable performance.

Use the mean within-block difference in rates and its sample standard deviation divided by four. There are 16 independent blocks, each with new donors and a new test family. Each method gets one first attempt per target. Report all methods and geometry groups, including overspeeds and infeasible plans. The one- and four-body contrasts are secondary. No correction for multiple comparisons.

## Training and calibration

Reuse the [060 body generator](scaling_data.py), [continuous measurements](SCALING.md) and [equation fitter](SCALING-FIT.md). For each block with base B, independently generate three donor families at B+1 through B+3. Each supplies 17 histories of 2,400 steps starting at rest, for 51 donor bodies in total. Discard donor target lengths. No previous results or scores are training data. The new family at B supplies a pool of 17 different calibration bodies. No learner receives mass or friction labels. Every learner gets exact lengths.

- Fit one scaling model per donor family. Use the most common denominator harmonic and the median fitted factor among its donors. Recenter their powers at a shared geometric mean. A numerator position must have the same component count in a majority of all donors. Align two-component sums by exponent distance to the first such fit. Take componentwise medians of amplitudes and powers. Every coefficient uses this procedure. The procedure has no list of correct exponents.
- Select calibration bodies from geometry alone. First use the reference, then the largest absolute change in log aspect ratio. Add the pair maximizing the determinant of the centered log-length scatter matrix. Use nested prefixes of 1, 2 and 4. We generate all 17 histories once to share observations across controls. The smaller arms only receive fitted equations for their own prefix.
- For each prefix, estimate the shared denominator from the new fits. Given the stored powers, solve least squares on each coefficient for its new amplitudes. When the smaller singular values fall below 1% of the largest or only one body is available for a sum, fit a common multiplier of the prior amplitudes. Retain only anchors with the modal denominator harmonic. If this harmonic differs from the stored one, use the fresh procedure instead.

| Method | Source of the equation |
|---|---|
| `carry0` | Pooled donor rule evaluated at the target lengths, before calibration |
| `carry1`, `carry2`, `carry4` | Same stored rule calibrated with one, two or four new-family bodies |
| `near1`, `near2`, `near4` | Closest equation in log lengths from the corresponding new-family prefix |
| `fresh2`, `fresh4` | New-family prefix alone. Fit signed powers by regression in log lengths for coefficients with majority sign support. Use the minimum-norm slope with two bodies and set slopes exceeding 12 in absolute value to zero. With one body the constant model is `near1`. |
| `full17` | The 060 scaling fitter trained from scratch on all 17 new-family histories |
| `stale` | Third donor's fitted reference equation reused unchanged on every target |
| `oracle` | Exact acceleration function given to the same optimizer, isolated from all learned policies |

The comparison measures savings in **new-family** calibration. The donor costs remain real. It tests reuse within the simulator's distribution of hidden properties. It does not test transfer to a different physical mechanism, online lifelong learning or recovery of length from motion.

## First attempts and checks

Use the eight targets and order of [060](SCALING.md). Two have similar lengths, two longer, two shorter and two mixed. The last six are outside the training range. Freeze every [plan and feedback law](FREE-PLAN.md) before launching any target. All policies share optimizer initialization and sensor noise. No target probes, target fitting or second attempts. Each target starts hanging still and has 3.2 seconds for swing-up and 2 seconds to hold. Both rods must stay within 0.35 rad from handoff and within 0.08 rad over the last 50 readings. A speed above 25 rad/s in either joint or their sum disqualifies the flight.

Only after launch, compare predicted and true accelerations on 128 new state and command queries per target. Each channel must be within 10% relative RMS error. Report overspeeds on the 68 source histories separately. The exported `memory` and `calibrated` dictionaries can be passed to `carry_transfer.predict` for zero- and two-body inference. The model also records the source order, target lengths and per-target outcomes. The source speed bits follow donors 1 to 3, then the new family, in original source order.

A block uses 16 bookkeeping slots and scores 96 flights across 12 methods. Require exact agreement on 1,033,360 smoke costs, including 10,000 fixture checks. Verify all 116 totals and 104 paired comparisons. Seeds are 16,000,000 + 100 times block index 0 through 15, with donor offsets as above. Smoke and timing bases are 15,999,800 and 15,999,900. Pilot timing and blocks use 15,999,400 through 15,999,600 at stride 100. Development uses 15,000,000 through 15,009,999. Hold all scored families and donors out of development.
