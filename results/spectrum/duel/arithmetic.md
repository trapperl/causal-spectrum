# Does fixed-point arithmetic change the plan?

**It changed one of four first plans. All four final command sequences matched.** The higher-precision version sometimes kept different candidates and still found the same final solution after the retry. This is a development check of the frozen Causal Spectrum planner. It uses no contest worlds and contributes no timing or tuning data.

[Audit program](../../../binary/spectrum_precision.py) · [Tests](../../../binary/test_spectrum_precision.py) · [First search](../../../binary/spectrum_plan.py) · [Retry](../../../binary/spectrum_guided.py)

## What changed

For each 32-step goal, both versions saw the same start, target and map recovered from eight reset replies. First we rescored the integer run's exact candidate sets. Then we reran the whole planner, letting the higher-precision scores change which branches survived. Distances count misplaced cells. Pairs give the integer result first.

| Development seed | Top 16 membership changed | Best prefix changed | Largest occupancy gap | Top 48 membership changed before history | First distance | Final distance |
|---|---:|---:|---:|---:|---:|---:|
| 32640100 | 5/27 | 1/27 | 0.002810 | 6/13 | 110 / 110 | 0 / 0 |
| 32640101 | 9/27 | 0/27 | 0.008706 | No retry | 0 / 0 | 0 / 0 |
| 32640102 | 7/27 | 5/27 | 0.003959 | 3/14 | 112 / 120 | 0 / 0 |
| 32640103 | 3/27 | 0/27 | 0.009043 | 2/14 | 10 / 10 | 0 / 0 |

The first search kept different sets in 24 of 108 rankings. Its top choice changed six times. The retry's immediate scores, before adding the inherited penalty, would retain different sets in 11 of 41 rankings. These local comparisons illustrate arithmetic sensitivity. Only the separate full runs measure the final effect. On 32640102 the two initial plans differed and the integer version finished eight cells closer. Four familiar cases cannot establish a general accuracy advantage or equivalence.

## What the reference checks

* **Tables.** All 4,097 log costs agree with 60-digit decimal logarithms rounded up in units of 1/64 bit, with exact powers of two handled directly. All 65 smoothed lookup entries agree after probability quantization. The frozen prediction graph agrees with independent execution on every binary assignment to five occupancies and five arrow signs along each axis, 2,048 local cases in total. A cell can only depend on neighbors at most two sites away in one step.
* **Observation and prediction.** All 4,608 measured signs matched the simulator. One 32-step batch per map tested all 64 packed lanes against ordinary simulator execution, including nearest-endpoint selection. The independent simulator also replayed every first and final plan from both versions. All predicted frames matched the executed frames.
* **Ranking.** The reference uses binary64 occupancy, scatter sums of unrounded flow and logarithms with the same probability floor of 1/4,096. Ending rankings use fixed commands after the unknown middle. For packed scores it counts unpacked bits, uses the unquantized half-count probabilities and keeps fractional spatial penalties. Scaling scores by 2³⁰ before the inherited integer floor retains 30 fractional bits there. This is a numerical reference for the same heuristic. It still approximates occupancy correlations and uses sampled continuations.

## Integer ranges on these boards

| Operation | Bound and representation |
|---|---|
| Observation and graph update | Boolean sign masks for 1,152 links. At most two incoming proposals per cell. Four base-three digits give a graph index at most 80 in an unsigned byte. |
| Tables | The largest power in the integer log construction is 4,096⁶⁴ = 2⁷⁶⁸, evaluated as an unbounded Python integer. Local inverse tables use Python integers with up to 16,384 truth assignments per chain column. |
| Flow | Each probability is in [0, 4,096]. The largest product before shifting is 2³⁶ in signed 64 bits. For two possible senders with occupancies a and b, the chance of a unique proposal is a(1−b) + b(1−a) ≤ 1. Incoming mass is bounded by vacancy and outgoing mass by occupancy. Rounding transfers down preserves both bounds and conserves total mass. |
| Parallel simulation | Each unsigned 64-bit lane mask represents independent Boolean paths. Unsigned negation of a board bit deliberately broadcasts zero or all ones. Mask counts are at most 64. Closure counts and endpoint distances are at most 576 in signed or unsigned 16 bits. |
| Ranking | The board log sum is at most 576 × 768. Absolute residuals before and after the two smoothing passes are bounded by 2¹², 2¹⁵ and 2¹⁸. The spatial numerator is at most 576 × (32 × 2³⁰ + 2³⁶), below 2⁴⁶. After shifting, the combined score is at most 552,960. Inheriting at most 5/8 of the previous spread bounds the accumulated score by 1,474,560 and its multiplication by five by 7,372,800. These operations use signed 64 bits. |

These bounds cover the board planner's numerical operations on this task. They exclude historical training, data generation, the competing neural network, timing, reporting and the higher-precision reference. The fixed sampling design uses NumPy's permutation routine.

## Reproduce

Run from the repository root in a separate process. The audit temporarily substitutes reference operations and restores the frozen implementation on exit.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python binary/spectrum_precision.py
python -m unittest discover -s binary -p 'test_spectrum_precision.py'
~~~
