# 024 · Discovering and reusing a glider's response

**A library built from earlier observations made the biggest difference in the first two experiments.** On exactly the same camera measurements, the learner with formulas got 39,974 of 49,152 strict forecasts right (81.33%). The refit without the library got 25,539 (51.96%). The gain was positive in every independent block. By four experiments even a learner starting from scratch was above 99.8% on the easier test.

[Design and decisions](SCIENTIST.md) · [Full RTX 4090 report](../results/024-autonomous-scientist/report.md) · [Saved example](../results/024-autonomous-scientist/model.json) · [Offline replay](scientist-lab.html)

The strict early measure pools forecasts after one and two probes on 384 targets with single or combined source responses. A probe is four commands. Each estimate is scored on 64 unseen sequences with a tolerance of 0.025 pixel. The easier test allows 0.10 pixel. Source learning itself used seven experiments in each of 32 source worlds per block.

## Watch the experiment

Open the replay from a local checkout and press Play. The two colored variations show one direction of uncertainty around the committee mean. The initial fit is the current winning explanation. The actual planner uses all five directions to choose a four-press experiment. After the fourth observation the curve and the selected equation update. The hidden response is an evaluator overlay. No evaluation scores are fed back into training.

In the first block the scientist learned two corrections from separate sets of 16 source worlds. It gave them the following forms, rounded for display.

$$
G_1(z)=z(1-z^2)(5.4770-21.8164z^2+19.3401z^4-5.0711z^6)
$$

$$
G_2(z)=\frac{3.8891 z(1-z^2)}{1+2z^2}
$$

In **world 09**, a new combination, the model selected both corrections after four commands. After the second experiment it estimated

$$
h(z)=z+0.2255G_1(z)+0.2853G_2(z).
$$

Its held-out score rose from 60 to 64 hits out of 64. The displayed weights are recovered by projecting the fitted response onto the selected basis, with a check that this reconstructs every grid value. The hidden response plays no part in that calculation.

In **world 27**, an unfamiliar force, the pilot chose a flexible curve fitted from new observations. Its score rose from 47 to 64 of 64. **World 28** illustrates an ambiguity. Selection switched briefly from the two stored operators to a smooth fit and back, while all four scores stayed perfect. Accurate short forecasts alone do not establish a unique explanation.

## What passed and what remains open

The six predeclared decisions used the 16 independent blocks as sampling units. Uncertainties below are one paired standard error in percentage points.

| Decision | Result |
|---|---|
| Reuse | Both response shapes covered in 16/16 blocks. The strict early gain was 27.61 ± 1.64 over independent cold learning and 29.37 ± 1.64 over the identical-data refit. |
| Experiment design | Strict early gains of 10.51 ± 1.38 over random, 4.40 ± 1.47 over maximizing total disagreement and 3.00 ± 0.86 over a strong fixed schedule. The disagreement strategy did better on the strict mixture subset after two probes. |
| Combination | The pilot selected two operators in 127/128 mixtures. Strict accuracy after two probes was 77.86% versus 50.99% starting cold. |
| Rejection | The pilot declined the library on 64/64 unfamiliar cases. It selected linear motion on 63/64 linear controls. |
| Compression | Unresolved. Compact equations scored 81.33% versus 82.64% with raw curves. The lower margin was −3.47 points, outside the required −3.00. |
| Control | The pilot reached 4,036/4,096 goals (98.54%), versus 97.05% cold and 93.60% random. The fixed schedule reached 98.63%, an inconclusive difference. |

The system autonomously selected and reused two operations per block, each with two to five fitted values versus 33 samples in a raw table. The search space, known input filter, odd symmetry, calibration, additive composition and resettable one-dimensional apparatus were supplied by people. This demonstrates bounded discovery of useful functions. It cannot establish novelty to mathematics or general-purpose scientific reasoning.

## Extra check on continuous inputs

[CPU code](continuous_scientist.py) · [All 16 block counts](scientist-results/continuous.json)

This follow-up was designed after the primary results. It uses the same worlds and repeats the same first two probes. After fitting, it draws 64 fresh sequences of 16 real-valued pushes uniformly from −1 to 1 per target. The original experiments allowed just five push values. This changes the input alphabet and extends the horizon within the original signal range. It does not test a new simulator.

Use the fitted formula directly where a learned operation won. For other fits interpolate the response table. Compare with interpolation of the very same active fit, a cold learner and the uncompressed prototype learner. On the 384 related targets each entry uses 24,576 forecasts.

| Test | Learned formula | Same fit interpolated | Cold | Raw library |
|---|---:|---:|---:|---:|
| Four presses, 0.025 pixel | 84.36% | 84.06% | 54.43% | 85.91% |
| Sixteen presses, 0.10 pixel | 96.42% | 96.35% | 80.05% | 96.51% |

The two rows have different tolerances. The gain over cold learning persisted. Evaluating the formula between grid points made little difference compared with interpolating the same fitted curve. A promising next test would have the learner decide whether each correction should be stored as a compact equation, a table or both, charging for the memory it uses.

## Verification

The RTX 4090 run took 5.63 seconds from smoke to completion. The 16 scoring blocks took 2.35 seconds, including 0.98 seconds of CPU fitting and image measurement and 0.39 seconds of CUDA planning. All 30 tests passed on the 4090 machine. Smoke matched 355,000 CPU and CUDA integer scores. An independent CPU environment reproduced every one of the 2,016 score counts, all denominators, fixture digests, 101 paired summaries and the saved model exactly.

From the repository root, rebuild the 32-world replay and check all 16 blocks. The last command reproduces the separate continuous-command analysis.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m unittest discover -s binary -p 'test_*scientist*.py' -v
python binary/record_scientist.py --all --out runs/verified-024.html
python binary/continuous_scientist.py
~~~
