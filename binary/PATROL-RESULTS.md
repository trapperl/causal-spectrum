# Glider patrol · 014–018

[Design and math](PATROL.md) · [Offline replay](patrol-lab.html) · [Rebuild and verify](record_patrol.py) · [Reviewed source](https://github.com/trapperl/causal-spectrum/commit/0056c069b75333095ac8aa23f6478eed0c4dc9de) · [Results commit](https://github.com/trapperl/causal-spectrum/commit/87539401f278d69088eec35afddade6d5f4c34bd)

**Learn while flying when changes are unfamiliar. Check memory when conditions repeat.** In the two repeated-regime tests the memory pilot earned about four more percentage points of time near the target than the passive learner. The passive learner led in the other three tests.

## Which controller kept the glider on target?

Each entry is the percentage of all 128 steps within one pixel of the current target in the 384 changing worlds per study. This includes every investigative move. A larger number is better. Six controllers encountered matched initial conditions, target pictures, sensor noise and event schedules. The last column compares memory against passive with one paired block standard error, in percentage points.

| Study and report | Frozen | Scheduled | 16 probes | Learn while flying | Adaptive probes | Adaptive with memory | Memory gain over passive |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [014 · Surprise](../results/014-autonomous-patrol/report.md) | 30.41% | 15.09% | 37.03% | **59.48%** | 41.61% | 49.56% | −9.92 ± 0.33 |
| [015 · Rapid change](../results/015-probe-cost/report.md) | 12.76% | 8.68% | 14.34% | **33.98%** | 15.57% | 15.57% | −18.41 ± 0.51 |
| [016 · Returning worlds](../results/016-regime-memory/report.md) | 17.26% | 10.65% | 13.18% | 34.15% | 22.39% | **38.17%** | +4.02 ± 0.38 |
| [017 · Near matches](../results/017-false-recall/report.md) | 16.52% | 7.60% | 11.81% | **30.78%** | 17.89% | 17.92% | −12.86 ± 0.45 |
| [018 · Visual changes](../results/018-visual-patrol/report.md) | 16.87% | 9.99% | 12.44% | 29.69% | 19.79% | **33.71%** | +4.02 ± 0.64 |

The 013 benchmark began scoring a fresh flight after investigation. The present trials count the entire flight, including travel to four new goals and all time spent probing. Absolute occupancy is therefore a different measure.

## What the five tests showed

1. **014 passed its trigger test.** Adaptive investigation beat both the fixed schedule and frozen motion. Only one of 128 stable worlds raised an alarm. But learning from ordinary flight was more effective at holding the target.
2. **015 had a split result.** Stopping early reclaimed 9.98 percentage points of commands compared with spending all sixteen, and added 1.23 points of occupancy. Dedicated probes failed the comparison with learning while flying. Adaptive was better at predicting its own next move, 70.98% versus 63.19% within a quarter pixel, yet it spent 53.26% of its commands on probes.
3. **016 passed the recall test.** The pilot retrieved the right motion model in 1,099 of 1,152 return windows. In 379 of 384 changing worlds it correctly reused a learned non-original model at least once. Over the three return windows memory added 19.97 points of occupancy compared with the adaptive pilot that refits from its current model without retrieving a saved one.
4. **017 passed the near-match test.** Motor settings returned but the inertia and current were different. One of 1,152 deceptive windows contained a mistaken recall. Memory and adaptive control without retrieval performed almost identically. The 016 positive control rules out a memory policy that simply refuses to retrieve anything.
5. **018 passed the visual stress test.** With camera changes, altered brightness and width, and eight missing glider images, memory made a correct retrieval in 1,051 of 1,152 return windows. It tracked 82.91% of hidden frames within one pixel and improved occupancy by 13.92 points over the adaptive controller without memory.

The evaluator tags memories by the regime at completion of each fit. A window can contain both correct and incorrect recalls. Forecasts are on each controller's own path. The absolute thresholds and paired comparisons are screening tests without a multiplicity correction. The world is synthetic, the possible dynamics are engineered and the rules controlling alarms and retrieval were hand-designed. These experiments do not demonstrate an agent that invents new physical laws or learns its own probe policy.

## Verification and cost

Claude Code ran the five jobs serially under the 4090 lock. All 35 shared tests passed including CUDA. Each job checked 1,922,500 planning costs against NumPy. All 9,612,500 agreed exactly. A second CPU environment independently regenerated all 80 blocks, matching the 8,400 score counts and denominators, 360 paired comparisons, fixture digests and all five saved models exactly.

| Study | Seconds from smoke through completion | Model for the first changing world |
| --- | ---: | --- |
| 014 | 23.87 | [014 model](../results/014-autonomous-patrol/model.json) |
| 015 | 25.65 | [015 model](../results/015-probe-cost/model.json) |
| 016 | 24.38 | [016 model](../results/016-regime-memory/model.json) |
| 017 | 25.03 | [017 model](../results/017-false-recall/model.json) |
| 018 | 52.22 | [018 model](../results/018-visual-patrol/model.json) |

The five recorded durations total 151.15 seconds, excluding queueing, review, shared tests, publication and independent replay. Full blocks took 124.72 seconds, including 14.29 seconds for initial fitting and 32.29 seconds for CUDA planning and transfers. Vision, motion fitting, investigation and recall ran on CPU. Peak CUDA reservation was 26 MiB. Each study involved 512 independently fitted worlds, for a total of 2,560 worlds and 15,360 controller flights.

## Reproduce

From the repository root use a fresh output path. The first command validates the five published summaries and rebuilds the first changing world from each first block on CPU. The dashboard contains all six controllers, four targets, 128 commands and 16-block summary rates for each study. The second command checks its timeline and playback controls. To verify all scores beyond the displayed examples, use the verifier on all 16 blocks of each study.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python binary/record_patrol.py --out runs/patrol.html
python -m unittest discover -s binary -p 'test_replay_patrol.py' -v
for result in results/014-autonomous-patrol results/015-probe-cost results/016-regime-memory results/017-false-recall results/018-visual-patrol
do
    python binary/patrol_verify.py --summary "$result/summary.json" --indices $(seq 0 15) || exit 1
done
~~~

## Next test

Start with the strongest low-cost policy, learning from goal-directed actions. Add an opportunity to retrieve a stored model whenever ordinary motion supplies adequate evidence. Reserve a dedicated probe for disagreements that would change the next action. Compare the resulting policy with both passive learning and the existing memory pilot under one shared clock. None of these five experiments tested that combination.
