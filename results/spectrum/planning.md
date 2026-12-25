# Giving the planner more time

**The wider search solved 12 of 32 new goals. The first attempt and the new search that connects beginnings to endings each solved 5.** For a new 32-step task in this world, try widening first if you can spend the extra CPU time. Twenty goals still defeated both retries. All three methods correctly forecast every cell of every path they chose.

[Roadmap](../../ROADMAP.md) · [Use it](../../binary/SPECTRUM.md#give-the-model-more-time) · [Protocol](protocol.md) · [Commit before scoring](https://github.com/trapperl/causal-spectrum/commit/b21adc1ad083a90e07842fe284d5d74c54c556dd) · [Decisions](planning.json) · [Timing](planning-cost.json)

## What happened on the original task

The original model learned the same map from eight direct observations and from five with a transferred rule. It forecast its actions correctly, yet 108 of 576 cells were wrong at the end. The [offline trace](trace.json) shows that at move five the state on one known successful route ranked 23rd among 32 choices. The planner kept 16. The score was 21,735 against a cutoff of 21,674 in units of 1/64 bit. No later retained state matched the corresponding state on that route. Other routes may exist.

The [initial decision](demo.json) used 926 exact graph transitions and 12,096 approximate projection updates. The [new retry](connected.json) ranked eight-move beginnings and endings from sampled histories. For its best pair it checked every 16-move middle. It reached the goal exactly with 921,276 cumulative graph transitions. Widening alone still missed by 108 cells. The original 8-, 16- and 24-step successes required no retry and kept their commands. The two earlier worlds still replayed after saving and reloading.

We inspected the generating route **after** the original decision and used this example to design the retry. The planner itself gets no hint about that route. The example is a regression check. [Diagnostic costs](trace-cost.json) and [development decision costs](connected-cost.json) are separate from the comparison.

## A new set of worlds

Each method learned the same map from eight reset boards in each of 32 independent worlds. Each received the same start and final target, with 32 moves to reach it. Both retries kept an exact first answer and otherwise replaced it only for a strict improvement. The simulator executed the chosen commands for scoring. The hidden route used to create a reachable goal was never a planning input.

| Method | Exact goals | Total wrong endpoint cells | Graph transitions | Total CPU seconds | Median seconds | 95th percentile seconds |
|---|---:|---:|---:|---:|---:|---:|
| Keep 16 candidates | 5/32 | 2,496 | 29,632 | 9.81 | 0.278 | 0.533 |
| Retry with 48 candidates | **12/32** | **1,632** | 100,426 | 37.60 | 1.178 | 2.011 |
| Retry with one beginning and ending | 5/32 | 1,806 | 24,878,890 | 29.13 | 0.915 | 1.614 |

Both retries reached five goals, widening alone reached seven more and the new method alone reached none. Both missed twenty. Under the frozen two-sided paired test, the probability of all seven disagreements pointing the same way under an equal chance of either direction is 2/128, or 0.015625. The result favors widening in this comparison. The new method reduced endpoint errors on 21 worlds yet solved no additional goals. Getting closer can hide the difference between a usable plan and a failed one.

### What the cost includes

* Each method had a 2.5-second process CPU allowance per decision. All answers arrived within that allowance. Timings include the first search for both retries. The 95th percentile uses rank 31 of 32. The process ran each first search once, so adding the three CPU totals would count shared work repeatedly.
* Reported time excludes graph compilation, observation and scoring. The comparison used an AMD EPYC 9V74 CPU, Linux, Python 3.12.16 and NumPy 2.3.5 with one thread for numerical libraries. The whole process peaked at 95.1 MiB resident memory. Graph transitions exclude the beam's approximate projections. The new method packs board rows into words, so cost per transition differs substantially.
* The methods used different amounts of computation within a common allowance. This leaves the matched-work requirement open. We tested one board family with fully measured directions. We still need to test uncertain rules, a consumer CPU and a strong transformer under the [comparison contract](../../ROADMAP.md#comparison-contract).

## Replay

Run from the repository root. Standard output contains the deterministic records when run without `--audit`. Timing goes to standard error. The audit compares decisions and work counts, excluding timing. The first run supplies the table above. A second pass reproduced the full decision record. After scoring, we added the convenience method `snapshot.widen(...)`. Its actions, work counts, forecasts and endpoint errors matched the wider control on all 32 worlds and the original case.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s binary -p 'test_spectrum*.py'
python binary/spectrum_demo.py | cmp - results/spectrum/demo.json
python binary/spectrum_trace.py | cmp - results/spectrum/trace.json
python binary/spectrum_check.py --development --audit results/spectrum/connected.json
python binary/spectrum_check.py --audit results/spectrum/planning.json
~~~

## What would move the project forward

Use the width-16 then width-48 search as the control. The model already simulates these worlds accurately. Give it a way to estimate which partial plans can still reach the goal and use that information to spend a limited number of evaluations. A mathematical bound could rule out impossible routes. A learned ranking could prioritize the others. Check any bound against exhaustive short problems before allowing it to discard routes. Keep this set for development and freeze fresh worlds before measuring a gain.
