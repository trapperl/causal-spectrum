# 013 · Where active probing helped

[Study design](DIAGNOSIS.md) · [Run report](../results/013-diagnosis/report.md) · [Summary](../results/013-diagnosis/summary.json) · [Replay](diagnosis-lab.html)

## Watch one diagnosis unfold

Open the saved HTML in a browser. It contains the first world of the first block. The inputs are continuous-valued images during the experiment. The player shows the same frames rounded to eight bits after evaluation. The gold map and answer column belong to the evaluator.

- **Watch** shows a simultaneous change on press 10. The camera turns and shifts, the second motor pair reverses, and both inertia and current change. The light keeps its original appearance. The pilot raises an alarm on that press.
- **Probe** shows a disagreement between competing explanations. In the active run, compare probes 2 and 3. The model initially drops the current from the list and then restores it. The rival is the lowest-scoring alternative that disagrees on at least one of the five displayed flags.
- **Fly** starts at a fresh position. At step 32 the active pilot is 0.25 pixels from the target. The frozen controller is 21.03 pixels away. All three probe strategies stayed within one pixel over the last eight steps in this particular trial.

The watch, probe and flight phases do different jobs. In particular, the scheduler grants all three pilots 16 probes even if they never report an alarm. This test does not determine when an agent should interrupt its own task to investigate.

## Same label, different prediction

A balanced sequence identified the exact five-flag set in 2,022 of 2,048 worlds. Active probes identified it in 1,996. But a correct label still leaves a continuous estimation problem. Identifying that a current changed does not specify its strength and direction across the map.

Across the eight-step forecasts, active probes produced **1,961 additional hits** within one pixel compared with the balanced sequence. The net difference in the changed-current subset was 1,958 hits. The other half of the benchmark contributed just three.

| Current regime | Active | Balanced | Random | Active minus balanced, points ± one paired SE |
| --- | ---: | ---: | ---: | ---: |
| Changed | 6,037 / 8,192 | 4,079 / 8,192 | 3,979 / 8,192 | +23.90 ± 1.08 |
| Unchanged | 8,185 / 8,192 | 8,182 / 8,192 | 8,168 / 8,192 | +0.04 ± 0.08 |

This split is a follow-up analysis. The unchanged subset includes both a persistent current and no current. Other faults can still occur in either subset. The small difference on the second row is inconclusive under the original screening rule. The comparison does not isolate which aspect of the chosen trajectories made them informative.

To reproduce the split, read the count columns named `forecast8` and `flow8` in the published summary. Subtract the latter from the former separately within each block and arm. Compute the paired difference within each of the 32 blocks before estimating the standard error. The held-out trajectories from a given world are dependent.

~~~python
import json
import numpy as np

with open('results/013-diagnosis/summary.json') as f:
    s = json.load(f)

def panels(group, method):
    i = s['score_columns'].index(group + '/' + method)
    return np.array([s[k] for k in ('block_scores', 'block_denominators')])[:, :, i]

for changed in (True, False):
    rates = {}
    for method in ('active', 'balanced', 'random'):
        part = panels('flow8', method)
        hits, total = part if changed else panels('forecast8', method) - part
        rates[method] = hits / total
        print(changed, method, hits.sum(), total.sum())
    delta = 100 * (rates['active'] - rates['balanced'])
    print(delta.mean(), delta.std(ddof=1) / np.sqrt(len(delta)))
~~~

## Independent replay

A separate CPU run with Python 3.12.16 and NumPy 2.3.5 regenerated all 32 blocks using the reviewed study code. All 4,320 score counts, their denominators, fixture digests and all 94 paired statistics agreed with the [4090 return](../results/013-diagnosis/summary.json). The first model retrained with zero maximum absolute weight difference. Loading the published parameters into the standalone controller reproduced all 32 commands and matched each position estimate to within 0.00001 pixel in the first goal trial.

## Rebuild the replay

Use a fresh output path. The [recorder](record_diagnosis.py) checks the chosen block against the published reference before writing the player. Each HTML file uses the first world of the requested block. The aggregate table summarizes the full study.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python binary/record_diagnosis.py --block 0 --out runs/diagnosis.html
python -m unittest discover -s binary -p 'test_replay_diagnosis.py' -v
python binary/diagnose_verify.py --summary results/013-diagnosis/summary.json --indices $(seq 0 31)
~~~

## Next question

Can a pilot spend probes only when they pay for themselves? Compare a fixed balanced start, a controller that chooses the next measurement or stops based on uncertainty, and a full 16-step investigation. Give all policies one shared clock and charge every probe against the time available to reach the goal. Randomize the timing of repeated interventions. Check whether a policy that predicts better also completes the mission sooner.
