# 068–069 · What a short history buys the world model

[Design](HORIZON.md) · [Eight steps](../results/068-compact-rules/report.md) · [32 steps](../results/069-long-rollout/report.md) · [Independent checks](horizon-results/review.json) · [Timing samples](../results/068-compact-rules/cost.json)

**Keep the history when using 32 levels per reading.** Our proposed replacement, one snapshot with 32 levels, missed the main target in each study. Four snapshots with 32 levels gave the best observed whole-path results among the four rules. The more detailed model was a comparison in both studies. A fresh test should name it as the primary model in advance.

Each body starts with the same recorded motion for two different motor plans. Every 80 ms the rule predicts both angles and rates from its own history and one command. Only predictions enter the next history. The simulator supplies the starting readings, then waits until all free forecasts are saved before it produces either future. The separate refreshed diagnostic is excluded from the tables below.

## How often did both predicted futures stay close?

A body passes a whole path if each joint is within 100 mrad (about 5.73 degrees) of its measured angle for both plans at every step. The 068 and 069 columns use independent bodies, training sets and plans. The time columns within 069 all use the same 256 bodies.

| Snapshots × levels | Learned bytes | 068 through step 8 of 8, /1,024 | 069 through step 8, /256 | Through 16 | Through 24 | Through 32 | At 32 alone |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 × 32, primary | 1,536 | 526 | 133 | 35 | 8 | 3 | 48 |
| 1 × 8 | 384 | 621 | 148 | 70 | 34 | 16 | 132 |
| 4 × 8, the 067 rule | 1,488 | 590 | 140 | 64 | 24 | 10 | 116 |
| 4 × 32 | 6,096 | 690 | 165 | 87 | 51 | 27 | 140 |

In 068 the primary rule averaged 48.67 mrad of absolute angle error over steps 5–8. Its excess error was 7.34 ± 0.59 mrad against the 067 rule and 9.81 ± 0.56 against four snapshots with 32 levels. Both missed the planned 5 mrad closeness test. At 32 levels history helped. At eight levels the difference was inconclusive.

In 069 the primary rule averaged 96.02 mrad over steps 25–32. It met the mean error target but passed the last step on only 48 of 256 bodies, below the required 128. Its final response to the change in commands was less accurate at both joints than search with a shared motor response. Even the best of the four rules lost 113 of its 140 final successes when we required accuracy all the way through 2.56 seconds.

Giving the primary rule fresh measurements after every step reduced its late error to 19.53 mrad. That diagnostic gives the rule an easier job. Drift is worth addressing before extending a public demonstration to longer intervals.

## Could a single answer have passed both plans?

An additional check after scoring extends the [common-answer bound](ROLLOUT.md#when-would-forgetting-the-push-force-an-error) to the entire trajectory. A predictor unaware of the commands might use the same forecast for both futures. Whenever the measured angles for one joint differ by more than 200 mrad, the two permitted intervals do not overlap. Even a judge who knows both futures cannot choose a single angle within 100 mrad of each. Check this at every joint and every time.

| Study | Bodies | Most whole paths possible with a shared answer | Whole paths passed by the 4 × 8 rule | Of those passes, how many required different answers? |
|---|---:|---:|---:|---:|
| [067](RULES-RESULTS.md), 8 steps | 1,024 | 21 | 579 | 567 |
| 068, 8 steps | 1,024 | 24 | 590 | 577 |
| 069, 32 steps | 256 | 0 | 10 | 10 |

This establishes that a single motion extrapolation cannot explain the successes. A hand-coded action-aware predictor could also give different answers, so the evidence for learned dynamics depends on checking the forecasting code and what it received. In these studies [forecast](horizon_control.py) has no test body parameters or test outcomes. The learned [step](rule_memory.py) adds sensor-table corrections and a command offset to the latest state. The model never chooses a command. Simulation, control and real hardware are separate questions.

Recount the shared-answer ceiling and the 4 × 8 passes directly from the saved measurements and predictions. This needs only standard Python from the repository root.

~~~python
import base64
import json
from pathlib import Path
import struct

for directory, steps in [('067-integer-rules', 8), ('068-compact-rules', 8),
                         ('069-long-rollout', 32)]:
    records = json.loads((Path('results') / directory / 'evidence.json').read_text())
    pair = struct.Struct(f'<{4 * steps}h')
    possible = passed = separate = 0
    for block in records['blocks']:
        actual = pair.iter_unpack(base64.b64decode(block['observed']))
        predicted = pair.iter_unpack(base64.b64decode(block['predictions']['rules']))
        for y, p in zip(actual, predicted, strict=True):
            half = 2 * steps
            shared = all(abs(a-b) <= 200 for a, b in zip(y[:half], y[half:]))
            both = all(abs(a-b) <= 100 for a, b in zip(y, p))
            possible += shared
            passed += both
            separate += both and not shared
    print(directory, possible, passed, separate)
~~~

## When does the extra training pay for itself?

Storing examples for later search was quick. Fitting the 067 rule revisits all 4,096 examples during eight sweeps through 16 tables. That makes 524,288 visits for sensor corrections alone. Once fitted, the rule discards the examples and does 16 table lookups plus a motor lookup per step.

| CPU median over seven trials, ms | Fit | One 8-step plan | 16 plans together |
|---|---:|---:|---:|
| Packed search | 1.067 | 1.943 | 18.791 |
| 4 × 8 | 25.385 | 0.112 | 0.214 |
| 4 × 32 | 27.407 | 0.114 | 0.255 |
| 1 × 8 | 7.248 | 0.107 | 0.143 |
| 1 × 32 | 8.747 | 0.123 | 0.236 |

For the 4 × 8 rule, the extra fitting time would be recovered after about 14 single-plan calls or two batches of 16 on this CPU. These numbers compare two implementations on one thread. They say nothing about energy use or speed against a neural network.

## Verification

Both studies ran on the same pinned code at `f5e62e5`. We checked the [published records](https://github.com/trapperl/causal-spectrum/commit/b396373c3610f863b55d61eec2e76c5efc925bb8) against all 16 blocks per study, with 48 totals and 42 paired rate comparisons apiece. The raw evidence reproduced the error tables, contrasts and common-answer bound. Independent CPU replays of 068 block 12 and 069 block 4 matched all 48 counts per block, starting readings, plans, observed angles, prediction bytes and the primary rule's full-state digest. The [standalone replay](horizon_replay.py) recovered the 128 and 32 exported paths for block zero. We also recomputed all 15 CPU timing medians.

Each ± value is one paired standard error over 16 blocks. The planned comparisons use a two-standard-error threshold without adjustment for multiple tests. The whole-path shared-answer ceiling is an additional deterministic check. All results concern simulation in the original body ranges with two motor settings.
