# Global measurement study · V2

**The compiler passed both 440-circuit sets and missed 11 promised cases on the separate stress test.** It gave an exact probability for every promised case in the original benchmark and its fresh replication. The previous compiler had decided 114 of 284 on the original set. The new solver uses different operations and a different internal budget. The original results and requirements remain recorded in [V1](../scaling_challenge/README.md).

[Mathematical argument](../global_measurement.md) · [Solver](../global_measurement.py) · [Frozen protocol](protocol.md) · [Scores and timings by size](results.log) · [Width audit](widths.csv)

## Results

Every returned probability matched the independent reference exactly. All 47 abstentions were explicit width limits. There were no CPU limit failures, process errors or wrong labels.

| Set | Inputs | Promised | Correct on promise | Wrong | Abstained on promise | Exact probabilities including gap | Complete pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Original replay | 440 | 284 | 284 | 0 | 0 | 419 | Yes |
| Fresh draw | 440 | 278 | 278 | 0 | 0 | 425 | Yes |
| New nonlinear readout stress | 96 | 94 | 83 | 0 | 11 | 85 | No |
| **Total** | **976** | **656** | **645** | **0** | **11** | **929** | **No** |

The promise is probability at most 1/3 or at least 2/3. The remaining 320 inputs fell inside the excluded interval. The 21 replay abstentions and 15 fresh abstentions all occurred there. The solver received neither the label nor an indication of whether the input was promised. An abstention by itself cannot establish that the probability lies in the gap.

V1 was known during development. The fresh sample shared zero circuit hashes with V1 but used the same generators. The stress sample used a new generator with two data parities controlling a fresh output. All draws were self-administered. The results support specific circuit structures. Pooling these samples does not produce an estimate for arbitrary quantum circuits.

### What changed at 1,000 wires?

Across the two draws the new solver returned all **112 exact probabilities at 1,000 wires**, including all 107 promised instances. The old run decided 23 of its 55 promised instances at that size.

| Track at 1,000 wires | Exact on replay | Exact on fresh draw | Median worker ms, replay / fresh | Largest process peak across draws |
| --- | ---: | ---: | ---: | ---: |
| Graph control | 8/8 | 8/8 | 21.8 / 39.0 | 12.1 MiB |
| Cubic phase | 24/24 | 24/24 | 208.8 / 232.5 | 17.3 MiB |
| Streaming | 24/24 | 24/24 | 328.7 / 300.7 | 24.5 MiB |

The original compiler spent its question budget with at most 14 wires joined on the main parity calculation. The new solver carries the full measurement as a signed operator. In both draws it handled all 320 graph and phase circuits with the commuting method. On the first fresh 1,000-wire phase case, it collected 4,001 controlled flips on a common set of 980 independent translations. The combined quadratic retained three pair terms and took one paired elimination. Its answer was 1/4. No search over the possible assignments of those 980 bits was needed.

The global calculation still reads every gate. The phase programs deliberately contain many cancellations, and their reference uses a related quadratic identity. The streaming programs have a small active register. Every streaming contraction used scopes of at most nine variables. Neither benchmark is a general test of high-width noncommuting dynamics.

## Where the new method stops

| Stress size | Promised | Correct | Abstained |
| ---: | ---: | ---: | ---: |
| 10 | 23 | 23 | 0 |
| 14 | 23 | 22 | 1 |
| 18 | 24 | 21 | 3 |
| 20 | 24 | 17 | 7 |

All 11 promised misses were in the longer random bodies, with four random gates per wire before readout. Each failed the common commutation test and then required a table with more than 16 variables. The second method computes one global signed sum by eliminating overlapping variables. A table on k variables has 2 to the power k entries.

An [after-scoring audit](widths.py) replayed the same elimination order on scopes only, with no table values or new predictions. It matched the first blocked scope and work spent for all 47 abstentions. For the 11 promised cases the largest planned scope ranged from 17 to 24 variables. The median planned work was 2,444,574 joint assignments and the maximum 110,305,118, compared with the 2,000,000 budget. These are full schedule counts assuming no early zero. They are neither measured runtime nor lower bounds on another order or method.

**Research implication.** This result settles the earlier readout failure on these benchmarks. The remaining problem is to control how many variables have to be handled together when gates fail the common-coordinate test. The code can reject the chosen cost before allocating a large table. It does not prove that every promised circuit has an affordable evaluation order. It does not prove P equals BQP.

## Reproduction and scope

The solver and test protocol (source revision `d2a30db0c2`) were frozen before the new seed (source revision `ed425642d5`). All prediction hashes (source revision `4343396410`) were recorded before the new reference calculations. The new solver is standalone apart from the repository gate module. It has no access to the benchmark generators or answer data inside its solve function. It uses no V1 prediction fallback.

| Set | Frozen calls and resource use | Reference probabilities |
| --- | --- | --- |
| Replay | [replay.csv](replay.csv) | [replay_answers.csv](replay_answers.csv) |
| Fresh | [fresh.csv](fresh.csv) | [fresh_answers.csv](fresh_answers.csv) |
| Stress | [mix.csv](mix.csv) | [mix_answers.csv](mix_answers.csv) |

Join the two files on track, n and i. The runner hashes the native gates and designated output. An empty probability indicates an abstention. The replay used V1's exact references. Fresh dense and stress cases used dense integer simulation. Streaming used partial traces at last wire use. Phase and controls used direct parsing of the diagonal layer and the output parity. The [verification script](verify.py) also made 104 dense comparisons to sparse simulation and 72 small reference checks. The [solver checks](../global_measurement_checks.log) separately include 3,100 circuit and 800 algebra comparisons.

The resource limits are 20 CPU seconds soft, 21 hard and 2 GiB address space per isolated process. Counted table entries are joint assignments. Frame commutation comparisons, preprocessing and arithmetic also cost work. Worker elapsed time includes both attempted solver methods where appropriate. It excludes generating the circuit and scoring it. The cohorts ran concurrently. Short calls can have zero recorded CPU time. The solver does not preload the numerical packages V1 used, so raw memory readings are not directly comparable.

Use Linux with Python 3.12, NumPy and SciPy for scoring. From this directory run the following with assertions enabled.

    sha256sum -c predictions.sha256
    python reproduce.py
    python verify.py
    python widths.py
    python ../global_measurement_checks.py

The [rerun](rerun.log) used the GitHub gate file and reproduced all 976 deterministic records in isolation, excluding timing and peak memory. The runner verifies the gate file after normalizing only trailing newlines. Prediction CSVs are never overwritten. The verifier and structural audit regenerate their own output tables.
