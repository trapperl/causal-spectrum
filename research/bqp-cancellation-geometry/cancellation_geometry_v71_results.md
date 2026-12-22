# Empirical coverage of one deterministic decision routine

The target was a correct answer on every promised input under a four-second deadline. The revised solver reached 46/46 on the original panel and 41/47 on the independently frozen panel. It returned no wrong decisions. Six fresh promised inputs timed out. A later single-amplitude probe recovered three of those six with a fresh budget.

| Test | Total circuits | Correct YES | Correct NO | Missed promised | Classified inside the promise gap |
|---|---:|---:|---:|---:|---:|
| Original solver, original panel | 96 | 11/24 | 12/22 | 23 | 35/50 |
| Revised solver, original panel replay | 96 | 24/24 | 22/22 | 0 | 49/50 |
| Revised solver, fresh confirmation | 72 | 19/20 | 22/27 | 6 | 25/25 |

An input is promised when the acceptance probability is at most 1/3 or at least 2/3. Independent integer-amplitude simulation supplied ground truth for every row after the solver call, with an additional implementation cross-check at 6 and 10 data wires. The reported intervals contained the truth in every row. An unresolved or timed-out row can carry the trivial interval [0,1]. The median solver call, including process startup, took 0.149 seconds for the baseline, 0.033 seconds for the replay and 0.050 seconds for confirmation. These timings are machine-specific.

## What changed

The baseline connected the existing symbolic, temporal, Pauli, signed-search and structural routes. On the original panel it left 21 promised inputs unresolved and timed out on two. First answers for promised inputs came from temporal contraction (11), Pauli quotient (10) and signed search (2). That leaves 12 first answers outside temporal contraction. Disabling a route could change subsequent outcomes.

The revision estimates the number of binary table entries for three ways to contract the output observable. It keeps both the original gate order and a reduced representation, which can be evaluated in either gate order or a greedy elimination order. The program evaluates the cheapest eligible plan with integer array operations, factors out shared powers of two, and widens arithmetic when necessary. The caps were 19 variables per table and 130 million cumulative table entries. The baseline remains a fallback. The solver receives only the gates, output wire and basis input. The full statevector is reserved for the independent checker. The algorithm can require exponential work.

## What the holdout established

The original panel had 48 direct measurements, all inside the promise gap. All 46 promised decisions therefore concerned a clean AND flag. Confirmation added a readout on an existing data wire after a random computation, a local perturbation and reversal. Each readout and width had six unfiltered circuits.

| Confirmation readout | Correct promised | In the gap | Unanswered |
|---|---:|---:|---:|
| Direct data wire | 0/0 | 24 | 0 |
| AND flag | 23/23 | 1 | 0 |
| Data wire after perturbed reversal | 18/24 | 0 | 6 |

All six misses occurred at 18 data wires plus one ancillary wire. Every exact plan for each miss exceeded at least one structural cap, and the fallback ran out of time. For five, even the cheapest plan exceeded 130 million entries. For the sixth a reduced plan needed about 81 million entries but required a 24-variable table. Simply raising the deadline leaves those plan limits in place.

A separate forecast used eight fresh circuits per width, with four direct readouts and four clean flags. The eligible counts were 8/8 at 18 data wires, 3/8 at 22, 2/8 at 26 and 3/8 at 30. These are feasibility estimates for the three contraction plans. No reference labels or decisions were collected for this scaling check.

## A decision-only follow-up

For any circuit, if a single basis outcome has mass greater than 1/3, then under the promise the answer must agree with its output bit. All the outcomes with that bit have at least as much mass. A deterministic first candidate is the input bit string propagated through the trailing reversible gates. Its probability is one squared return amplitude for the prefix ending before that suffix.

On the six known misses, a separate four-second call to this probe certified three NO decisions, in 1.19 to 1.32 seconds each, and declined three inputs. The three certified upper bounds on acceptance were 0.238, 0.232 and 0.169 (rounded upward). A separate 200-circuit small random check verified interval containment. This is a targeted diagnostic after looking at the failures. The frozen confirmation result remains 41/47. The existing project already used basis-mass bounds for particular reflections. This probe accepts an arbitrary gate list and uses the contraction planner for one amplitude.

The next experiment is to seek a lower bound on the total mass of several disjoint outcomes with the same output bit. The acceptance test can stop as soon as the lower bound crosses 1/3. An integrated solver should share a single deadline across both routes and be frozen before another independent test that includes direct measurements with nontrivial promised probabilities.

## Reproduction

Run these commands in the research directory with Python and NumPy.

```sh
OPENBLAS_NUM_THREADS=1 python cancellation_geometry_v70_checks.py
OPENBLAS_NUM_THREADS=1 python cancellation_geometry_v71_checks.py
OPENBLAS_NUM_THREADS=1 python cancellation_geometry_v71_checks.py --replay
OPENBLAS_NUM_THREADS=1 python cancellation_geometry_v71_forecast.py
OPENBLAS_NUM_THREADS=1 python cancellation_geometry_v71_forecast.py --diagnose
OPENBLAS_NUM_THREADS=1 python cancellation_geometry_v71_witness.py
echo '{"gates":[["H",0],["CX",0,1]],"output":1}' | python cancellation_geometry_v71.py
```

The Python CLI applies structural limits. The benchmark harness supplies the overall wall-clock deadline. Diagnosis and witness replay use the checked-in confirmation rows.

- [Baseline protocol](cancellation_geometry_v70_protocol.md) and freeze commit (source revision `a9001e53af`)
- [Revised protocol](cancellation_geometry_v71_protocol.md), freeze commit (source revision `17b53221bf`) and [decision routine](cancellation_geometry_v71.py)
- [Original rows](cancellation_geometry_v70_results.jsonl), [replay](cancellation_geometry_v71_replay.jsonl) and [fresh confirmation](cancellation_geometry_v71_confirmation.jsonl)
- [Forecasts for the six misses](cancellation_geometry_v71_misses.jsonl), [wider forecasts](cancellation_geometry_v71_forecast.jsonl) and [decision-only probe](cancellation_geometry_v71_witness.jsonl)
