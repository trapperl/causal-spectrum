# Can the model repair a bad rule from another world?

[Try the replay](../../../binary/SPECTRUM.md#repair-a-borrowed-rule) · [Roadmap](../../../ROADMAP.md#the-next-build-in-order) · [Protocol](protocol.md) · [Policy frozen before fresh scoring](https://github.com/trapperl/causal-spectrum/commit/114c07c7480dff9ea38872ce488e9a4f0eeb530e) · [Original results](original.json) · [Fresh results](fresh.json)

**On 60 fresh worlds, sharing the same 43 extra reset observations increased executed goals from 42 to 45.** The stricter primary measure, a solved goal with every step forecast correctly, went from 31 to 34. The model gained four goals and lost one. Giving each world its own repair allowance reached 46 and kept the earlier wins, using 61 resets.

The recovery method replaces contradicted inferences with measurements. Once a rule fails, a clean second reading cannot establish that all the remaining directions are right. This matters most when several errors are hidden in one import.

## One repair you can replay

In [development world 32640100](example.json) the imported rule agreed with all 144 initially measured vertical directions. Yet it ruled out a goal known to be reachable. The model checked the remaining directions in three batches.

| New reset | New directions measured | New conflicts | Directions still unmeasured |
|---|---:|---:|---:|
| 1 | 144 | 1 | 288 |
| 2 | 144 | 0 | 144 |
| 3 | 144 | 5 | 0 |

On the repaired route the discarded map first predicts two cells incorrectly at step five. It agrees again at step six. By step 32 it has 28 wrong cells. The new forecast matches all 32 boards and reaches the goal. The old forecast accumulates 428 wrong cells across the same moves. This comparison holds the route fixed to isolate the effect of changing the map. The model did not see the simulator's trajectory while planning.

The example saves 810 bytes before and after repair. [Interrupting it](../../../binary/test_spectrum_repair.py) after the first conflict leaves the packet rejected. After a reload, two more readings complete the map. Removing the rejected packet leaves the repaired predictions intact.

## Results at the same observation cost

Each world starts with five or seven reset boards, 324 in each batch of 60. The [original decision](../choice/report.md) can ask once per world and provisionally revise one direction. The pooled policy reallocates the same total number of requests. The local policy lets each requesting world use up to three resets. All three have identical per-world search limits. A plan can reach the goal despite predicting the wrong endpoint. A correct endpoint forecast can also hide intermediate errors.

| Worlds and method | Extra resets | Goals / 60 | Goals predicted exactly at the endpoint | Goals with every step right | No plan | Wrong paths / attempted |
|---|---:|---:|---:|---:|---:|---:|
| Original · [Earlier policy](original-adaptive.json) | 42 | 38 | 30 | 30 | 7 | 13/53 |
| Original · [Pooled repair](original-pooled.json) | 42 | 42 | 34 | 34 | 1 | 14/59 |
| Original · [Local repair](original-local.json) | 62 | 45 | 37 | 37 | 0 | 11/60 |
| Fresh · [Earlier policy](fresh-adaptive.json) | 43 | 42 | 32 | 31 | 7 | 16/53 |
| Fresh · [Pooled repair](fresh-pooled.json) | 43 | 45 | 35 | 34 | 2 | 16/58 |
| Fresh · [Local repair](fresh-local.json) | 61 | 46 | 37 | 36 | 0 | 15/60 |

No predicted hit failed on either batch. No certified path was wrong. A certificate requires enough direct observations to establish every step even if all other signs vary. A correct forecast can rely on a transfer and therefore lack that guarantee.

**The improvement came from worlds with six hidden errors.** Of 12 such worlds, the earlier, pooled and local policies solved 1, 5 and 8 on the original set and 2, 6 and 6 on the fresh set. On fresh single-error cases they solved 10, 9 and 10 respectively. All three methods scored 9/12 with a valid sender, 11/12 with competing senders and 10/12 with no sender on the fresh set.

**The failure on fresh world 67415056 matters.** The model had a contradiction with 115 possible single corrections. It spent the remaining readings on contradictions with fewer possible sites. The shared reset budget ran out before this question, so it abstained. The old policy found the one error, tried a provisional correction and solved it. Local repair completed all readings and solved it with the same commands and a certificate. On the original set neither repair method lost an earlier win.

## What was repaired and what was missed?

There were 24 bad, initially selected rules in each batch. Rejecting one of two rivals is a separate disambiguation task. A replacement requires a measured disagreement with a selected packet and a complete new map. The evaluator checked every replacement against the hidden map and replayed every issued repair forecast from the reloaded book.

| Repair policy | Bad rules directly rejected | Fully replaced | False replacements | Pending questions | Certified goals |
|---|---:|---:|---:|---:|---:|
| Original · Pooled | 6 | 6 | 0 | 12 | 13 |
| Original · Local | 10 | 10 | 0 | 0 | 16 |
| Fresh · Pooled | 7 | 6 | 0 | 13 | 14 |
| Fresh · Local | 9 | 9 | 0 | 0 | 16 |

A pending question can accompany a conditional plan. At the fresh pooled limit, one map had a measured rejection but insufficient evidence to finish. Another 17 faulty imports lacked any directly measured disagreement. A perfect score on completed replacements therefore says little about detection coverage. The fresh pooled player still made 16 incorrect path forecasts. Across all its attempts it had 4,310 wrong cells versus 4,070 for the earlier player. Local repair had 3,320. A reliable way to find less conspicuous faults remains open.

## How the model spends readings

1. Use the [existing test](../../../binary/spectrum_choice.py) to decide whether to ask at all. In particular, a search miss alone cannot disprove a map. A proof using closed regions or impossible final moves requires the caller's promise that the goal is reachable.
2. For a batch, first resolve missing maps, then prioritize contradictions by the number of possible single corrections, then rank other requests by estimated effect per price. This is a heuristic. A short suspect list can refer to an easy repair or to a map with several errors. The model receives no error count.
3. For the first reading on a selected rule, use the targeted placement when fully fresh. Otherwise favor its sites subject to fresh coverage. When a direct disagreement disqualifies the packet, or a contradiction remains, continue to a fully measured map if the allowance permits. Every observation goes through the usual independent reply check. The packet stays in memory with its conflict count. No inferred sign becomes a measurement.
4. Re-evaluate the initial commands on a changed map before spending the retry. If no usable map remains, abstain. The public [single-world and batch APIs](../../../binary/spectrum_repair.py) use the same decisions as the comparison.

**Why three readings suffice.** A reset can read at most 144 directions, so 432 missing directions require at least three. With 18 missing sites in each column, the [placement optimizer](../../../binary/forest130.py) selects six fresh readable sites. Sort each column's remaining twelve sites and take alternating entries. Between successive sites of the same group there is at least one site of the other group, even across the wraparound boundary. Each group therefore has six nonadjacent origins and can be read unambiguously by the [existing decoder](../../../binary/read130.py). The [construction](../../../binary/spectrum_coverage.py) meets the lower bound for these layouts. Irregular partial maps may require repeated readings.

## Cost and scope

| Batch | Method | Target boards | Ranking updates | Decision CPU seconds |
|---|---|---:|---:|---:|
| Original | Earlier | 366 | 866,162 | 100.57 |
| Original | Pooled | 366 | 936,459 | 117.03 |
| Original | Local | 386 | 971,206 | 119.64 |
| Fresh | Earlier | 367 | 846,319 | 157.24 |
| Fresh | Pooled | 367 | 935,406 | 167.01 |
| Fresh | Local | 385 | 949,023 | 168.66 |

The pooled comparison matches the number of target boards and per-world ranking ceilings. It spends more CPU and performs more updates because fewer tasks abstain. Every initial request fixes the retry width at 24 even if that reading goes elsewhere. Other worlds keep width 48. Ranking updates sum the packed and projected counts. Every sender packet separately cost eight earlier boards. The shared budget requires knowing the batch's requests in advance.

[Original timing](original-cpu.json) and [fresh timing](fresh-cpu.json) record process CPU with three workers and one numerical library thread each. These times cover decision, callbacks and planning. They exclude task setup, batch ordering, harness serialization and scoring. Identical computations shared between the two repair arms are charged to both. No target book grew on disk. The maximum size was 957 bytes, excluding temporary planner workspace.

The original 60 worlds informed design. The fresh results used the frozen rules and a new seed range. Assigning one shared budget couples tasks, so these are descriptive differences. We also replayed both saved [transformer comparisons](../duel/report.md). The fresh measured-map score still reads 30/32 for Causal Spectrum and 32/32 for all three transformer runs. No model was retrained for that check.

## Reproduce

Use Python 3.12, NumPy 2.3.5 and Node for the replay control tests. Run these commands from the repository root. To write new scores, omit `--audit` and use a new output directory.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest discover -s binary -p 'test_spectrum*.py'
python binary/spectrum_repair_demo.py | cmp - results/spectrum/repair/example.json
python binary/spectrum_repair_view.py results/spectrum/repair/example.json Rule-Repair.html
python binary/spectrum_repair_check.py original results/spectrum/repair --audit
python binary/spectrum_repair_check.py fresh results/spectrum/repair --audit
python binary/duel.py previous
python binary/duel.py fresh
~~~

The [runner](../../../binary/spectrum_repair_check.py) recomputes the earlier policy and compares its original commands, outcomes, error counts, observations and work to the saved results. The [independent score checks](../../../binary/test_spectrum_repair_check.py) execute every stored route again. The next [milestone 4 test](../../../ROADMAP.md#the-next-build-in-order) is whether two models together can solve a goal neither handles alone when the full cost of teaching and checking is counted.
