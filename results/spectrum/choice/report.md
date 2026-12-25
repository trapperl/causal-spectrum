# When is another observation worth more than a wider search?

**The adaptive policy reached 38 of 60 goals, ten more than a fixed reading.** Always requesting a targeted reading also reached 38. The adaptive policy spent 42 extra observations instead of 60, but its forecasts were less reliable. On the 36 worlds where one plausible map was available from the start, the adaptive, always-targeted and search-only policies each reached 19 goals. The hard choice between evidence and computation remains open.

[Public interface](../../../binary/SPECTRUM.md#choose-between-a-reading-and-more-search) · [Frozen protocol](protocol.md) · [Commit before scoring](https://github.com/trapperl/causal-spectrum/commit/803e5763c8cfcc036a0a53615878f34d89309662) · [Summary](summary.json) · [Paired decisions](review.json) · [CPU measurements](timing.json)

## One decision, with and without a faulty rule

In development world 32640100, a quick plan missed by 110 cells. One more reset covered an estimated 2.87 cells of endpoint sensitivity, below the price of three. The model searched longer and solved the goal. We then reversed one direction in the packet, leaving every direct observation, the start and the target unchanged. This time the proposed map ruled out every possible six-move ending, even though we knew a solution existed.

![Column 14 had five possible causes. The selected reset checked four and found the error in row 10.](example.svg)

The diagnosis narrowed 432 unknown directions to five possible single corrections. One readable board could check four of the five. It exposed the error. With the single-exception option enabled, the planner temporarily revised the map and reached the goal. Both outcomes were verified by executing the plans. Neither full path was certified from direct evidence alone. This [worked example](example.json) influenced development and is separate from the scored worlds.

## Sixty new worlds

Every policy saw the same starting evidence for each world, except for the fully measured reference. We tested 12 independent worlds per condition. Each goal required exactly 32 moves. One reset measured 144 directions. Spending it reduced the retry width from 48 to 24. All policies could use one quick width-16 plan. See the [exact work limits](protocol.md#decisions-and-controls).

| Policy | Goals reached | Extra resets | Total target boards | No plan | Wrong forecasts among attempts | Correctly predicted hits |
|---|---:|---:|---:|---:|---:|---:|
| Adaptive | 38/60 | 42 | 366 | 7 | 13/53 | 30 |
| Always read a fixed stripe | 28/60 | 60 | 384 | 20 | 6/40 | 25 |
| Always ask a targeted question | 38/60 | 60 | 384 | 9 | 7/51 | 35 |
| Search without another reading | 19/60 | 0 | 324 | 31 | 14/29 | 11 |
| Measure the entire map | 53/60 | All eight upfront | 480 | 0 | 0/60 | 53 |

A wrong forecast means at least one cell differed anywhere on the path. The simulator executed every returned plan, including predicted misses. **Eight adaptive plans reached the target despite a predicted miss.** All 30 predicted hits succeeded. A user requiring a predicted hit before execution would have seen 30 successes. The adaptive policy certified 12 complete paths, all correct. Four of those paths accurately predicted a miss. Abstentions count as failures on the goal measure.

The primary, prespecified comparison was adaptive versus the fixed stripe. Both solved 27 goals. Only adaptive solved 11 and only fixed solved one. The two-sided exact paired binomial p-value was 0.00635. This supports a gain over that baseline in this mixture. All other comparisons are descriptive.

| Starting evidence | Adaptive | Fixed | Targeted | Search only | Measured | Adaptive resets |
|---|---:|---:|---:|---:|---:|---:|
| [Valid rule](valid.json) | 8 | 9 | 9 | 9 | 9 | 6 |
| [One hidden error](exception.json) | 10 | 8 | 10 | 9 | 11 | 3 |
| [Two competing rules](rivals.json) | 11 | 3 | 11 | 0 | 12 | 12 |
| [No sender, seven readings](missing.json) | 8 | 8 | 8 | 0 | 10 | 12 |
| [Six hidden errors](broken.json) | 1 | 0 | 0 | 1 | 11 | 9 |

**Eight of the ten net gains over fixed came from distinguishing rival rules.** With rivals or no sender, search-only had no resolved map and abstained. These cases reward the ability to ask. They tell us little about choosing between two viable actions. When a unique checked map was already available, adaptive used 18 readings and reached 19 of 36 goals. Search-only reached the same count with no additional readings. The targeted policy also reached 19 with 36 readings and made fewer incorrect forecasts.

## Did the model choose the right action?

The [review](../../../binary/spectrum_choice_review.py) compares both actions on each of the same 60 worlds. It checks that the adaptive choice reproduced the corresponding forced policy's commands, forecast error counts, measurements, work and memory size. It uses the outcomes only after scoring.

| Which action solved the goal? | Asked | Kept the search allowance |
|---|---:|---:|
| Both | 4 | 13 |
| Only asking | 20 | 1 |
| Only searching | 1 | 1 |
| Neither | 17 | 3 |

The model asked 24 times because no single map was ready, seven times because a map contradicted a promised reachable goal and 11 times because the sensitivity exceeded the price. In the remaining 18 cases it searched harder. It solved 14 without a reset.

Choosing perfectly between these two actions after seeing both outcomes would have reached 40. The policy missed two opportunities, both on valid maps. On seed 53182040 the narrower search found a route the wider one dropped. On 53182050 the reverse happened. A wider beam can change which routes survive. Of the 23 cases where only one action worked, just **four** started with a single usable map. The policy picked the successful action twice in those four cases. The evidence for the pricing rule itself is weak.

The bigger problem is that neither action worked on 20 worlds. With six hidden errors the adaptive policy abstained seven times, made five incorrect path forecasts and reached just one goal. A different threshold cannot repair a map that requires several measurements.

## How the model decides

A failed prediction and an accurate prediction of a failed plan need different remedies. The model first asks whether the available measurements support a unique map. With no map, it requests a board that separates competing rules or covers missing readings. With a map it tries a quick plan, forecasts that path and checks its assumptions.

### Which assumptions matter?

At every step, mark each occupied source with an empty neighbor along the commanded axis. A source blocked on both sides can affect neither a move nor a collision. At the first sensitive use of any marked direction, reversing that direction changes the number of proposals at an empty neighbor by one. There can be zero, one or two proposals. Only one causes arrival, so the neighbor's next state must change. This includes the case where two pieces would otherwise collide.

[Path support](../../../binary/spectrum_sensitivity.py) is therefore an exact test for the whole forecast if unmeasured directions can vary independently. If all marked signs are measured, the entire path is certified under the stationary transition law, even if part of the board is unknown. If one is unmeasured, at least one consistent alternative assignment changes the path. Paths can later converge to the same endpoint. A certified path can also miss its goal.

### When the goal supplies evidence

When the caller knows the requested endpoint is reachable in precisely the given number of moves, a proof that the current map makes it impossible disproves the map. A poor search score cannot do this. The [diagnosis](../../../binary/spectrum_conflict.py) traces the signs used by two proofs.

* In a region closed under both commands, pieces can enter but cannot leave. If the goal requires fewer pieces inside, a correction must open an exit.
* If every possible ending contradicts the goal, trace the arrows behind the forced predecessor states. A single correction must affect every independent contradiction within an ending. It only needs to rescue one possible ending. This gives intersections within each branch and unions across branches.

The resulting sites are possible causes. Membership does not guarantee a repair. Without a reachability promise this inference is disabled. The model can still estimate sensitivity.

### How much might one observation change?

Take the quick plan and flip each unmeasured direction separately for the entire forecast. Let $d_i$ be the number of endpoint cells changed by reversing direction $i$. Under the working assumption that there is probability $p$ of one uniformly located error among $U$ unknown directions, the predicted endpoint change attributable to errors covered by a question $B$ is

$$
V(B) = \frac{p}{U} \sum_{i \in B} d_i.
$$

The [integer placement optimizer](../../../binary/forest130.py) picks one legal reset with six pieces per line. A logical contradiction takes precedence. Maximize the number of suspected corrections covered, then the sum of endpoint changes, then fresh measurements. A single probe returns 144 directions.

For an ordinary choice, the model asks if the score exceeds the reading price plus a credit for the extra search it would give up. The benchmark used $p=1/2$, a price of one cell and a search credit of up to two cells, capped by the current mismatch. The implementation compares integers. Ties keep the search budget. The score is an expectation under a specific error model. The score measures sensitivity. It cannot predict how much a reading would improve the chance of success. The price and credit are adjustable assumptions. They need calibration before use outside this test.

A new observation can disqualify an imported rule. With explicit permission, the planner can temporarily try the hypothesis that exactly one newly contradicted direction was wrong, using direct readings wherever available. The original rule stays rejected in memory. The hypothesis cannot be exported. Remaining contradictions or insufficient evidence can leave the model without a plan.

## Resource accounting

| Policy | Total CPU seconds | Median per decision | 95th percentile | Wrong forecast cells | Endpoint errors on attempts |
|---|---:|---:|---:|---:|---:|
| Adaptive | 113.47 | 1.561 | 3.569 | 6,876 | 1,144 |
| Fixed | 81.35 | 1.273 | 2.986 | 2,372 | 782 |
| Targeted | 99.90 | 1.523 | 3.279 | 2,772 | 856 |
| Search only | 68.10 | 0.804 | 3.067 | 8,084 | 816 |
| Fully measured | 114.23 | 1.747 | 4.130 | 0 | 536 |

The adaptive policy saved 30% of the **extra** readings versus always targeting. That is a reduction from 384 to 366 total target boards, or 4.7%. Adaptive used more CPU time in this run. Policies that abstain do less work, and error totals omit unattempted paths. These totals measure different numbers of attempts.

Timing used three independent workers, each with one thread for numerical libraries, on an AMD EPYC 9V74 CPU with Linux, Python 3.12.16 and NumPy 2.3.5. The largest worker peaked at 38.9 MiB resident memory. Maximum serialized target memory was 957 bytes with packets and 664 bytes for the full reference. Each previously acquired packet cost eight sender boards. These are excluded from target counts. CPU times include the decision, callback, search and forecast. They exclude initial learning, packet construction and independent scoring. Timing is machine-dependent. No deadline was applied.

## Replay

From the repository root, use a new directory to regenerate records or run these checks against the saved ones.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest discover -s binary -p 'test_spectrum*.py'
python binary/spectrum_choice_demo.py
python binary/spectrum_choice_demo.py --svg | cmp - results/spectrum/choice/example.svg
python binary/spectrum_choice_check.py results/spectrum/choice --audit --workers 3
python binary/spectrum_choice_review.py | cmp - results/spectrum/choice/review.json
~~~

All 201 tests passed. The full replay reproduced the saved decisions and the two earlier sets of 32 measured planning cases retained their commands, endpoints and work counts.

For [milestone 4](../../../ROADMAP.md#build-order), decide when to stop trusting a transfer and pay for enough direct evidence to replace it. Test that recovery on fresh worlds at equal total observation cost, with a separate score for goals reached **and** predicted correctly.
