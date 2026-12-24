# 118 · Can the model tell in advance which observations will settle every unknown?

**On all 72 coupled and shuffled worlds, the model designed two observations that it could prove would recover the map before it saw either answer.** Both observations together used the minimum possible number of grains under the assumed model. On the 24 shuffled layouts, exact 32-step forecasts rose from 2/48 with experiment 117 to **48/48**. Randomly splitting the same grains between the two boards gave 0/48.

**The full study missed three of nine requirements.** One of 168 fresh worlds lacked a direction needed to start the proof. The model left that entire layout provisional. That world accounts for all 838 wrong links, both missed paths and all three missed goals. A separate [diagnostic](omission.json) found a way to use one grain to correct all 838 links. The official score includes the failure.

[Frozen protocol and code](https://github.com/trapperl/causal-spectrum/commit/2ea1f95cccf534867395d9aa45f927ce4a0ce0ab) · [Design](protocol.md) · [Math](math.md) · [Pilot](pilot.json) · [Full record](summary.json) · [Replay](replay.json) · [Goal audit](goals.json)

## How the two observations work

The [learner](../../binary/scope_pair.py) uses observations to infer possible displacements and match the material classes shared by two commands. It builds equations from the arrivals and departures on the calibration boards. When at most two grains could reach an open cell, a single arrival reports their parity. A connected group of binary choices can then have one free bit even when it covers several sites. Measuring one member can settle the whole group.

[Experiment 117](../117-groups/report.md) chose a first board and then optimized the second. A good first board could still leave choices that blocked one another on every possible second board. Here the [planner](../../binary/scope_coloring.py) works out how many independent choices will remain after **both** boards before it spends the first one. It tries a single board first.

When all representatives have the same two possible moves, the difference between those moves determines a stripe width. The planner assigns alternating stripes to opposite boards. Origins competing for the same destination are always on different boards, and each grain has at least one open destination. Even a stationary grain can settle its choice. The [proof and finite check](math.md) cover all 14,028 distinct unordered displacement pairs in the allowed window. This construction builds on the [signed groups and measurement ideas traced to Quantum Reality in 117](../117-groups/math.md).

### One shuffled layout

World 21800001 had **1,304 independent binary choices** after calibration. Under the unrestricted shared partition there were $2^{1304}$ consistent maps, a 393-digit count. The model worked with the choices directly. It predicted that 628 would remain after the first board and zero after the second. Both observations used command 0.

![The same 1,304 origins split between two boards. Joint planning leaves zero unresolved sites and random assignment leaves 182.](example.svg)

The colors show the two boards, superimposed at their original 48 by 48 coordinates. Each policy placed 676 grains on the first and 628 on the second. The random split left 232 sites ambiguous from arrivals alone. Departures narrowed that to 182. The [figure](../../binary/illustrate118.py) reads the actual placement and unresolved-site masks.

## Full score on 168 fresh worlds

Every method received the same initial observations. A certified map has no remaining alternatives in the supported model. An exact map has all 4,608 links right when graded against the simulator. A provisional guess can be right. A path counts only when every cell matches at every step for 32 steps.

| Policy | Extra boards | Extra grains | Certified maps | Exact maps | Wrong links | Exact paths / 336 |
|---|---:|---:|---:|---:|---:|---:|
| **Joint** | **193** | **115,629** | **167** | **167** | **838** | **334** |
| 117 on these seeds | 193 | 117,266 | 95 | 138 | 1,120 | 278 |
| 117 with earlier grouping | 193 | 117,185 | 95 | 138 | 1,120 | 278 |
| Matched random split | 193 | 115,629 | 95 | 95 | 4,860 | 190 |
| Joint first board only | 121 | 70,403 | 95 | 95 | 19,028 | 190 |

The joint policy recovered 773,306 of 774,144 links. All five policies replayed the measured target panels without error and marked **zero incorrect links certain**. Replay alone could not detect the missing direction.

| Layout | Worlds | Joint extra boards | Extra grains | Joint certified | Joint paths | 117 paths | Random paths |
|---|---:|---:|---:|---:|---:|---:|---:|
| Coupled | 48 | 96 | 61,594 | 48 | 96/96 | 86/96 | 0/96 |
| Shuffled | 24 | 48 | 31,025 | 24 | 48/48 | 2/48 | 0/48 |
| Double omission | 24 | 1 | 728 | 23 | 46/48 | 46/48 | 46/48 |
| Ring | 24 | 24 | 17,039 | 24 | 48/48 | 48/48 | 48/48 |
| Separated | 24 | 24 | 5,243 | 24 | 48/48 | 48/48 | 48/48 |
| Ordinary | 24 | 0 | 0 | 24 | 48/48 | 48/48 | 48/48 |

**Observation cost.** Initial calibration cost 4,319 transitions and 2,880,454 grains per policy, including 287 isolated probes. Joint used 4,512 transitions and 2,996,083 grains in total. Of 167 supported worlds, 46 needed no further board, 49 needed one and 72 used two. The remaining world never entered the planner. Across supported worlds 115,710 uncertain sites reduced to 115,629 independent choices. Each such choice required at least one grain in a single-step reset experiment and received exactly one. The lower bound excludes calibration.

**What caused the gain.** Coupled and shuffled worlds averaged 1,283.2 and 1,292.7 initial free choices respectively. All used stripes. Neither 117, earlier grouping alone nor random assignment certified a single map in these two groups. Joint gained 100 percentage points over each in both groups (paired SE 0). Against 117, the exact-path gain was 10.42 points on coupled worlds (SE 4.46) and 95.83 points on shuffled worlds (SE 4.17). Against random it was 100 points on each (SE 0). The unit is a world averaging two paths. The frozen rule required a gain above twice the paired SE, with no multiplicity adjustment.

Earlier grouping mattered separately in the ring group. Eleven layouts had 27 connected groups with multiple members. Grouping at calibration saved 81 grains over 117, from 17,120 to 17,039, while certifying all 24 maps.

**Events.** Mean joint motion IoU was 99.47% in interiors, 99.52% at boundaries and 99.45% on the final step. Crossing and collision accuracy were 99.61% and 99.57%. Means exclude worlds with no relevant events. Interior IoU had 153 contributing worlds and the other four metrics had 168 each. The [record](summary.json) includes event counts, contributors and per-group policy scores.

## Can the model choose actions to reach a goal?

On a new starting board in each world, the [planner](../../binary/pair_challenge.py) predicted the final board for **every eight-command sequence**. It locked those predictions before the evaluator computed the real outcomes. Given a reachable goal board, the planner chose the predicted endpoint with the fewest differing cells. The evaluator checked where that command sequence actually led.

| Policy | Exact predicted endpoints / 43,008 | All 256 right / 168 worlds | Goals reached / 672 | Original sequences recovered / 672 |
|---|---:|---:|---:|---:|
| Joint | 42,753 | 167 | 669 | 669 |
| 117 | 35,755 | 139 | 669 | 669 |

All sampled goals had exactly one solution among the 256 possibilities. A uniform random choice would succeed with probability 1/256 per goal. Both methods found the same number of solutions. **The new map recovered 6,998 more exact predictions without improving this goal score.** The largest error on a single endpoint was 856 cells for both policies.

The distinction is clearest on shuffled layouts. Joint predicted 6,144/6,144 endpoints exactly. The prior model predicted just 81/6,144 exactly, yet both selected the correct sequence on 96/96 goals. A prediction can contain many cell errors and still be closer to the goal than every competing prediction. A stronger benchmark should measure both the actions selected and the outcomes expected from them.

Search here enumerates 256 sequences using shared prefixes. It tests planning with a learned world model on reachable synthetic goals. It leaves long-horizon search, unreachable goals and comparisons with larger models open.

## The failure and a separate one-grain correction

In world **21800100** the source observations omitted one direction on each command. An error on command 0 triggered an isolated observation and recovered the third direction. Command 1 replayed all four original target boards with only two known directions. Its third move was horizontal and blocked by the placement pattern. The frozen policy asked no question on that command. It flagged the layout as unsupported, kept all 2,304 sites provisional and got 838 command-1 links wrong. Only 1/256 predicted endpoints and 1/4 selected programs were right.

After scoring, the [diagnostic](../../binary/omission118.py) asked what was still possible even though replay was perfect.

1. The command-0 observations and pin fixed all 2,304 target classes. At 15 source origins both commands had just one possible displacement. Ten paired $(1,5)$ with $(-1,2)$ and five paired $(4,3)$ with $(0,2)$. Assuming this pairing persists across layouts, the remaining 838 target origins must all use the missing direction on command 1.
2. Testing the 166 remaining displacements against the recorded panels left **11**. All 11 also reproduced the original source observations. Each suggested a different isolated landing at every one of the 838 origins. The existing observations could not tell them apart.
3. The diagnostic chose the lowest such origin, site 0. One grain under command 1 landed at column 45 on the same row, revealing $(0,-3)$ across the wraparound boundary. That used the unspent isolated observation on this command. [Replaying the failed world](omission.json) then gave zero wrong links, both paths exact, 256/256 exact endpoints and 4/4 goals.

A control kept the known direction sets but allowed their pairing to change between layouts. Of 996 candidate assignments, 22 reproduced the target panels. A single grain could distinguish at most 12 outcomes. Two grains on one board at sites 1 and 20 separated all 22 and also recovered the correct routes. This quantifies the value of carrying the direction pairing across layouts in this case.

The correction used a known failure to design the method. It needs a fresh test. **The official decision remains a miss** on universal certification, exact recovery and planning. Exposure, budget, comparative certification, shuffled transfer, early grouping and control costs all passed.

## Scope and verification

The [110 graph](../110-probes/summary.json) was frozen throughout. It predicts local transitions from routed features. Its 74 bytes exclude the interpreter, feature routing, learned per-world tables, supplied observation algorithms and program search. The learner uses no neural network or backpropagation. It assumes a deterministic 48 by 48 torus, a known displacement window, a shared partition within each layout, complete observations and controllable resets.

A [separate check](rule.json) evaluated all 144 relevant local feature combinations across both commands through the actual router. Given correct routes and unchanged dynamics, the [local proof](math.md) extends one-step equality to every finite command sequence. This guarantee is conditional on the inferred routes. The unsupported world illustrates why route discovery still matters.

The 14-world pilot passed all nine criteria. The CPU runner regenerated the full record on seeds 21800000–21800167 with the same decision. The initial scored run took 171.08 seconds wall time and 170.67 seconds CPU time, with 49,680,384 peak host bytes. These figures cover all arms and scoring. The [replay checker](../../binary/replay118.py) checked 336 reference paths and reconstructed inputs, panels and remaining choices for the supported layouts. The [goal checker](../../binary/check_goals118.py) independently regenerated true endpoints, solution counts and the realized outcomes of selected programs. See the [reproduction commands](../../binary/ROUTES.md).
