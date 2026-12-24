# 118 · Can two planned boards certify the whole map?

Freeze this protocol, the [14-world pilot](pilot.json) and the code before scoring seeds 21800000–21800167. Publish failures. Development seeds start at 15400118 and overlap earlier pilots. The previous counterexample from 21700032 is a regression test. Exclude all of these from the fresh score.

[117](../117-groups/report.md) chose a powerful first observation. It left some unknowns impossible to recover with any second board. This study chooses both boards together before seeing either response. A separate goal task tests what a recovered model can do on a new starting board.

## Sampling

Repeat coupled, shuffled, double, ring, separated, ordinary, coupled in that order 24 times. No filtering or resampling. Use [117's generator](../../binary/scope_groups.py) with fresh seeds for five groups.

- **Coupled, 48 worlds.** The primary test. Both commands have overlapping hidden choices.
- **Shuffled, 24 worlds.** Permute target labels uniformly as in 117. Neighboring cells provide little spatial information.
- **Double, 24 worlds.** Unselected random displacement triples with the rare source origin unobserved on both commands.
- **Ring, 24 worlds.** Reuse the two displacement triples from the earlier four-site loop, randomize their command order, draw fresh source and target layouts, and mask the rare origin. Retain worlds whether or not a loop appears.
- **Separated, 24 worlds.** Check whether a single observation still suffices on the first stress distribution from 116.
- **Ordinary, 24 worlds.** No rare masking. Test unnecessary probes.

These are deliberate stress distributions on deterministic, fully observed, resettable 48 by 48 tori. Each target uses a shared partition across commands. A grain moves if its target is initially empty and receives exactly one proposal. Use the unchanged learned [110 graph](../110-probes/summary.json) for forecasts. The 74 bytes of the graph do not include inference, per-layout routing, observation planning or search.

## Budget and inference

Share [115 active](../115-repair/protocol.md) through the optional single-grain response. Each command gets eight source transitions, four controlled target transitions and at most one isolated grain total across source and target. Charge each policy for every observation it consumes. Keep the initial costs visible. Identical panels may share responses. Give each policy at most two more target boards across the two commands. The learner receives no target labels, correct offsets, world type, generator seed or held-out outcomes. A separate random stream is used only for the matched shuffle.

Infer the common direction correspondence and prune unsupported links as in 116. Require a unique correspondence and one or two surviving labels per origin. Instead of requiring every optional site to be individually blocked, construct signed equations directly from the calibration panels. Count a fixed sender once. Require at most two possible senders at any affected empty target and at most two potential senders from the uncertain origins per future target. Record an unsupported case as a failure of the proof check, keep its baseline predictions, mark all sites provisional and report it.

A connected set of unanchored binary choices has a single free orientation. Choose its lowest-index site to represent it. Try both commands for complete arrival rank with all representatives on one board. Otherwise, for a common unordered pair of displacements, split representatives by alternating bands based on the lowest set bit of a differing coordinate of the displacement difference. The two colors keep competing landings apart. Prefer the full pair settling more sites on its first panel, then more bits, then command zero. Both panels use the same command. If neither command has one common pair, check both axes, widths 1, 2, 4, 8 and both commands for the smallest remaining arrival dimension, then fewest provisional sites. Report any remaining ambiguity.

Project the calibration equations and prospective arrival rows into the homogeneous system before either answer. Record residual groups and sites after each prospective panel. Use the actual arrivals and departures for updates. Keep unresolved harmonic choices provisional. The finite arithmetic check covers every unordered pair of distinct displacements in the 13 by 13 window excluding zero.

## Controls

| Policy | Decision |
|---|---|
| Joint | Choose the complete schedule and predict its resolution before the first response. |
| Prior | Reproduce 117's planned policy, including its eligibility test. The second probe can depend on the first answer. |
| Early | Allow signed groups from calibration. Give the first greedy design one representative per group. Retain 117's adaptive second step. |
| Random | Exactly the joint commands, representatives and panel sizes. Uniformly reassign representatives to boards before observing either. A one-panel schedule is unchanged. |
| First | Joint's first board only. Quantify what the planner gives up on the first step. |

Compare costs in grains and transitions. Report gain over early separately from comparisons with unchanged 117. A fully certified map has zero unresolved labels and is checked against all 4,608 true links after prediction.

## Long forecasts and goal planning

Lock both complementary 32-step paths for every method. Exact requires every cell correct at every step. Report event metrics under 116's denominator rules. Also give joint and prior a new shared start, independent of those two paths. [Enumerate](../../binary/pair_challenge.py) all 256 binary command sequences of length eight using the frozen graph and learned routes. Share prefixes, and share identical tables when routes agree. Lock both endpoint tables before computing reference endpoints.

For each world sample four uniform command words with replacement, independently of the start. Show the planner their final boards alone. Choose the closest predicted endpoint by Hamming distance, breaking ties by lowest word index. Score the real endpoint reached by the chosen word. Credit any sequence reaching the entire requested board. Separately count exact original words, ambiguous goals, exact endpoint predictions, exact 256-row tables and maximum cell errors. Compute the uniform random success probability from the number of true words reaching each goal. The task is bounded model-based planning on reachable goals. It carries no claim about a general-purpose system or an untested larger model.

## Required checks on fresh worlds

Use a world as the paired unit, averaging its two exact-path indicators. Require a mean gain above twice the paired standard error for supported gains. No multiplicity adjustment. All nine checks must hold.

1. Coupled and shuffled each average at least 500 free groups and use the stripe construction in at least 90% of worlds.
2. Respect the isolated and two-board budgets. Match random on commands, sites and grains per board. Joint spends exactly one grain per initial free group.
3. Every starting model is supported. Joint predicts zero remaining ambiguity before the responses and achieves full certification in every world, including controls needing no probe.
4. Recover every joint link and exact long path. All policies must replay all observations perfectly and make zero false certainty claims.
5. In both coupled and shuffled, support a gain in fully certified worlds over prior, early and random separately.
6. In shuffled, support an increase in exact paths over prior and random.
7. At least one fresh ring world contains connected initial choices. Early spends fewer total grains than prior there and certifies every ring map.
8. Joint requests no extra boards in ordinary controls and at most one extra in separated worlds.
9. Joint reaches every requested goal and predicts every eight-command endpoint exactly.

Recompute the full record with [the CPU runner](../../binary/scope_run.py). [Independent replay](../../binary/replay118.py) checks the support, calibration, measured panels, projected ranks and free components, reference paths and costs. A [separate goal audit](../../binary/check_goals118.py) regenerates all true endpoints by flat counts and checks the requested and selected outcomes. Keep the decision fixed even if a post-score diagnosis suggests a change.
