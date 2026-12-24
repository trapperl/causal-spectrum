# 115 · Can a replay error guide a repair?

Freeze the code and decision after a separate 12-world pilot. Run the full study once at seeds 21500000–21500143. Publish the decision even on a miss. Keep [110's prediction graph](../110-probes/summary.json) frozen. In [114](../114-inquiry/report.md), a post-score target replay exposed 18 omissions. This study tests a new repair policy on fresh worlds.

## Sampling and budget

The first 96 seeds repeat 114's design with new randomness. The source has 1, 4 or 16 sites of material 2 in the primary group (24 worlds per area, 72 in all). Another 24 ordinary sources are negative controls. Each world has two commands, a common hidden material partition for both commands on each layout, and three distinct displacements per command. The assignment of displacements to materials is hidden. The target layout is independently generated.

Each command gets eight ordinary source transitions and four target calibration panels. Each target origin appears exactly once. Allow **one optional isolated grain per command in total**, including any source query. Count observations per policy. Share identical data where possible. The supplied diagnostic is charged the nominal eight source transitions too. It gets independent target panels designed for its supplied set. No policy can regenerate its four panels after learning a new direction.

Use two additional stress groups, separate from the primary comparison.

- **Blocked** (24 worlds). Use a 16-site patch. For one randomly chosen command, leave all its rare origins empty in the source observations. One common displacement changes the column modulo three and one preserves it while shifting by 4–6 rows in either vertical direction. The hidden move is purely horizontal by ±3 or ±6. On the four panels designed for the two common directions, the hidden move always targets an occupied site. A change of panel across a row boundary can still expose an error.
- **Double omission** (24 worlds, exploratory). Leave the single rare site empty on every source board for both commands. Draw the directions normally. Test whether two incomplete maps can still constrain one another. Keep unresolved cases in the scores.

## Choosing an observation

Start with 114's active source inference and its selected query if triggered. Decode the target links with the same nearest-signature rule. Replay the four observed transitions with the frozen graph. If any cell differs and the command has a query left, choose one target grain. Every candidate policy chooses its location before any target answer is seen.

1. Prefer a departing grain with no new arrival at any known offset. Under these dynamics its true direction must be missing.
2. Otherwise prefer a grain that stayed although every known destination was initially empty. This is a suspect, since a hidden rival could also have stopped a familiar grain.
3. Fall back to a site without a unique signature, then a site with a replay error. Use row-major order within each group.

An isolated grain reveals its actual offset. Add the observed direction and fix that site's link. Both matched random controls use exactly the same trigger, number of boards and reconstruction algorithm.

## Reconstructing a map

Keep the original target boards. At each origin, restrict options by departure and observed arrival. A new arrival needs exactly one sender. A cell that was empty and remains empty cannot have exactly one sender. Eliminate unsupported assignments and force required ones until stable. The collision and blocking constraints are supplied model structure.

The joint solver assumes that sites sharing a direction under one command share one under the other command, up to a permutation. It enumerates bijections between the discovered sets if they have equal size and keeps the union of surviving choices. If there is no viable alignment, solve each command separately. The solver gets no material labels, correct permutation or true links. A single remaining option is resolved conditional on the model assumptions. Multiple survivors are unresolved. Keep the earlier choice if possible, otherwise the first survivor. With no solution retain the old prediction and mark it unresolved except for a directly measured site. Include all guesses in forecast and link errors. The consistency checks may leave more possibilities than an exhaustive solver would.

| Policy | Information and repair |
|---|---|
| Active | Target the selected site and solve jointly |
| Random | Sample a uniform origin on a target alarm, then solve jointly |
| Rejected | Sample uniformly among sites without a unique initial signature, falling back to all sites, then solve jointly |
| Solo | Same active queries, solve commands separately |
| Inferred | No target query. Assuming one missing direction, add it only if a single offset explains all unmatched departures and arrivals. Solve jointly. |
| Selective | Use the inferred solution without a target query only when both maps fully resolve and replay perfectly. Otherwise use the active policy. Make this choice before receiving any target answers. |
| Base | 114 on the same worlds, with no target repair |
| Supplied | True unordered directions before target calibration, with hidden layout |

## Decision rules

Lock both 32-step self-fed forecasts for all methods before revealing the held-out outcomes. A path requires every cell correct at every step. A correct direction set and an exact map are separate measures. Count both, together with initially wrong sites targeted, changed links, newly introduced errors, unresolved links, errors among resolved links and maps that replay perfectly while still wrong.

The primary unit is a world. Average the two set indicators and the two path indicators within each world. A supported gain exceeds twice the paired standard error across the 72 primary worlds. These are study decision rules without multiplicity adjustment. All the following checks are required.

- At least 5% incomplete primary sets before target repair, 5% activity and an average of 50 crossings and collisions per world or more.
- Equal budget for active, both random controls and solo, with at most one isolated grain per command. No target queries or active link errors on the ordinary control. The supplied diagnostic must get all links and all paths right in every group.
- On the primary group, detect at least 90% of incomplete sets with no false alarms. At least 90% of active target queries must be at originally wrong links. Recover at least 95% of the direction sets. Leave at most 5% of all links unresolved and at most 1% of all links wrongly resolved.
- At least 90% exact active paths and at least 90% on each motion and event rate. Supported gains in both direction recovery and exact paths over 114 and uniform random targeting.
- In at least 90% of the blocked worlds the masked command must trigger the stationary rule, recover the true direction set and get the entire map right.

Report the stronger random control, separate-command solver, query-free inference, selective policy, double omissions and independent counterexamples regardless of the outcome. The post-score checker permits arbitrary material assignments when testing whether one unqueried site could change without changing any observed target transition. Such an alternate assignment need not be a Voronoi layout.
