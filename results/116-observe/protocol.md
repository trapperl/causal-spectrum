# 116 · Which differences will one more board reveal?

Freeze the learner, decision rules and development record before scoring 144 worlds at seeds 21600000–21600143. Publish a miss as well as a pass. The 12 development seeds starting at 15400116 overlap earlier pilots. In particular, the tenth deliberately reproduces the [115 counterexample](../115-repair/ambiguity.json). They contribute no evidence to the full decision.

## Experiment

Use [115 active](../115-repair/protocol.md) unchanged up to and including its repair. Each command gets eight source scenes, four target panels covering each origin once and at most one isolated grain across source and target. Preserve all 24 common transitions, the isolated costs and the number of grains. Reuse the [110 graph](../110-probes/summary.json) for replay and forecasts. The graph's 74 bytes exclude the planner, assumptions about motion and material sharing, and the per-world tables.

Allow each new policy at most **one additional target transition total**. A resettable 48 by 48 torus with deterministic simultaneous motion, full observations and free placement is assumed. An initially empty cell receives a grain if exactly one proposal reaches it. Occupied cells block proposals even if they are vacated. Every policy locks its board and command before any extra answer is seen. Identical requested boards share a response but each policy pays the full cost. An unused allowance costs nothing.

Repeat these groups in order 24 times, with another separated world at the end of each block. Draw no replacements. Targets use 108's independent region generator. Except in ordinary controls the source's sole rare origin is empty in all source scenes for both commands.

| Group | Worlds | Purpose |
|---|---:|---|
| Separated | 48 | Primary. Recreate the blocking mechanism on new layouts with varied displacements and random command order. |
| Coupled | 24 | Both commands can obscure large overlapping regions. Test one-board limits. |
| Scrambled | 24 | As separated, with a random permutation of the target cells that preserves class totals. |
| Double | 24 | 115's double omission with unconstrained random triples. |
| Ordinary | 24 | Unmodified ordinary source and random triples. Check unnecessary probing. |

In the separated generator one command has common column shifts 5 and −1, with row shifts equal modulo three. The rare shift is 2, 3 or 4 columns. Mirror all three column shifts together at random. The second command has one common and one rare shift preserving column modulo three, moving 4–6 rows in opposite senses. The remaining common shift changes column modulo three. The coupled generator uses that second construction twice. See [sampling and calibration](../../binary/scope_observe.py). These stress distributions are designed. They cannot estimate how often ambiguity occurs in ordinary worlds. The planner receives no group, seed, direction ordering, layout or target labels.

## What can be known?

Assume three fixed directions per command within the original window and a shared partition up to permutation. [Match the two commands](../../binary/scope_consistency.py), eliminate incompatible senders and keep surviving options. If direction sets are incomplete, correspondence is ambiguous or a site still has three choices, retain 115's forecasts, mark every link provisional for new policies and count the world. Record the number of unresolved links after solving the commands separately and jointly.

With two choices at an origin, use one Boolean variable shared across commands. If both choices are blocked whenever that origin sends, on both commands, it can flip independently under the unrestricted shared-map model. Count these visible witnesses. On a consistent history they provide a lower bound on the base-two logarithm of the number of maps. This need not hold if restricted to region-generated maps.

Use [binary elimination](../../binary/scope_parity.py) on arrivals. At most two possible senders make exactly one equivalent to odd parity. A fixed sender contributes a constant. For higher fan-in, an observed arrival still implies odd parity. Skip empty outcomes there because three proposals can leave a site empty. A grain departs exactly when its chosen destination newly fills. Use this equivalence to rule out incompatible options. Record rank and only mark a variable fixed if elimination removes every dependence on free variables. With b binary sites and rank r, at most 2^(b−r) assignments survive the equations. A full replay checks the chosen completion. Residual errors remain in the score.

Use [harmonic extension](../../binary/scope_harmonic.py) to estimate provisional labels. For each pair, hold certified labels at −1 and +1, ignore unrelated cells and solve the four-neighbor Dirichlet problem on the torus. Unanchored components receive zero. The absolute value is a margin, without a probability interpretation. For equations on pairs, orient each remaining connected component by total weighted agreement. Higher-order systems use a consistent greedy completion. Even an estimate with margin one remains provisional.

## Choosing one board

The [planner](../../binary/scope_measure.py) places grains at unresolved origins. Look for a linear coloring modulo 3, 4, 6, 8 or 12 where those origins share a color and the candidate shifts have distinct nonzero colors. This separates all landings. Otherwise compare both commands by the number of individually recoverable sites guaranteed by elimination with unknown right-hand sides. Break ties by additional rank, fewer grains, then lower command index.

An independent site together with its two independent destinations forms an obstruction. Omit any member and its label cannot be observed. Include all three and the first label is blocked. Count disjoint triples greedily for each command and take the smaller count to lower-bound surviving bits for **any** one board. Separately, for the main design, try pruning blockers from the proposed board, first removing members of many triples, then those with higher spatial margins. This search has no optimality claim.

| Policy | Extra observation and completion |
|---|---|
| Planned | Best full or pruned board, equations and spatial estimates |
| Old | Unchanged 115 active with no extra board |
| Deduced | No extra board, use equations and the first command's 115 fallback preference |
| Smooth | No extra board, equations and spatial estimates |
| Random | Same command and grain count as planned, uniformly sampled across all cells without replacement |
| Blind | Identical planned board, replace spatial completion with the 115 preference. Planning still uses margins. |
| Sparse | Only margins at most one third, choose command without pruning |
| Subset | Same size as sparse, sample uniformly among unresolved sites and choose command the same way |
| Fixed | Identical planned origins, always command zero |
| Economy | Use sparse when known neighbors show spatial agreement and no impossibility certificate is found. Otherwise use planned. |

For economy compute the fraction of agreeing adjacent certified labels, corrected for the chance agreement from endpoint frequencies. Use (observed − chance)/(1 − chance) above 0.25, with at least 48 edges and nondegenerate frequencies. The threshold and the one-third margin are exploratory choices from development. Economy may trade accuracy for fewer grains.

## Decision on fresh worlds

Lock both complementary 32-step forecasts per method before computing reference paths. Exact means every cell at every step. Report wrong and unresolved links, wrong certified links, replay discrepancies, event rates, costs and independent counterexamples. Exclude a zero-denominator rate only for its own metric and publish contributor counts. Never omit a path. For paired comparisons average within world first. A supported gain exceeds twice the paired standard error across worlds, without adjustment for multiple comparisons.

All requirements below must hold.

- At least 90% of primary worlds have independently flippable choices, averaging at least 100 per world. Require 5% activity and averages of 50 crossings and 50 collisions or more.
- Respect the isolated budget and match extra transitions and grains within each world for planned, random and fixed, and separately for sparse and subset. No incorrect certified link for any new policy across any group.
- Primary planned leaves at most 5% of deduced unresolved links, replays cleanly and gets at least 95% of paths exactly right. Require supported exact-path gains over old, random and fixed. Require supported link-accuracy gains for smooth over deduced and sparse over subset.
- Prove a one-board obstruction in at least 90% of coupled worlds. Reduce unresolved links there by at least 40% relative to deduced while leaving at least twice the total lower bound in links, since each shared choice controls two links.
- At least 90% of scrambled worlds have independently flippable choices. At most 10% pass the spatial agreement threshold. Planned must achieve at least 90% exact paths there. On ordinary controls require zero extra planned boards and zero link errors.

Report all groups, including the unselected double omissions, and the exploratory economy tradeoff. [Independent replay](../../binary/replay116.py) recomputes target observations, reference paths and simultaneous changes of all blocked witnesses by flat destination counts. Its label-first greedy packing and the learner's site-first packing may give different valid lower bounds.
