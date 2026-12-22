# Deciding whether a different measurement is worth its cost

We extend the [stopping study](STOPPING.md) to two sensors. We fix the design and comparisons before evaluating the new controller. All results concern a finite budget.

## Scenes

Each scene contains 512 aligned events. A random phase belongs to one sector of the circle. A sensor displays either the precise phase (smooth) or the sector center (discrete) through two random visual directions. Sensor B uses a different patch and basis. Both receive independent Gaussian noise on each measurement. We simulate three matched versions of each scene.

- Direct. A shows discrete groups and B is smooth.
- Hidden. A is smooth and B shows the groups.
- Continuous. Both are smooth. Withholding the count is appropriate.

Hidden and continuous versions share the exact A stream. Direct and continuous versions share the exact B stream. All three use the same backgrounds, phases, noise draws and reference frames within a scene. Matching prevents the controller from learning a shortcut to distinguish twins before switching. There is no signal for the family, true count or noise level in the policy inputs.

For each of five frozen baseline JEPAs and four displays, generate three scenes per count with A standard deviations 0.15, 0.38 and 0.50. Pair B noise 0.15, 0.35 and 0.45 by a fresh seeded permutation within each count and display. Train on 2, 5 and 7 sectors. Evaluate on a separate set with 3, 4 and 8 sectors. This gives 180 triplets for fitting and 180 for testing. The encoder seeds are shared across splits.

## Decisions

Check A after 1, 2, 4 or 8 total views. A one-way move to B costs one unit of setup, and each new observation on either sensor costs one. Under the eight-unit budget, B can reach 4 views after 1 or 2 A views and 2 after 4 A views. Use the [previously calibrated threshold](results/stop-calibration.json) unchanged. Commit immediately if a proposal passes. Otherwise pause with no answer, acquire the next set of views or switch. Do not pool different sensors. If no further checkpoint fits, pause.

Learn the future value of available actions by fitting small ensembles of randomized regression trees backwards from the horizon. A future pass earns one, regardless of its true label. Pausing earns zero. Charge 0.04 per additional cost unit, with sensitivity checks at 0.01 and 0.12. The prices are experimental choices. Estimate future value from current spectral and geometric diagnostics plus change in evidence, membership agreement and drift of the retained principal subspace since the previous checkpoint on this sensor. Time and sensor determine which action values are available. No future data enter a live decision. Ground truth is reserved for scoring.

## Checks and controls

Compare the learned rule with A alone, switching on first rejection, fixed later switches, the best fixed schedule selected on calibration pass rate minus cost, and a refitted rule omitting change features. Give all schedules the same threshold, prefixes and cost accounting. Count exact answers, mistakes, unresolved cases, switching, pauses and mean costs by family. Check every matched pair. Determine which unresolved discrete cases were recoverable with some legal sequence, then separate premature pauses from routing to the wrong sensor. Recheck deferred cases offline against available later observations. A policy that leaves everything unresolved cannot score a correct discrete answer. A false commitment on a smooth sensor is inappropriate even if the number happens to match the latent count.

Generate all prefixes for counterfactual comparisons. Acquisition cost excludes offline training, simulation, clean reference frames and compute. Do not interpret the experiments as a test of unbounded stopping or of natural video.

## Deferred cases

In a separate follow-up, suppose a later session offers a new, clearer observation with noise 0.10. Revisit every unresolved case from the primary learned policy in the original order, using a fresh A measurement and trying B only on rejection. Keep the gate frozen. Charge one for A and two more if B is tried, outside the original budget. Report false commitments and the full additional cost on continuous cases too. A benefit here would depend on changed sensing conditions. Waiting alone need not help.
