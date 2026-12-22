# Associating a new observation with an unfinished question

## Main test

Use the pre-revisit [queue](MEMORY.md) of 225 unresolved cases. Reconstruct compact search keys from the last A and B prefixes each case actually obtained. These keys require directions that the old database did not store. Reconstruct them once from the original observations, then restart with only the saved keys for matching. Each of the five frozen JEPA encoders searches its own 44–47 cases. The trained coordinate systems differ.

For every recoverable case draw 512 new events from the same response mechanism with independent phases, layouts, textures and noise. Preserve the two visual response directions and count on genuine returns. Supply no memory token, scene, sensor, count label, row correspondence or matching order to the search routine. Use the existing count estimator and the frozen 0.4300 acceptance rule on the incoming panel. All incoming panels use independent noise of 0.10. No further reading of an old event is available.

There are 45 genuine returns, all with eight groups. The 180 negative panels comprise 45 each of the following.

- A new visual pattern with the same group count.
- The original response plane with a different number of groups.
- Eight groups on a stored plane where the only responses for that sensor were continuous.
- Smooth variation on the original response plane.

The other 90 queries are transfer tests. Move the patch to a new location or rotate the discrete centers by a quarter of the angular spacing. Score each against the intended source and keep both tests out of the main summary.

## Retrieval

The key contains the leading two principal directions in feature space and the complex circular moments of orders 3 through 16 in their projected coordinates. No matrix of individual events is stored. Compare planes by their squared principal cosines, averaged over the two directions. Align their coordinates by the orthogonal polar factor, which allows rotations and reflections. At the group count proposed by the incoming observation, multiply the plane similarity by the real part of the product of the old moment and conjugated aligned new moment. This is the primary score.

Compare mean-vector cosine, plane overlap alone, moment magnitude alone, plane times magnitude, and the same phase-sensitive retrieval on pixel changes. All use the same JEPA decision about the incoming count. For every method take the maximum score over both keys for each record and abstain on ties between records. Measure first-place identification before rejecting low scores, then count correct links, wrong links and withheld answers. A right count assigned to the wrong record is a false link.

## Calibration and checks

Choose one threshold per method on separate simulated sources with 5 and 7 groups. Maximize correct links minus twice all false links, including incorrect assignments on returns. Use midpoints between observed scores and the conservative cutoff at ties. Calibration uses known same-source and different-source pairs. Test labels remain unavailable to the matcher. Fit and mixed-count banks pair each discrete example with a smooth counterpart and add a second smooth-only pattern. These extra banks test retrieval, without conditioning on previous deferral.

Test generalization on independent matched sources with 3, 4, 6 and 8 groups. Freeze cutoffs across all tests. Randomize the order of search keys and incoming observations separately. Score each question against the original fixed bank, so deleting an earlier success cannot disclose later matches. In a separate replay, journal first accepted answers in a copy of the original queue, skipping attempts to overwrite closed cases. Count false closures and verify persistence. Exclude transfer tests from this journal.
