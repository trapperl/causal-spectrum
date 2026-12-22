# Adaptive observation protocol

Can an unlabeled system decide whether a proposed grouping is reproducible, ask for another observation, or leave the question open?

## Fit the decision rule before scoring

Keep the [count estimator](COUNTS.md) and the frozen baseline JEPA teachers unchanged. At 1, 2, 4 and 8 views per event, fit the normalized shared-context kernel to the mean hidden feature changes of 512 events. Observe independent noise on each repeat. No labels, true counts, condition names, noise levels, future frames or simulator geometry enter the decision function.

For each proposal with two or more groups, calculate two quantities on current observations.

1. The drop in the shared-context eigenvalues at the proposed count.
2. For each cluster, divide its 90th percentile radius by the distance to its closest other center. Subtract the worst ratio from one and floor at zero. A sparse group with fewer than five points or indistinguishable centers gets zero.

Take the smaller score. A missing variance break, or a single inferred group, is insufficient evidence to form multiple groups. Use no special acceptance rule for one group.

Learn one threshold across all viewing budgets on separate calibration episodes. For a proposed grouping, compare its memberships with an independent eight-view grouping of the same events. A positive training target requires the same count of at least two and an adjusted Rand index of at least 0.90 between the two assignments. Choose the midpoint cutoff minimizing twice the false-positive rate plus the false-negative rate, favoring the higher threshold at ties. This is a heuristic cost preference for avoiding premature decisions. Calibration uses 2, 5 and 7 equally likely outcomes and continuous variation at noise 0.10, 0.25 and 0.50, one display for each of five seeds. Withhold all calibration answers. The model has no input specifying a list of possible counts.

## Test on new episodes

Commit at the first passing prefix. If no prefix passes, abstain after eight views. Compare forced one-, two-, four- and eight-view estimates and fixed-view decisions using the same threshold. All policies share exactly the same prefixes. Continue simulated streams for the fixed baselines even if adaptive observation has stopped. Charge each policy only the views it requests.

Primary test: 3, 4 and 8 equally likely outcomes, noise standard deviations 0.10, 0.25 and 0.50, four displays and five teacher seeds, for 180 panels. Use fresh patterns, scenes and noise. Stress tests use uneven frequencies and spacing at 0.25 and 0.50 plus a continuous source at all three noise levels. Report correct counts over all panels, wrong commitments, abstentions, average views and the distribution of stopping times. Treat any discrete commitment on the continuous source as spurious. The test unit is a panel of 512 aligned events. Displays share the encoder within each seed.

## Individual observations

Separately, for each committed discrete panel, apply the fitted centers to 512 new events on new layouts. Ask again if an event is farther from its closest center than one third of the distance between that center and its closest neighbor. If no prefix qualifies, abstain. Compare forced predictions after 1, 4 and 8 views. This secondary rule is geometric and fixed. Labels only score completed decisions by mapping fitted centers to the majority training label. Report all correct, incorrect and unresolved events with the cost, conditional on the panel having committed. This comparison does not include the cost of first learning the groups.
