# 119 · Which differences can survive an observation or a long forecast?

[Protocol](protocol.md) · [Results](report.md) · [Inference](../../binary/scope_alternatives.py) · [Search](../../binary/scope_flow.py) · [Timescale diagnostic](../../binary/timescales119.py)

## An explanation can fit every measurement and still be incomplete

Consider the [838-link failure in 118](../118-pair/report.md). One command identified three classes. The other had only two observed displacements. Several different choices for the missing move reproduced all previous panels. The learner needed a measurement on which those explanations disagreed.

In 119 the three classes are indexed by the observed moves of the fully identified command. Let $u,v$ denote two moves established on the incomplete command. Let $D$ be the 168 nonzero displacements in the radius-six window. Consider every distinct ordering of $(u,v,d)$ for $d\in D$. There are $166\cdot 6+2\cdot3=1{,}002$ assignments. The second term allows two classes to share a move. Repeated moves matter because a third distinct direction might not exist.

For each class, discard a displacement if any grain of that class departed without its proposed destination changing from empty to occupied, or if that destination filled while the grain stayed. Under these rules a proposal at a newly filled destination must have been the unique sender. Next replay the panels exactly. The [independent audit](../../binary/replay119.py) checks all 1,002 assignments directly by flat proposal counts, including those the fast filter rejected.

In the designed geometry, the two hidden classes have a known horizontal shift and a potentially different one. A horizontal move is blocked on the row panels. There are eleven other nonzero horizontal shifts. Both assignments of the two distinct shifts are possible, and so is using the known shift for both classes. This gives $2\cdot11+1=23$ target explanations. The [118 diagnostic](../../binary/omission118.py) had imposed a stable class pairing and distinct shifts, reducing the same ambiguity to eleven.

This is a conditional family. It assumes the full command fixes all three classes, that both commands use the same partition on the target, and that the known displacements still occur. If those assumptions or the movement law change, a unique survivor need not be correct.

## Predicting the answer partition

For a candidate board $q$ let $f_q(m)$ be the entire next board under map $m$. Before observing the world the learner groups the remaining maps $M$ into sets

$$
B_y(q)=\{m\in M:f_q(m)=y\}.
$$

The number of ordered pairs still indistinguishable after this intervention is

$$
L(q)=\sum_y |B_y(q)|^2.
$$

Under a uniform prior over the surviving maps, the expected number left after the answer is $L(q)/|M|$. The pair count itself requires no prior. A single isolated grain is translated by the displacement of its class. Every origin in a class gives the same partition up to a translation, so one representative suffices for ranking.

For a grain in either ambiguous class there are eleven singleton answers and one answer shared by twelve maps. The two classes tie. The safe policy breaks that tie by computing the same score on the subset favored by source witnesses. It **keeps all 23 target explanations** until the observed landing selects a set. If the grain makes the familiar move, a second question can still be essential. The familiar move is consistent both with a genuine merger and with a switched assignment hiding a different move elsewhere.

A board containing one grain from each ambiguous class can distinguish all 23 possibilities at once if their two sets of possible landing sites are disjoint and initially empty. The pair policy checks this condition and verifies the complete response partition. A solitary grain has only twelve possible landings here. Two grains are therefore necessary for guaranteed identification in a single observation of this type. An adaptive policy can sometimes stop at one.

This extends the project's [comparison of observations by the distinctions they preserve](../117-groups/math.md). In this example the alternative maps form a finite family with asymmetric response classes. No binary linearity assumption is needed. The model explicitly predicts what would occur under each explanation. Only the physical observation selects the answer class.

## A long plan without a complete tree

The search keeps exact boards for its retained prefixes. Each node's two children are computed using a lookup table compiled from the [110 graph](../110-probes/summary.json). The [local rule check](../../binary/certify118.py) is required before using a probabilistic approximation of its movement law.

For the remaining unknown commands, let $p_i$ be the estimated probability of a grain at site $i$, $e_i$ be one on a non-obstacle and zero otherwise, and $r_b(i)$ be the inferred destination under command $b$. For each command and sender set $j=r_b(i)$ and use the flow

$$
F_{b,i}=\tfrac12 p_i (e_j-p_j)
\prod_{\substack{k\ne i\\r_b(k)=j}}(1-p_k).
$$

The factors account for choosing the command, having a grain, finding an empty destination and avoiding every rival. Propagate

$$
p'_j=p_j-\sum_b F_{b,j}+\sum_b\sum_{i:r_b(i)=j} F_{b,i}.
$$

Every outflow appears once as an inflow. This conserves total expected grain count and respects obstacles. For a known board the first projected step is the exact average over the two commands. At later steps the mean-field approximation multiplies marginals as though different sites were independent. Shared commands and collisions create correlations, so these later probabilities can be wrong.

At each depth use the squared distance from the projected grain probabilities to the goal's grain indicators. This ranks prefixes by how well their average continuation resembles the goal. It does not give the probability of an exact solution. At the final step compare exact boards directly. A correct map gives an exact prediction of the chosen program even if search discarded a better one.

For depth 24 and width eight the numbers of exact children per layer are 2, 4, 8, then 16 for each of 21 levels. This costs 350 exact transitions. Multiplying the cost at each depth by the number of remaining steps gives 3,662 projected updates. Only the final 16 candidates have length 24. The method has no guarantee of finding an existing solution.

## What should stay predictable over time?

[Experiments 068–069](../../binary/HORIZON-RESULTS.md) measured the effect of history on an entire path. Section 4.6 of Yann LeCun's [2022 position paper](https://openreview.net/pdf?id=BZ5a1r-kVsf) discusses representing plans at several levels of detail over different timescales. This project can test a narrower question with its existing predictor. Which details of the forecast carry information about a particular action as the horizon increases?

Give both possible first actions the same initial board. Forecast their consequences with the later commands unknown. Average each forecast over non-overlapping squares of side $s$ with the linear operator $P_s$. Let $p_0,p_1$ be the two forecasts, $m=(p_0+p_1)/2$, and $y$ a measured endpoint. The two squared errors differ by

$$
\|P_s(y-p_0)\|^2-\|P_s(y-p_1)\|^2
=2\langle P_s(y-m),P_s(p_1-p_0)\rangle.
$$

A positive difference favors action 1. The only part of the prediction that can change that decision is the difference between the two forecasts. An accurate prediction of a pattern shared by both actions can improve density forecasts without helping decide which action led to the goal. At the extreme, the whole board's grain count is perfectly predictable forever and identical under both actions.

For that reason we measure two things separately. First, how much squared prediction error is removed relative to distributing the starting grains uniformly over unblocked cells, using the same averaging operator on the reference and forecast. Second, how often the closer forecast identifies the first action. A further reference replaces both predictions by their average. All three views are computed from the same forecasts. This pooling experiment tests retained information. A model that learns separate transition rules at multiple time intervals would be a further step.
