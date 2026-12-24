# 114 · Can a learner recognize a missing direction and choose one more observation?

Freeze this protocol and the code after the eight-world development pilot and before the full run. Score once on seeds 21400000–21400095. Save successes and failures. Use the [110 graph](../110-probes/summary.json) unchanged. The [113 planner](../../binary/scope_buckets.py) can schedule up to three displacement candidates. The learner receives the 13 × 13 search window and has no instruction to query until it has found three directions.

## Worlds and budgets

Randomize three distinct directions per command as in 112. Keep directions fixed within a world. Give the learner eight ordinary one-step transitions per command on the source layout. On 72 worlds collapse material 2 into material 0, then put material 2 in a uniformly located toroidal square of area 1, 4 or 16 cells, with 24 worlds per area. On the other 24 worlds keep an ordinary source as a negative control. Use a new ordinary target layout with independent region placement, where the rare material typically covers about one third of the board.

Each policy gets four target transitions per command. The target boards visit every origin exactly once. If a design needs three boards, split its first color into two disjoint parts. With fewer than two known directions use four row groups. Compare six policies on identical worlds.

| Policy | Direction evidence | Extra source observation |
|---|---|---|
| Active | Moving and stationary grains | One isolated grain at a site that rules out all known directions, only on an alarm |
| Random | Same evidence and same alarm | One isolated grain at a uniformly sampled previously occupied site with multiple viable directions |
| Fixed | 112's departure intersections | None |
| Passive | Moving and stationary grains | None |
| Pooled | Passive, plus a single offset common to all contradictory sites if unique | None |
| Supplied | Correct unordered directions, without a target layout map | None |

The supplied diagnostic is charged the same nominal base observations. The two query arms choose their sites before either sees the response. No method uses the result of another arm's query. Querying is limited to one transition per command. The experiment measures whether choosing the site matters under this resource limit.

## Inference

Let D(s) be the times a grain departs from s, O(s) the times it is present, and A(z) the times a previously empty z gains a grain. Keep displacement d at s exactly when

~~~text
D(s) = O(s) ∩ A(s + d)
~~~

This is necessary for the true link. A departing grain fills its destination. If a stationary grain had aimed at a newly filled site, it would either have moved or caused a collision that cancelled the arrival. A surviving offset may still be wrong. A singleton certifies a direction, and K is the union of all such singletons.

If an observed origin has no surviving direction in K, it must use an unrecognized displacement. Choose the contradictory origin with the largest remaining set, breaking ties in row-major order. This maximizes the entropy of the isolated answer under a uniform prior over the site's remaining options. Novelty follows from the disjoint sets alone. Pooled inference assumes all contradictions have the same missing explanation and is a comparison only. No contradiction leaves the question open.

Score targets with the nearest-signature decoder of 111. Call a link accepted if exactly one candidate gives a perfect match. A guess with no unique exact match still contributes to forecasts and total errors. With no directions, use the first window offset as an unaccepted fallback. All methods lock two complementary self-fed paths of 32 steps before scoring. An exact path requires every cell at every step.

## Decision

Pool the three equally sized rare conditions for the primary decision. Report each separately. The paired unit is a world. Compute gains from the mean of the two command successes, mean of the two path indicators, or the fraction of all links wrongly accepted within a world. A supported gain exceeds twice its paired standard error. These are decision rules for this study, without a multiplicity correction.

Require all the following.

- At least 72 incomplete command sets after passive inference, activity of at least 5%, and at least 50 crossings and 50 collisions per world on average.
- Equal active and random query counts within the limit. Detect at least 80% of incomplete sets, with no false alarms and a new direction on every active query. No missing sets or alarms in the ordinary-source control after passive inference.
- Active recovery of at least 90% of complete direction sets, no spurious directions, at least 90% link acceptance coverage, at least 75% exact paths and at least 80% on all five motion and event measures.
- Supported gains in direction recovery, exact paths and fewer wrongly accepted links over fixed, passive and random. Report the pooled comparison separately.
- Zero wrong links and all paths exact with the supplied directions.

The truth labels are used for evaluating the decisions and the supplied diagnostic. The numerical thresholds concern these deterministic synthetic worlds.
