# 123 · How the stopping rule works

The planner faces a choice every time it keeps eight of sixteen prefixes. The experiment asks whether giving four slots to rejected candidates will improve the **completed** plan. The old planner stays available, and training the gate leaves the world model unchanged.

[Protocol](protocol.md) · [Gate](../../binary/fork123.py) · [Trainer](../../binary/train123.py) · [Planner](../../binary/scope_outcomes.py) · [Arithmetic check](precision.json)

## One controlled change

Write candidate ranks in ascending order of log loss, with ties resolved by the command word. The fixed intervention gives an eight-position bonus to ranks 9–16, breaking ties by the old order. In each tied pair the old survivor wins. This gives the order 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15, 8, 16. The first eight survive.

Both branches start with exactly the same parents and the same 16 children. One keeps ranks 1–8 and one uses the bonus. Both finish by the same log rule and choose the final word with the fewest predicted wrong cells. If the changed choice rejoins the old search, that still counts as a training pair. The resulting reward is zero when the error is unchanged. Only actual endpoints matter for training.

With $d$ total steps and the decision at step $t$, each branch has $d-t$ remaining steps. In this part of the search there are always eight parents. Writing $m=d-t$, each suffix costs

$$
16\sum_{j=1}^{m}j=8m(m+1)
$$

board updates. Each child costs one exact transition and one projected update per subsequent unknown command. The untouched log suffix is identical across all comparisons on a goal, so the trainer computes it once. The diagnostic simulator separately executes the locked words.

## Integer features and fit

The [training table](pairs.json) has one row per decision. Let $D$ be the four removed ranks and $A$ the four added ranks. For a candidate measure $z$ the feature

$$
C(z)=\sum_{a\in A}\sum_{b\in D}\operatorname{sign}(z_b-z_a)
$$

counts how often the added group has a lower value, minus how often it has a higher one. Ties contribute zero. A strictly increasing transformation of a column preserves the comparison. This discards information about the size of a gap. It also makes each feature an integer from −16 through 16.

| Columns in the fit | Definition |
|---|---|
| bias, early, late, long | Eight times the indicators for a constant, $t\le8$, $t\ge13$, and at least 16 steps remaining |
| siblings | Twice the change in children whose parent also occurs in ranks 1–4 |
| parent | $C$ applied to the prior parent rank |
| square, floor, extreme, surprise, variance, current | $C$ applied to the six [122 measures](../../binary/ranker122.py) after log loss |
| spread | Four times the number of distinct log-surviving parents minus 24 |
| edge | Twice the difference in parent rank at positions eight and nine |
| compatible | Twice the change in children of the top four parents |
| diversity | Four times the change in distinct surviving parents |

The switch can happen only once. Up to that point the previous parent order is exactly the original log order. No alternative-policy history enters the training features or the deployed choice.

Let $X$ contain the rows above. For actual board errors $e_0$ and $e_1$, the reward is

$$
y=4608\left(\mathbf{1}_{e_1=0}-\mathbf{1}_{e_0=0}\right)+e_0-e_1.
$$

The board contains 2,304 cells. Even the largest partial improvement has smaller reward than an exact rescue. All training goals had a forecast miss under log. The learned rule estimates an intervention's benefit in that population. It never learned the cost of changing a log success from these pairs.

The trainer solves

$$
(X^\top X+256 I)\beta=X^\top y,\qquad w_i=\operatorname{round}(256\beta_i).
$$

The ridge makes the matrix positive definite. The trainer uses exact rational elimination with arbitrary-precision integers. It rounds ties to even. The score $s=w^\top x$ is in units of 1/256 of a reward point. A second implementation uses a [rational LDLᵀ factorization](../../binary/precision123.py) and retains unrounded weights and waiting values throughout the reference calculation.

## When to spend the one change

An early change can alter every later candidate. A late one may arrive after the generating word is gone. For step $t$, use all training rows at that step to estimate a common value of waiting. The final option is to do nothing. Let $T=\min(d-1,19)$ and set $V_{T+1}=0$. Compute backwards

$$
V_t=\operatorname{round}\left(\frac{1}{n_t}\sum_i\max(s_{it},V_{t+1})\right).
$$

Switch at the first eligible step with $s_t>V_{t+1}$. Ties wait. For example, on a 32-step problem the threshold is 85,289 at step four, 63,144 at step eight and zero at step 19. The 24- and 32-step problems have the same threshold table. Their live scores can differ.

This recursion approximates optimal stopping by treating future offers as if they came from the same pooled training distribution, regardless of this goal's history. Offers on neighboring steps are related, and training reuses many decisions per world. The method has no guarantee of optimal timing. The experiment tests the rule on fresh worlds.

## Precision and storage

Each feature has magnitude at most 16. With the [published weights](model.json), the accumulator and every partial sum are bounded by $16\sum_i|w_i|=476624$. The largest coefficient magnitude is 7,661. The largest threshold is 85,289. Signed 16-bit weights and a signed 32-bit accumulator suffice for this particular fit. The implementation uses Python integers. For arbitrary signed 32-bit coefficients accepted by the loader the same bound is at most $2^{39}$, which fits a signed 64-bit accumulator.

The independent rational reference matched all 1,344 threshold comparisons and all 84 first-switch choices on the training rows. This covers the recorded feature vectors. It does not bound decision changes on new inputs. The JSON file is 1,001 bytes with metadata. The coefficients and three distinct threshold tables would occupy 160 bytes with 16-bit weights and 32-bit thresholds. This is a packed size calculation. The loaded Python objects, graph, inferred links, interpreter and search workspace take additional memory.

The new ridge calculation, rounding, score and stopping recursion use integers or fractions. The inherited mean-field projection, log and other losses, and the 122 comparator still use floating point. Only the added decision rule has been checked for integer arithmetic.

## Use, compare or remove the module

From a Python process with the repository's `binary` directory on the import path, supply a frozen graph, the two inferred route tables, a start and a goal. The planner receives no generating command word.

~~~python
import scope_outcomes as study

graph = study.previous.design.frozen()
planner = study.Planner(graph, routes, start, study.load_model())
candidate, passes = planner.protected(goal, 32, retry='outcome')
prior, prior_passes = planner.protected(goal, 32, retry='learned')
detached = study.Planner(graph, routes, start, None)
log_only = detached.plan(goal, 32, ['log'])['log']
~~~

Each protected call above is an independent comparison. Each first runs log and makes a second search only after a predicted miss. A tie in predicted endpoint error preserves the original word. Keeping 122 available matters because its earlier rescues need not transfer to a replacement. The [historical replay](legacy.json) checks both choices explicitly.
