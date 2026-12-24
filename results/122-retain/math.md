# 122 · What the separate model actually learns

The [trainer](../../binary/train122.py) builds a table of candidate partial plans from the log-loss planner in [121](../121-disagreement/report.md). The [ranker](../../binary/ranker122.py) fits a small logistic regression to those rows. The [planner](../../binary/scope_retain.py) can load the result without fitting any component again.

## A decision with a known answer

Let $b_1,\ldots,b_H$ be the commands that generated a training goal. For any candidate $c$ at step $t$, the label $y_c$ equals one exactly when $c=(b_1,\ldots,b_t)$. This is observable during training because we can generate a goal ourselves. The task at inference supplies just the goal and starting conditions. A different program may also reach that goal, so the label does not completely describe which plans could succeed.

After eight prefixes survive, their two possible next commands give 16 children. The first such decision is at step four. The final decision uses exact Hamming error, so each training goal has $H-4$ fitted decisions. There are 80 worlds with one 16-step and five 24-step goals each. This gives $80(12+5\cdot20)=8{,}960$ decisions and $143{,}360$ candidate rows. The training trajectories always follow log loss, even after an error.

| Generating prefix at that decision | Decisions |
|---|---:|
| In the eight survivors | 8,034 |
| In the eight discarded candidates | 59 |
| Already absent from the candidate set | 867 |

The final row matters because the search can be wrong about every available option. Exactly 59 of 71,680 discarded examples were positive. They are rare, and we want to learn something about the alternatives on those particular decisions. We weight **all 16 rows** of a first loss eightfold. Otherwise each row has weight one. The survivors-only comparison uses the same decision weights for the rows it sees.

## From evidence to a score

Let $q_i$ be the projected probability of the desired occupancy at site $i$. The original score sums $s_i=-\log(\max(10^{-6},\min(1,q_i)))$. The ranker also sees squared errors, a second log score with a horizon-dependent floor and information about how concentrated the surprise is. For example, $\sum_i\max(0,s_i+\log(0.001))$ counts only the excess penalty from events below 0.001. We include projected variance, current board mismatches, the count of nonpositive probabilities, relative ranks and four parent measurements.

For a continuous feature $v$, the input is $(v-v_{(8)})/\max(1,\mathrm{SD}(v))$ within that decision, with $v_{(8)}$ the eighth smallest value. Ranks instead count strictly better scores divided by eight. The binary rejection feature is one when **at least eight children have strictly smaller log loss**. At tied scores this can differ from an actual rejection by word order. Search always uses the true tie rule.

Let $x$ contain the 15 inputs and $h=(\min(20,\max(1,H-t))-10)/10$. Form the row $a=(1,h,x,hx)$. Using $\sigma$ for the logistic function, the fitted logit is $z=a\beta$ and the training objective is

$$
\sum_c w_c\left(\log(1+\exp(z_c))-y_c z_c\right)
+\tfrac12\beta^\mathsf{T}R\beta .
$$

The diagonal penalty is 0.01 on the intercept and 16 elsewhere. With $p=\sigma(A\beta)$, $W=\mathrm{diag}(w)$ and $D=\mathrm{diag}(w p(1-p))$, each fit step solves

$$
(A^\mathsf{T}DA+R)\Delta=A^\mathsf{T}W(y-p)-R\beta,
\qquad \beta\leftarrow\beta+\Delta .
$$

Only the 32 coefficients change in the full fit. That is 256 bytes as 64-bit floating-point numbers. The [JSON](model.json) includes two control fits, metadata and readable decimal encodings. The original graph, routing data, projection and search have their own costs. These weights rank alternatives. Class weighting, correlated rows and changes to the search distribution mean raw logistic outputs should not be treated as calibrated success probabilities.

## Why an addition can preserve a success that a replacement loses

Let $\hat e_0$ be the old plan's predicted number of incorrect goal cells and $\hat e_1$ the add-on's. Use the original plan immediately if $\hat e_0=0$. Otherwise try the second planner from the same starting board and switch only if $\hat e_1<\hat e_0$. This selector uses no simulator feedback. With exact endpoint forecasts the selected actual error is $\min(e_0,e_1)$. In particular, no original exact success can be lost. With forecasting errors the guarantee no longer follows. The extra pass costs real work.

The preservation rule was designed into the system. Discovering a useful plan that the other searches missed and anticipating a future failure are separate questions. The [warning test](../../binary/warning122.py) records the strongest fitted logit on the old search's eight survivors at step eight, before that search commits to its remaining 24 commands. It scores how often a future success outranks a future miss with ties worth half. One goal per world enters this comparison. The labels for the retrospective still-alive subset never enter the warning score.

## Use the fitted component

With the repository's binary directory on the Python path and inferred routes for the current layout, the same starting conditions support both modes.

~~~python
import scope_retain as study

graph = study.previous.design.frozen()
planner = study.Planner(graph, routes, start, study.load_model())
plan, passes = planner.protected(goal, depth=32)
word, forecast = plan.word, plan.prediction

# Inspect either search separately or detach the module entirely.
candidate = planner.plan(goal, 32, ['learned'])['learned']
original = study.Planner(graph, routes, start, None).plan(goal, 32, ['log'])['log']
~~~

Here start and goal are the project's 48 × 48 boards. Routes hold one destination address per site for each command. A caller must still infer these addresses on a new layout. The caller does not pass the generating sequence to any planning method.
