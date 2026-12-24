# 124 · Choosing a retry from a completed search

[Protocol](protocol.md) · [Training pairs](training.json) · [Timing fit](../../binary/train124.py) · [Search code](../../binary/beam124.py) · [Precision audit](precision.json)

## What the second search can see

The original planner extends each command prefix with both actions and retains up to eight children. Each child is ranked by a log loss computed from projected site occupancy at the goal horizon. The last decision uses Hamming error on a fully predicted board. Ties favor the smaller command word. See [123](../123-outcomes/math.md) for the earlier retry.

At nonterminal step $t$ store two numbers. The first is the difference between the worst and best retained losses, multiplied by 16, rounded to the nearest integer with ties to even, and capped at 65,535. The second counts distinct parents among the survivors. A large gap indicates that the first candidate looks much better than the last survivor. A low parent count means the search has concentrated on a few earlier prefixes.

The original search **finishes** before the timing decision. Its Hamming error is predicted by the graph. The timing rule can inspect a four-step window from $t-2$ through $t+1$ on that original path. It cannot observe the result of the intervention before choosing it. The [planner](../../binary/scope_guard.py) receives the graph, inferred routes, start, goal, horizon and fitted parameters. The simulator and generating word stay outside it.

## How much memory does the trace use?

The array uses an unsigned 16-bit gap and an unsigned eight-bit count. The code builds this packed trace and decodes it to Python lists for scoring and replay. The predicted endpoint error already exists for the retry decision. It would take another two bytes if carried with the trace.

| Horizon | Trace samples | Packed trace | Including predicted error |
|---|---:|---:|---:|
| 8 | 7 | 21 bytes | 23 bytes |
| 16 | 15 | 45 bytes | 47 bytes |
| 24 | 23 | 69 bytes | 71 bytes |
| 32 | 31 | 93 bytes | 95 bytes |

For a more practical estimate, on the scoring installation of CPython 3.12.16, summing the sizes of the outer decoded list, each two-item row and each referenced integer gives 1,016, 2,104, 3,192 and 4,280 bytes respectively. This counts shared small integers once per reference, so it overstates their incremental cost. It excludes the confidence dictionary and transient work during packing. To reproduce the estimate for a 32-step goal, run this with the repository's Python modules on the import path.

~~~python
import sys
import beam124

trace = beam124.decode(beam124.SAMPLE.pack(999, 5)*31)
print(sys.getsizeof(trace)+sum(sys.getsizeof(r)+sum(map(sys.getsizeof, r)) for r in trace))
~~~

Only the trace for the current goal is needed by a deployed retry. Python lists, object headers, the full evaluation record, the graph, routes and board workspace add memory beyond these payloads. The [model JSON](model.json) is 764 bytes and includes two timing fits, fixed steps and development evidence. The two sets of 16 coefficients would occupy 64 bytes together at signed 16-bit precision.

## Learn relative timing within a goal

For each of the 84 historical goals we have 16 eligible intervention times, $t=4,\ldots,19$. The [collector](../../binary/collect124.py) reuses the exact one-step choices from 123, verifies them against the simulator, and completes the paired two-step alternatives. Each branch record contains the intervention step, number of changed slots in the next decision, and the one-step word, one-step error, two-step word and two-step error. The associated trace belongs to the original log search.

Let $e_0$ be the original error and $e_t$ the error after a particular intervention. Both refer to the completed board. Each target is

$$
y_t=4608(\mathbf{1}_{e_t=0}-\mathbf{1}_{e_0=0})+e_0-e_t.
$$

An exact hit has priority over any reduction in partial error on a 2,304-cell board. The [feature vector](../../binary/trace124.py) $x_t$ has 16 integer entries bounded in magnitude by eight. It includes distance from step seven, proximity to steps five, nine and thirteen, local changes in gaps and parent counts, and interactions of timing with horizon and predicted final error. Gap changes use a signed relative contrast. If both gaps vanish, the contrast is zero. Otherwise its magnitude is the integer part of eight times their absolute difference divided by the larger gap.

Fit separate coefficients for one and two steps. Minimize

$$
\sum_g\sum_{i<j}\left[(x_{gi}-x_{gj})^\top\beta-(y_{gi}-y_{gj})\right]^2+8192\|\beta\|_2^2 .
$$

The original error and any constant feature cancel within a goal. The magnitude of the original predicted error therefore enters through interactions with the local evidence. Pairwise fitting gives equal numbers of comparisons to each goal. The 10,080 pairs are correlated. Only worlds serve as independent units in the main experiment.

### An exact shortcut

For $n$ rows of features $X$ and another matrix $Z$ with the same number of rows, expanding the products gives

$$
\sum_{i<j}(x_i-x_j)(z_i-z_j)^\top
= nX^\top Z-(X^\top\mathbf{1})(Z^\top\mathbf{1})^\top.
$$

The [trainer](../../binary/train124.py) uses $Z$ containing the feature columns and both rewards. One calculation supplies the Gram matrix and both right-hand sides without constructing all 120 pairs per goal. Each world contributes a small integer matrix. Subtracting that matrix removes every goal of a held-out world before refitting. The fixed control is also reselected without that world.

For this grid the largest possible absolute sum of a feature difference times a reward difference is at most $10080\times16\times13824$, below the signed 64-bit limit. Even the two terms on the right are individually bounded by $84\times16^2\times8\times6912$ for a feature and reward. The solve uses fraction-free elimination on arbitrary-precision integers, then rational back substitution. Positive ridge makes the system positive definite. Multiplying coefficients by 256 and rounding once gives integer scores. At deployment the highest score wins, with ties toward earlier steps.

## What the additional step guarantees

The first intervention promotes ranks nine through twelve and keeps ranks one through four. On the next decision each newly promoted parent has two children. Require at least one surviving child from each of these four parents. The other four slots stay open to every remaining child.

**The quota rule minimizes total log loss subject to those four constraints.** For any feasible set, replace a protected parent's selected child with its better child if that one is absent. This preserves every other parent's quota because children have unique parents. It never increases loss. Once the four best representatives are in place, the four cheapest remaining children give the best feasible total. Word order resolves ties deterministically.

This guarantee concerns one local selection. The chosen sibling can still be the wrong action for the final goal. A different useful parent can also lose its last surviving child. The [matched diagnostic](diagnosis.json) counts both effects and separately checks exact goals reached by any word.

## What rounding can change

The [independent check](../../binary/precision124.py) enumerates all training pairs, solves both systems by rational row reduction and compares exact and rounded timing decisions. It checks paid retries without feeding the result back into selection. With $w=\operatorname{round}(256\beta)$ each coefficient moves by at most half an integer unit. A sufficient condition that rounding preserves the winner $b$ is

$$
2w^\top(x_b-x_j)>\|x_b-x_j\|_1
$$

for every rival $j$. This follows from the triangle inequality. When the test is inconclusive the direct rational calculation still gives the exact comparison. This audit conditions on the quantized input trace. The older occupancy projection, log loss and the 122 ranking still use floating point. The trace uses a floating-point subtraction before rounding.

## Use the retry or remove it

With the repository's `binary` directory on the Python import path, use a previously inferred route table and a starting board. Each call below runs its own comparison.

~~~python
import scope_guard as study

graph = study.previous.design.frozen()
planner = study.Planner(graph, routes, start, study.load_model())
candidate, passes = planner.protected(goal, 32, retry='two')
matched, _ = planner.protected(goal, 32, retry='same')
ranker122, _ = planner.protected(goal, 32, retry='learned')
stop123, _ = planner.protected(goal, 32, retry='outcome')
detached = study.Planner(graph, routes, start, None)
original = detached.plan(goal, 32, ['log'])['log']
~~~

Each protected call runs log first. On a predicted miss it spends one full retry and adopts the result only for strictly lower predicted error. Use `candidate.word` for the selected commands and `candidate.prediction` for the forecast. The reported pass count is one or two.
