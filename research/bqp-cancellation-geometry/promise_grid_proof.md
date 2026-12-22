# Deciding the grid without retaining every residual function

**Result.** For the masked square-grid circuits in the [previous lower bound](residual_summaries_proof.md), the decision entry point determines the promised label in a linear scan of the gates (polynomial bit cost in the encoded input). It works on every side length, either output polarity, and arbitrary wire relabeling. The stronger result for the bare edge parity is a classification of all sizes: sides 1, 2 and 3 give NO, their complements give YES, and both polarities at every side at least 4 lie strictly inside the promise gap.

There is also an order-independent guarantee for a larger class. Any quadratic parity on independent bits with probabilities in [1/4,3/4] has a deterministic inverse-polynomial additive approximation. The same holds for a conjunction of polynomially many such guards on the same bits when their independent source laws are efficiently recovered as below. One proof uses the *same cut rank* that previously lower-bounded exact table size. A wide cut bounds the parity's contribution to the decision; a narrow sequence of cuts permits exact evaluation. There is no grid-shape hypothesis for this theorem.

## The original promise is visible at the output

The grid has independent products z_v=a_v b_v on the vertices. Let Q be the XOR of z_u z_v over edges. With fresh independent fair bits U,V, its output is QUV or its complement. The first has probability at most 1/4. The complement has probability at least 3/4. The proof needs only the event inclusion {QUV=1} ⊆ {U=V=1} and the joint fairness of U,V. It would even allow Q to depend on those bits.

The [gate reader](joint_pattern.py) peels an optional output complement and the final conjunction of fresh zero-target Toffolis. Scan the remaining prefix for required factors whose only target write is a single Hadamard. Before that write each is zero, even if used as a control. At the write it becomes a fresh fair bit. Later use solely as a computational-basis control preserves the joint diagonal probabilities of the selected factors. Other unitaries on the remaining wires do so as well. Thus k distinct selected factors all equal one with probability 2^(−k), including when they have become entangled with other wires. Repeated factors count once. A later write disqualifies that wire. The new decision entry returns this bound without compiling the grid or enumerating any of its inputs.

The earlier exact-width lower bound concerns reproducing the *bare* parity on every completion. Another earlier [project result](pinned_quadratic_proof.md) already reduced a coherent layout to the same Bernoulli(1/4) graph parity and applied a fixed-degree generator to any underlying graph. On fair seeds the bare parity has degree four. General polynomial-time approximation of that bare family consequently predates this work. Here we add an output certificate, a strict all-size classification for square grids, and a direct bound for large cuts under independent, possibly unequal biases. [Viola's fixed-degree generator](https://www.cs.columbia.edu/~viola/papers/d.pdf)

## What the grid does before masking

For an induced bipartite patch write its bits as X,Y and its edge matrix as A over GF(2). Condition on all exterior bits. Every crossing edge adds an affine term, so the conditional sign mean, up to a global sign, is

$$
M_{u,v}=\mathbb E(-1)^{X^TAY+u^TX+v^TY}.
$$

Suppose the patch bits are independent with probabilities at most 1/2. **For every pair of boundary terms, |M_{u,v}| ≤ M_{0,0}.** To prove it, average first over Y. Each factor is either 1 or 1−2Pr[Y_j=1], hence nonnegative. Taking absolute values lets us drop the X sign, giving |M_{u,v}| ≤ M_{0,v}. In that last expression average over X first. Again all factors are nonnegative; dropping the Y sign gives M_{0,v} ≤ M_{0,0}. This is uniform in the exterior assignment. Averaging it proves an upper bound on the absolute sign mean of the whole graph. A purely bilinear patch that covers all edges gives the exact mean.

The solver recovers the independent singleton laws from the [triangular gate definitions](residual_summaries.py). It selects a minimum-degree vertex and takes its radius-four neighborhood, verifies bipartiteness, and sums the smaller color class if it has at most six bits. For an open square grid of side m≥3, every minimum-degree vertex is a corner. At m=2 any vertex works. Gate or neighbor ordering does not change the patch type.

At m≥4 the smaller color class has six sites. In corner coordinates their order can be taken as (0,1),(0,3),(1,0),(1,2),(2,1),(3,0). At m=4 the opposite color has seven sites; at m≥5 it has nine. For a six-bit word x let d(x) count the opposite sites seeing an odd number of selected neighbors. Independent Bernoulli(1/4) inputs give the exact untwisted patch bias

$$
B = 4^{-6}\sum_{x=0}^{63}3^{6-|x|}2^{-d(x)} .
$$

For a reproducible integer evaluation, let h be the number of opposite sites. The row below lists Σ_{|x|=j}2^(h−d(x)), from j=0 through 6. The denominator after weighting is 4⁶·2^h.

| Side | h | Integer row | B |
|---|---:|---|---:|
| 4 | 7 | 128, 112, 196, 256, 304, 112, 32 | 36605/131072 |
| ≥5 | 9 | 512, 320, 544, 536, 472, 176, 32 | 32147/131072 |

Both B are strictly below 1/3. The acceptance probability of either bare polarity lies in [(1−B)/2,(1+B)/2], strictly inside (1/3,2/3). The exterior may contain arbitrarily many gates. For m≤3 the whole grid fits and the unflipped probabilities are respectively 0, 9/64 and 1191/4096. The side-one zero parity can also be recovered directly as a constant guard. In particular a large bare grid does not supply a promised YES or NO instance; the solver can certify GAP when asked.

## A wide cut makes a quadratic sign small

Let F be any quadratic Boolean polynomial on independent coordinates with marginal probabilities in [1/4,3/4]. Split the coordinates at any cut. Let C be the binary matrix of the quadratic coefficients that cross it, of rank r. Then

$$
\left|\mathbb E(-1)^F\right| \le (15/16)^r.
$$

1. Take an invertible r×r minor. Condition on all bits outside that minor. The remaining phase has the form f(X)+XᵀCY+g(Y), with the minor as its cross matrix. This allows arbitrary within-side interactions and linear offsets.
2. Each retained bit of probability p can be generated by choosing independently with probability 1/2 to use a fresh fair bit, and otherwise using an independent bit of probability 2p−1/2. On the column side keep the coordinates assigned the fair option. Their index set J has independent inclusion probability 1/2. Its columns are independent. Choose |J| pivot rows for these columns *before looking at the row flags*.
3. Keep the pivot rows that also took the fair option, say s rows. Fix all remaining coordinates except these rows and the J columns. The surviving s×|J| cross matrix D has row rank s. Its fair sign mean has magnitude at most 2^(−s/2). Indeed, averaging over the columns gives the normalized Walsh transform of the column-side sign at frequency Dᵀx. These frequencies are distinct as the rows x vary. Cauchy–Schwarz and Parseval bound the row average by the square root of 2^(−s) times at most one.
4. Since 2^(−1/2)≤3/4, the conditional bound is at most (3/4)^s. Averaging over the row flags gives (7/8)^|J|. Averaging over the column flags gives (15/16)^r. The bound survives averaging over every fixed exterior value.

For tolerance ε, compute the maximum cut rank in the [gate-derived order](residual_summaries_proof.md). If (15/16)^r ≤ ε, use zero as the sign estimate with that certified radius. Otherwise r < log(1/ε)/log(16/15); the previous residual theorem bounds every table in this order by 2^(r+1) = poly(1/ε). Evaluate the mean exactly. An optional second interaction order can give a stronger damping bound or a smaller exact table. This dichotomy is why no search for an optimal order is needed. The polynomial can have a large exponent in the precision parameter. This is a guarantee of total work, not a claim that exact low-rank tables will always be small in practice.

For many guards, use the [existing weighted list of parity masks](joint_pattern_proof.md). Its weights are nonnegative and sum to one. For a target of true mass p, the exact target-signed aggregate A satisfies p≤A≤p+η(1−p), where η is the mask leakage. If the approximate aggregate is a with weighted sign-error radius e, then [max(0,a−e−η), min(1,a+e)] encloses p. Take η≤1/(2D) and per-mask error at most 1/(4D). The resulting width is at most 1/D. A width at most 1/4 decides every promised case, including the promise endpoints. Source preprocessing uses the previous component reader: each visible group must expose one independent bit and computing its law must fit the specified local budget. Each grid vertex costs four local seed assignments. The sign bound applies to the *physical guard distribution*; it supplies no bound for an arbitrary signed path representation of an interfering quantum circuit.

## Implementation and checks

Use `shared_value_messages.decide(gates, output)` for a promise-first result. It first tries the output mask, then a local patch for a single guard, then the cut-rank interval when its source conditions hold. These shortcuts may return a wider probability interval once the promise label is fixed. The probability-oriented `solve` keeps earlier successful results and checks this certificate on previously unresolved inputs. The tighter 1/D width above is the guarantee of the rank interval itself; the mask or patch may decide sooner.

The [checks](promise_grid_checks.py) permute wire initialization and independent gate order, exercise both output polarities, and compare with an independent integer transfer over grid rows through side six. Masked decision was checked through side 128 (16,384 product sites), with compilation of the parity disabled in that check. The local result was checked through side ten. A rank-48 matching gate circuit was decided to be in the gap with exact residual expansion disabled; its independent true sign is (7/8)^48. Additional checks cover unequal biases, within-side terms, all 64 affine twists on a six-vertex patch, overlapping guards, and a nonexact finite-field mask schedule.

The [correlated-block extension](correlated_rank_proof.md) replaces individual bit independence by a gate-checked condition on local joint laws, and permits a shared fair seed whose two branches meet the condition.

[Promise certificates](promise_grid.py) · [Gate entry](shared_value_messages.py) · [Checks](promise_grid_checks.py). Run `python promise_grid_checks.py` from this directory.
