# Adding two fair bits to expose decision evidence

**Result.** Every promised circuit admits a constant-overhead expansion in which the acceptance probability is preserved and the collision probability of a three-bit output distinguishes NO from YES by a constant gap. For fair-seed reversible circuits, every expanded NO has a useful input pairing in an explicit polynomial-size list. Evaluating the pairs is provably polynomial for a class recognized from gates. Pricing one specified pairing on unrestricted fair-seed circuits can already encode the original decision. This identifies which part of the expansion buys a guarantee and which part still needs a theorem.

## Universal expansion

Retain the source output B and introduce two independent fair bits U,V. Report three guard values

$$
Y=(B,\;1+(1+B)U,\;1+(1+B)V)
$$

with binary arithmetic. The expanded measured output is their AND. If B=1, the label is 111. If B=0, the four labels beginning with zero are equally probable. The output probability is exactly p=Pr[B=1], regardless of the source's final state. For a quantum source the construction uses fresh Hadamards and computational-basis controlled flips, retaining the old output and all source wires. Distinct source basis labels are never identified, so this conclusion applies in the presence of interference within the source as well.

The [generator](pairing_evidence.py) adds ten native gates and six wires (two fair tags, two guard targets and two AND targets). For two independent executions, the probability C of identical guard vectors is

$$
C=p^2+(1-p)^2/4.
$$

For p≤1/3, convexity bounds C by its larger endpoint value on [0,1/3], namely 1/4. For p≥2/3, C≥4/9. Thus even three-bit collision with this gap contains the original promised decision via a deterministic linear-time construction. A universal efficient classical estimate with error strictly less than 7/72 would suffice. The expansion alone gives no efficient method to evaluate C on arbitrary gates. Indeed, flipping just the first tag changes its guard precisely when B=0; the weight of that particular pairing is already 1−p in the fair-seed setting.

## A worst-case pairing guarantee on original fair seeds

Write Y(x) for the output vector on a uniform seed string x of length n, as is legitimate after distinct fresh Hadamards followed by reversible classical gates. Let p_y=Pr[Y=y]. For any input shift d, put c(d)=Pr[Y(x)=Y(x+d)]. A nonzero shift pairs seeds with no fixed points. If two labels differ, at least one endpoint misses any specified target. Hence its mass is at most (1+c(d))/2. Counting a whole vector mismatch once avoids double-counting failures shared by several guards.

Let S be the explicit seed-shift multiset from the project's [finite-field construction](joint_pattern_proof.md), with nontrivial character means in [0,ε]. Its size is O((1+n/ε)²); exact uniform enumeration is used only when cheaper. Take the indicator f_y of label y. Uniform Fourier orthogonality gives its autocorrelation at d as the sum of squared normalized Fourier coefficients times the characters of d. Summing over y, the constant coefficient contribution is C=Σ p_y². The remaining squared coefficients sum to 1−C by Parseval. It follows that

$$
C\le \mathbb E_{d\in S} c(d)\le C+\epsilon(1-C).
$$

This part holds for **every** function of uniform bits, regardless of gate count or degree. In particular, C≤1/4 after expanding a promised NO, so for ε=1/32 at least one listed shift has c(d)<1/3. Its disagreeing pairs certify more than one third of the seeds as misses. The argument proves the listing cost without pricing the entries. It gives no classical seed interpretation to a general interfering quantum circuit.

## A gate-computable class of chunks

The [pairing solver](pairing_evidence.py) uses the existing gate reader to remove an optional complement and peel off a final fresh-target conjunction. The [bounded-degree forward reader](cancellation_geometry_v45.py) extracts the required guard polynomials on the original fair seeds. Every retained wire in this prefix must have Boolean degree at most four. For each guard the solver first tries single-bit directions whose derivative has degree at most two; the [exact quadratic kernel](cancellation_geometry_v16.py) supplies the mass of disagreement. For the preceding nonlinear-selector family, flipping its private bit u toggles the guard whenever A=1, which has probability 3/4. This first stage certifies a rejection mass of 3/8 on every size of that family. At most n directions are tried per guard.

If all requested guards have degree at most three, all their derivatives along any fixed shift are quadratic. We can then price the *whole-vector* equality rather than sum one-bit answers. Let T be a small-bias multiset on the r guard indices, and let Q_s denote the XOR of guards selected by s. Compute

$$
A_d=\mathbb E_{s\in T}\mathbb E_x(-1)^{Q_s(x)+Q_s(x+d)}.
$$

The exponent is quadratic in x and one exact quadratic sum prices each term. On equal labels the mask sign is always one. On unequal labels its mean over the finite-field masks is between zero and η. Therefore c(d) ≤ A_d ≤ c(d)+η(1−c(d)). Both multisets can be chosen with bias at most 1/D. Average A_d over S to obtain A. If η and ε denote the actual output- and input-mask error bounds, then

$$
C\le A\le C+\lambda(1-C),\qquad \lambda=1-(1-\epsilon)(1-\eta).
$$

This supplies a rational collision interval of width at most 2/D with O((1+nD)²(1+rD)²) quadratic sums. Guard extraction, mask construction, quadratic elimination, and exact rational accumulation all have polynomial bit cost in the gate input length and D under the stated degree conditions. Each shift and mask has polynomial bit length. At D=32 and C≤1/4 the average upper bound A is at most 1/4+2/32<1/3, so scanning the list actually finds a certifying shift. Neither the proof nor the implementation assumes independent guards.

The algorithm can also exploit A when no single tested shift gives a sufficiently strong bound. Every target mass p_t satisfies p_t²≤C. The elementary inequality (p_t−2/3)²≥0 gives the rational upper bound p_t≤1/3+3A/4. With inverse-polynomial slack below C=4/9, polynomial precision suffices to rule out YES. The solver keeps the strongest sound bound from these calculations. In particular the constant-gap NO result applies whenever the **expanded** gate list meets the extraction and derivative hypotheses. Expansion need not preserve a low degree on an arbitrary source.

## Why price and orientation cannot be omitted

**A known pairing can have an expensive unknown weight.** For any requested Boolean circuit f on fair seeds, compute a guard g(x,z)=z f(x) with one fresh fair bit z and a Toffoli into zero. The derivative for the publicly specified shift that flips z is exactly f(x). Thus pricing its disagreement probability is pricing the source acceptance itself; even an additive estimate with error strictly below 1/6 decides the original fair-seed promise. This reduction concerns arbitrary fair-seed circuits. For unrestricted quantum sources the three-bit collision reduction above already shows where the original quantum decision can reside.

**Unlabelled evidence can hide which side is large.** On three fair bits let F be their AND and G their OR. Their acceptance probabilities are 1/8 and 7/8. Yet G(x)=1−F(x+111), so for any list of directions the joint law of all differences G(x)+G(x+d_i) is exactly the corresponding law for F after translating the uniform center. The two functions even agree at 000 and 111. The construction extends to arbitrary widths by replacing each of the three bits by the parity of its own nonempty disjoint group of fair seeds. A final copy to the output lets both gate lists present a single guard to this reader. Its unexpanded difference-only calculation abstains in both cases. This rules out universal decision based solely on these unanchored difference laws. It imposes no lower bound on an algorithm using the actual gate descriptions or other labeled observations.

## Checks

The [checks](pairing_evidence_checks.py) compare the collision bounds with independently enumerated label distributions in both exact and finite-field modes, check the recovered shifts, exercise both labels of the nonlinear-selector family up to 64 guards, and verify the expansion with native statevectors, including a source with intervening interference. On four guards that each forbid a different disjoint pair of bits from being 11, failure events overlap on seeds that violate several guards. Each guard fails only 1/4 of the time, too little for its own certificate. The joint method returns NO with an upper bound 22009/49152, containing the exact 81/256. A two-seed AND copied to its output makes the unexpanded pairing solver abstain. After the ten-gate expansion it certifies NO with upper bound 5/8, and the exact collision probability is 13/64. The source is itself an easy quadratic; this demonstrates the effect of representation on this solver, not a new separation of complexity classes. These checks accompany the all-size proofs above.
