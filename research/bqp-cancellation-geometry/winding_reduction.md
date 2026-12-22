# When can a circuit shrink without changing its winding?

[Winding theorem](circuit_winding.md) · [Reducer](winding_reduction.js) · [Checks](winding_reduction_checks.js) · [Results](winding_reduction_checks.log)

**Two rules work under explicit conditions.** Three independent cheaper tests can restore the full promise even when only their average is accurate. A second rule removes redundant fair controls by binary elimination and preserves the entire output probability. Both rules can stall on circuits of unbounded size. There is no proof of universal progress here.

## 1. What a reduction has to preserve

Use the all-zero H, X, CX, CCX model with one output. Write $p$ for the probability of one. NO means $p\le 1/3$ and YES means $p\ge 2/3$. The previous determinant loop is

$$
D_p(z)=1-p+pz,\qquad |z|=1.
$$

Its winding is zero for NO and one for YES. Its minimum distance from zero is $|1-2p|$. A single comparison only needs the correct side of $1/2$. For repeated reductions we require the new circuit to lie in the **same promised interval** and have strictly fewer gates.

If $p'$ satisfies that condition, $(1-t)D_p+tD_{p'}$ stays at least $1/3$ from zero for all $0\le t\le1$. This is a geometric interpolation between the original and finished circuits. It makes no assumption about implementing arbitrary real mixture weights. Intermediate trials may be inside the promise gap. The endpoint guarantee can be used repeatedly without accumulating a probability error budget.

## 2. How much can three trials repair?

For three independent repetitions with probability $q$, majority gives $M(q)=3q^2-2q^3$. Since

$$
M(q)-1/2=(q-1/2)(1+2q(1-q)),
$$

majority cannot repair a crossing of $1/2$. For a single winding test the worst-case sufficient bound $|q-p|<1/6$ has the same threshold before and after majority when substituting all three trials. Errors applied to the final amplified probability are a different model.

Majority can restore the full promise. Let $a_*$ be the unique root in $[0,1]$ of $M(a_*)=1/3$. Monotonicity and complement symmetry give the sufficient bound

$$
|q-p|\le a_*-1/3\approx0.053630.
$$

The cost for a trial of length $g$ is $3g+3$ gates. The final three CCX gates XOR the three pair products into a fresh zero bit. The result is majority, including on input 111.

### A sharp guarantee using only the mean

**Theorem.** Let three independent bits have possibly different success probabilities $x,y,z$. Majority preserves the promised interval of $p$ if

$$
\left|\frac{x+y+z}{3}-p\right|\le
\delta_*=\frac{2}{3\sqrt3}-\frac13\approx0.051567.
$$

There is no separate accuracy requirement on any individual trial.

**Proof.** The success probability is $G=xy+xz+yz-2xyz$. In the NO case the sum is at most $s=2/\sqrt3$. Each partial derivative is nonnegative on the cube, so it suffices to maximize at sum $s$. If one variable is zero, $G\le s^2/4=1/3$. If one is one, $G\le s-1<1/3$. At an interior extremum, equality of the partial derivatives implies $(y-x)(1-2z)=0$ and its cyclic versions. Either all are equal, giving $M(s/3)<1/3$, or two are $1/2$, giving $s/2-1/4<1/3$. Complementing all bits proves the YES case. ∎

**Sharpness under this information restriction.** Even a randomized decision rule observing just the three bits cannot uniformly improve this tolerance. For any larger tolerance choose $1/\sqrt3<u<2/3$ sufficiently close to $1/\sqrt3$. Take equiprobable NO and YES cases with $p=1/3,2/3$ respectively. Randomly permute $(u,u,0)$ for NO and its complement for YES. Each fixed permutation specifies independent trials. Both means meet the proposed bound. Averaging over permutations, the count distribution under NO is

$$
((1-u)^2,\ 2u(1-u),\ u^2,\ 0)
$$

and under YES it is reversed. Within a count all patterns have equal probability. Since $2u(1-u)>u^2$, the lowest average error is $u^2>1/3$, obtained by majority. At least one fixed case fails. The strict violations persist for nearby dyadic probabilities with the original probabilities moved inside their promised intervals. A rule that uses extra information about the gates is outside this lower bound.

## 3. Finding a replacement from gates

At a cut after a nonempty prefix, let $B$ be the suffix, and let $J$ append zeros on wires untouched by the prefix. The compressed output sign is

$$
F=J^\dagger B^\dagger Z_o B J,\qquad \operatorname{Tr}(\rho F)=1-2p
$$

for the actual prefix state $\rho$. The search does not compute $\rho$. It propagates $Z_o$ backward in the real Pauli convention $X^x Z^z$, using local conjugation on at most three wires per gate. On passing the first use of a wire it takes the zero-input matrix element. A surviving word has even $x\cdot z$ modulo two. The sweep stops when the merged expansion exceeds its cap.

Seek an average $T$ of three signed Hermitian Pauli words, allowing repetition and identity. If $\|F-T\|_{\rm op}\le e$, the mean **probability** error is at most $e/2$ for every prefix state. Each permitted sign tolerance in Section 2 is less than $1/6$. This forces the candidate.

Write $F=\sum a_P P$, $T=\sum (b_P/3)P$ with integer $b_P$. By normalized trace against the unitary word $P$ in dimension $d$,

$$
|a_P-b_P/3|=|\operatorname{Tr}(P^\dagger(F-T))|/d\le e<1/6.
$$

Thus $b_P$ is the unique nearest integer to $3a_P$. Absent coefficients round to zero. Rounding recovers the net signed counts at any reached cut satisfying this criterion. It leaves only the ambiguity of a cancelling opposite pair. For efficient verification the code uses

$$
e=\sum_P |a_P-b_P/3|
$$

as an upper bound on the operator error. This sufficient check can reject a valid operator approximation. In the mixed case it tests $27(1/3+e/2)^2\le4$. In the identical case it tests $M(1/3+e/2)\le1/3$ after enforcing $e<1/6$. Arithmetic uses integers with common denominators.

* If $\sum |b_P|=3$, synthesize those three signed tests. One exact repeated word needs just one trial.
* If $\sum |b_P|=1$, then $T=S/3$ for one signed word. The promised sign of $F$ forces the expectation of $S$ to have the same sign and magnitude at least $1-3e>1/3$. Use $S$ directly.
* Other counts fail. The candidate search skips constant-only tests and cut zero. Ordinary cone cleanup also runs separately, including for an untouched output.

To read a nonempty X support, choose a pivot. Apply CX from it to the other X sites. Conjugation clears those X entries and updates the pivot Z by their Z parity, leaving zero Z there by Hermiticity. H turns the pivot X into Z. Gather the resulting Z parity with CX and apply X for a negative sign. A signed identity gives a constant bit. The reducer drops gates outside the backward cone and cancels adjacent identical involutions. It uses disjoint registers for the three preparations, even for equal words. No commutativity assumption across trials is needed.

**Example.** The test circuit prepares a fair bit and a copy. A fair selector chooses one of these wires, then a separate enable bit accepts on five of eight addresses. At the cut after the first H the sign is $3I/8+5Z/8$. Rounding yields $(I+2Z)/3$ with sign error bound $1/12$. Independent trials with probabilities $(0,1/2,1/2)$ give $1/4$ by majority. Reusing the same fair bit twice would give $1/2$ and destroy the guarantee.

| Circuit | Original probability | Final probability | Gates including all copies |
| --- | ---: | ---: | ---: |
| Selector | 5/16 | 1/4 | 28 → 5 |
| Flipped selector | 11/16 | 3/4 | 29 → 8 |

These are verified reductions. No claim of minimum gate count is made.

## 4. A general restriction on the approximation

When no fresh wires are involved, $F$ is a reflection. Its normalized Hilbert–Schmidt norm $\sqrt{\operatorname{Tr}(F^\dagger F)/d}$ equals one. Orthogonality gives any average of three signed Pauli words that are not all identical normalized Hilbert–Schmidt norm at most $\sqrt5/3$, attained by two copies of one word and one orthogonal word. Therefore

$$
\|F-T\|_{\rm op}\ge 1-\sqrt5/3>1/6.
$$

Only the single-word approximation can survive at such cuts. For a diagonal sign reflection, disagreement with a diagonal signed parity has operator error two. A word containing X has zero diagonal and hence error at least one. Thus a nonlinear Boolean sign on unrestricted incoming data cannot pass this test.

There is also a gate-count limitation independent of the Pauli representation. Consider $m$ CCX gates with a common free target $b$ and disjoint control pairs. The result $b\oplus\bigoplus_i x_i y_i$ depends on all $2m+1$ input wires. A single-output circuit of $k$ gates of arity at most three has at most $1+2k$ incoming wires in its backward cone. If $k<m$, some input is invisible. Two assignments differing only there can require opposite certain answers. Even preserving just the promised decision for **every incoming assignment** is then impossible. This says nothing against exploiting a known preparation.

## 5. Exact compression from the preparation

Suppose selected wires $y$ start with H on zero, occur thereafter only as controls and exclude the measured output. Require at most one selected control in each CCX. The implementation finds eligible wires, joins pairs that co-control a CCX and greedily takes an independent set in increasing degree order.

Move the selected preparations to the start. Group consecutive X, CX and CCX gates with the same target into runs, breaking at remaining H gates or target changes. Each run has a target update of the form

$$
t\leftarrow t\oplus h(w)\oplus a_0 y
\oplus\bigoplus_c w_c(a_c y).
$$

The symbols $a_c$ are binary rows and each product $a_c y$ is a parity. The other controls $w$ are unchanged within the run. Stack all rows from all runs into $A$, and write $A=DB$ over the binary field with $B$ a basis of its row space of rank $r$.

**Theorem.** Replace $y$ by $r$ independent fair bits $u$ and use $Du$ wherever the old runs used $Ay$. This preserves the reduced state on all unselected wires.

**Proof.** The selected register stays in distinguishable computational labels. Tracing it out gives a uniform mixture over $y$ of the conditional computations on the other wires. Each such computation depends only on $Ay$, including when intervening gates create interference on the other wires. Every $u$ has equally many preimages under $B$ because $B$ has full row rank. Thus $By$ is uniform and $Ay=D(By)$ has precisely the new joint distribution. The same new bits must be reused across runs to keep the correlations. ∎

The implementation uses binary elimination to express each row in an independent subset of the original rows. It pays for each new H and every nonzero coefficient in the rebuilt control logic. Lower rank alone does not guarantee fewer gates.

### A whole family and its limit

Prepare $x,y_1,\ldots,y_n$ by H and toggle one zero target by $xy_i$ for each $i$, with $n\ge2$. The measured bit is

$$
x(y_1\oplus\cdots\oplus y_n).
$$

Its probability is $1/4$. Before all the H gates have run, at every nonempty proper preparation cut, averaging a remaining fair $y_i$ gives $F=(I+Z_x)/2$. The coefficient $1/2$ is at distance $1/6$ from the nearest third. Once the H gates are finished, every cut with a remaining product has a nonlinear diagonal sign, including when the unused target is still zero. Section 4 excludes an approximation there. The final cut offers no gate deletion.

The exact rule selects the $y_i$. Their single row has rank one. This reduces **every size** from $2n+1$ gates to three, two H gates and one CCX.

Now write each product to its own zero target $t_i$ and XOR $t_2,\ldots,t_n$ into $t_1$ at the end. The output is identical. The run rows on the $y_i$ are now the $n$ unit vectors. The implemented fold saves nothing. Until the products are complete the same half-coefficient or nonlinear-sign obstruction applies. During final parity collection the exact word merely rebuilds the remaining CX count. Every product is in the cone and no adjacent gates cancel. This gives arbitrarily large promised circuits where **both implemented rules stall**. Direct evaluation at cut zero is a separate option and is easy on this family.

The distinction suggests a next step. Compute which combinations of target updates survive the downstream readout **before** taking the rank. For a final linear parity network this is the binary product of its output row with the update matrix. In the separate-target example this turns the identity into one row of ones. A generalization must account for intervening nonlinear gates and interference, with a proved bound on the size of the retained information.

## 6. Work and checks

The reducer tries cone cleanup, the exact fold and the reached suffix cuts. It chooses a shortest proposal found and accepts only strict decreases. There are at most $L$ moves from an initial $L$ gates. Each scan has at most $L$ cuts. Local expansion has constant branching per retained word, the merged cap defaults to 128, and wire masks and coefficient bit lengths are $O(L+1)$ after compaction. Rebuilding a trial takes polynomial work even with repeated cone pruning. Binary elimination and the full rewritten gate list are polynomial in $L$ even when the fold is rejected. Thus the reduction procedure costs polynomial time for polynomial caps. The output may still be a large unsolved circuit.

Run `node winding_reduction_checks.js` in this directory. The test-only sparse simulator is independent of the backward sweep. The [log](winding_reduction_checks.log) separates the two modes.

* All 3,677 reached cuts on the two selectors and earlier 200-circuit panel matched direct simulation. The checks also cover 576 signed-word measurements and 912,673 triples on a finite grid. The continuous guarantee comes from the proof.
* On seed 42997, 117 circuits were outside the promise. Of the remaining 83, ordinary cleanup and exact single-word rules already shortened 81. Neither new rule improved their final gate counts on this panel. These are counts of shortenings, not solved instances.
* The exact fold alone shortened 8 of 200 panel circuits including unpromised cases. On 250 additional tests with interleaved data gates it preserved the probability in every case and shortened 249.
* The common-target tests run through $n=96$ and the separate-target tests through $n=48$. The arguments above apply to every $n\ge2$.

Background on repetition and independent unequal trials is available in [Watrous on quantum circuits](https://cs.uwaterloo.ca/~watrous/Papers/IntroductionQuantumCircuits.pdf) and [Hoeffding on independent trials](https://repository.lib.ncsu.edu/bitstream/1840.4/2268/1/ISMS_1955_128.pdf). The thresholds and restrictions used here are derived above.
