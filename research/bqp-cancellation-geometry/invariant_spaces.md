# How much can one invariant rule out?

[Previous history bound](history_separation.md) · [Moment compiler](invariant_spaces.py) · [Two-sum test](invariant_bridge.py) · [Checks](invariant_spaces_checks.py) · [Run log](invariant_spaces_checks.log)

[Next · Which proof would settle the compiler question?](proof_audit.md)

**Main result.** A relationship with a short gate description can require exponentially many Pauli terms in even one equation that distinguishes the two possible answers. We prove an exact threshold for arbitrary systems of such equations, allowing nonlocal terms, arbitrary coefficients and unlimited discovery. We also give a polynomial way to bypass this threshold when the gates on either side of the readout form two conditional Clifford circuits. The algorithm tests the entire allowed input subspace with two scalar calculations.

This is a result about representations and proof cost. The general deterministic polynomial decision problem remains open. No priority claim is intended.

## 1. From equal wires to a subspace rule

Use zero input, H, X, CX and CCX gates. The output probability $p$ of one has sign $s=1-2p$. NO means $p\le 1/3$ and YES means $p\ge 2/3$. An interval excluding one of those cases can decide under the promise alone.

Write $m_P=\langle P\rangle$ for a real symmetric Pauli word with eigenvalues in $\{1,-1\}$. For commuting such words $A,B$, their four joint subspaces have projectors

$$
\Pi_{uv}=\tfrac14(I+uA)(I+vB),\qquad u,v\in\{1,-1\}.
$$

Nonnegative probabilities give four linear constraints

$$
1+u m_A+v m_B+uv m_{AB}\ge0.
$$

Equivalently,

$$
|m_A+m_B|-1\le m_{AB}\le 1-|m_A-m_B|.
$$

This gives the exact range given two binary means when all four joint outcomes are available. If $m_B=1$, the state belongs to the positive eigenspace of $B$ and $m_{AB}=m_A$. If $m_B\ge1-2\epsilon$, the disagreement probability is at most $\epsilon$, so $|m_{AB}-m_A|\le2\epsilon$. All the other wires can be entangled. There is no assumption of independence.

For example, let $B=Z_c Z_d$ and $A=Z_o$. After two CX gates from $c,d$ into $o$ the output sign is $m_{AB}$ on the entering state. Proving that $c,d$ agree suffices to remove both gates from this question. Neither individual value is required.

### The entire obstruction from the preceding note

Prepare $n$ disjoint blocks with two Hadamards on $a,b$ and two CCX gates writing $ab$ into fresh $c,d$. Read each consecutive pair $c,d$ into a common XOR accumulator. The preceding amplitude-equation proof required more than $(16/9)^n/3$ selected coordinate rows at one cut. Here **width three is sufficient for every $n$**, without following any long Pauli strings.

To see discovery, pull the sign backward through one pair of CX gates to $Z_o Z_c Z_d$. When another preceding CX would require width four, split into $Z_o$ and $Z_c Z_d$. The latter commutes through earlier readout gates. Each of the two CCX gates multiplies the target Z by the same diagonal sign

$$
D_{ab}=(I+Z_a+Z_b-Z_a Z_b)/2.
$$

At the first backward crossing the now untouched target can be removed immediately. Every term still has support at most three. The second crossing also removes its target and the two signs multiply to identity. In the first block the output wire itself can be dropped as a fresh zero. This proves the claim by induction, including a possible final complement. The compiler tries all eligible splits, with no pair identifiers supplied.

## 2. How the search charges discovery and combines information

The compiler starts with the output Z. A key is a time and the masks of a real word $X^x Z^z$. Skip commuting gates. Remove Z on untouched zeros and give zero to a word with X on an untouched wire. Conjugation by one native gate gives a constant-size dyadic expansion by direct calculation on at most three wires. The implementation uses the repository's local rotation table.

* Keep the gate equality when the word and all contracted children fit the width $k$.
* Optionally follow a single surviving child even across larger supports. This carries a long string through an entire Clifford region without branching.
* At a width obstruction split a small word across all unordered disjoint nonempty partitions with symmetric factors. The optional full mode also tries these splits when the gate equation fits. Unsupported expectations retain the safe interval $[-1,1]$.

Every dependency moves earlier in time or reduces support at the same time. A first pass intersects the gate interval with all split bounds, in increasing order of time and support. At most

$$
(T+1)\sum_{j=0}^k 3^j {N\choose j}
$$

small keys exist on $N$ active wires and $T$ gates. Each has at most $2^k$ splits up to a constant factor and a bounded number of gate children. Each excursion outside the width has at most $T$ single-child steps before returning or stopping. Thus the uncapped search, including unsuccessful candidates, is polynomial for fixed $k$. Forward intervals use dyadic arithmetic with at most a constant number of new denominator bits per gate along a dependency path. The default expansion limit is 100,000 keys. Keys waiting at the limit retain the full safe interval. Set the limit to None for the fixed-width theorem.

### One bound for all the overlapping constraints

Express every equality as two inequalities. Each row has the form $c_i+a_i^\top m\le0$. Let $f$ select the output sign or its negative. For **any** nonnegative weights $w_i$,

$$
f^\top m\le -\sum_i w_i c_i+
\left\|f-\sum_i w_i a_i\right\|_1 .
$$

Subtract the weighted rows, then use $|m_j|\le1$ for the remaining coefficients. The cancellation happens before taking absolute values. The same unknown occurring at several places is one variable. This can certify more than a sequence of independent interval bounds.

The optional joint pass uses SciPy's linear programming routine to propose multipliers. It converts them to nonnegative rationals and recomputes the entire displayed bound exactly in both directions. The verifier accepts only weights against rows it constructs itself. Numerical quality can affect tightness. No correctness or worst-case running-time claim relies on the floating-point optimizer. The forward pass uses only standard Python and has the polynomial bound above.

## 3. A sharp limit even for global equations

Here the question is stronger than a fixed width cutoff. At a specified cut, let the only surviving information about the prefix be an arbitrary collection of homogeneous equations $A_j|\psi\rangle=0$, together with normalization. Each $A_j$ can be any linear combination of Pauli words on all wires, with no locality requirement. A known eigenvalue equation counts the identity term after moving it to the left. The words may be complex and need not commute. The decision must be valid for every state in the common kernel.

**Threshold theorem.** For $m$ pairs of wires and one flag, there is a linear-size preparation and readout for which the smallest possible maximum number of Pauli terms per equation sufficient to force the winner is exactly

$$
\boxed{2^{m+1}}.
$$

This allows an unlimited number of equations. The threshold is for the largest individual equation, not the total length of the proof.

### Encoding the phase

Let $L,R$ be registers of $m$ wires. Prepare $L$ in zeros, $R$ in plus states. Apply H to a flag $q$ initially in bit $b$. Swap the two registers controlled by the flag. Every swap is CX, CCX, CX on the pair and flag. At the cut we have

$$
|\psi_\pm\rangle=\frac{|0\rangle |0^m\rangle |+^m\rangle
\ \pm\ |1\rangle |+^m\rangle |0^m\rangle}{\sqrt 2}.
$$

The sign is $(-1)^b$. Repeat the controlled swaps and apply H to the flag. The output is $b$ with certainty. Write $S$ for the simultaneous unconditional swaps of corresponding wires. The backward output sign at the cut is $K=X_q S$. Thus $K|\psi_\pm\rangle=\pm|\psi_\pm\rangle$.

### Lower bound by complementary bases

For the proof alone apply H to every wire of $R$. This permutes Pauli words up to signs and does not change the count. The two branches now have data $|0^{2m}\rangle$ and $|+^{2m}\rangle$. Suppose $A$ has $r$ flag-preserving and $t$ flag-flipping Pauli terms. Project its action onto one output flag value.

One branch is supported on at most $r$ computational labels, and the other on at most $t$ Hadamard-basis labels, or vice versa. Every entry of the change of basis has magnitude $2^{-m}$. If $u,v$ are those branch outputs,

$$
|\langle u,v\rangle|\le 2^{-m}\sqrt{rt}\,\|u\|\,\|v\|.
$$

This follows by summing over the two supports and using Cauchy–Schwarz on each coefficient list. It also holds with spectator registers, using the vector norms of their coefficients.

If $r+t<2^{m+1}$ then $\theta=2^{-m}\sqrt{rt}<1$. Nonzero branches cannot cancel. Consequently every equation annihilating the plus state annihilates the minus state too, regardless of how it was selected. This holds simultaneously for every equation. In fact

$$
\|A\psi_-\|^2\le\frac{1+\theta}{1-\theta}\|A\psi_+\|^2
$$

and likewise with the signs exchanged, by bounding the cross term in each output flag sector. Exact annihilation and relative squared residuals are the objects controlled here.

The same proof applies if the flag initially holds an arbitrary source output entangled with other wires. After the first H, attach the respective spectator vectors to the two branches. Changing their relative sign complements the decoded output probability. Thus the ambiguity can cover either side of the original promise, including nondeterministic outputs.

### Matching construction

Return to the physical basis. For each binary string $y$ of length $m$ set

$$
P_y=\prod_i\frac{I+(-1)^{y_i}X_{L_i}X_{R_i}}2,\qquad
D_y=\prod_{i:y_i=1} Z_{L_i}Z_{R_i}.
$$

In the X basis a swap does nothing on equal labels and flips both labels on unequal ones. Therefore $P_y S=P_y D_y$. The $P_y$ are mutually orthogonal and sum to identity. The equations

$$
P_y(I-X_q D_y)|\psi\rangle=0\qquad\text{for every }y
$$

have common kernel exactly the positive eigenspace of $K$. Each expands to $2^{m+1}$ distinct words. Changing the minus to plus gives the other eigenspace. This proves sharpness. There are exponentially many equations in this construction. The gate expression $K=X_q S$ itself uses only $m$ swaps and a flip.

This lower bound is about the common-kernel interface. It does not constrain arbitrary lists of measured expectations, auxiliary proof wires, factored operators, rewriting across a cut, or algorithms using the prefix gates directly.

## 4. A compiler that crosses the obstruction with two sums

Consider any suffix starting and ending with H on the measured flag $q$, optionally followed by X on that flag. Between these H gates, $q$ is used solely as a control and every CCX has $q$ as a control. Fixing its value to $b$ leaves a real Clifford circuit $U_b$ consisting of H, X and CX on data. This test requires no identification of swaps, matching pairs or an inverse circuit. The detector scans backward from the final H to the previous H on $q$ and checks the intervening gates.

Let the old data be arbitrary, possibly entangled with $q$ and outside registers. Let $J$ append zeros for data wires untouched by the prefix. Inactive spectator wires factor out. Define

$$
W=J^\top U_0^\top U_1 J,\qquad D=\dim(\text{old active data}),\qquad
\alpha=\frac{\operatorname{tr}W}{D},\qquad
\beta=\frac{\operatorname{tr}(W^\top W)}{D}.
$$

Here $D$ is the dimension of the Hilbert space, including $D=1$ for no old active wires. The universal identity is

$$
\boxed{\frac{\|W-\alpha I\|_F^2}{D}=\beta-\alpha^2.}
$$

**Exact decision about the whole subspace.** The signed output is a fixed multiple of the incoming flag sign for every allowed incoming state if and only if $\beta=\alpha^2$. The multiplier before the optional X is then $\alpha$.

Indeed, between the H gates the backward measurement of X has off-diagonal blocks $W,W^\top$ after compression. If $W=\alpha I$, the first H converts this to $\alpha Z_q$ tensored with identity. Conversely, equality of expectations on every incoming real unit vector implies equality of the real symmetric matrices by polarization. Conjugating by the first H gives the off-diagonal condition. The displayed identity follows by expanding the square. In particular $\alpha=0$ alone cannot establish the zero operator.

### Evaluation cost, including the relative sign

Let $R=U_0^\top U_1$. Prepare maximally entangled pairs between each old active wire and a new reference, and leave fresh data at zero. Call the resulting state $\Omega$. Two all-zero return amplitudes suffice.

1. Prepare $\Omega$, run $R$ on the data, undo the preparation. The amplitude is $\langle\Omega|R|\Omega\rangle=\alpha$.
2. Prepare $\Omega$, apply $R$, copy the fresh data labels to separate clean bits by CX, undo $R$ and the preparation without touching the copies. Taking the all-zero amplitude inserts the projector onto fresh zeros. The amplitude is $\beta$.

Both circuits are Clifford and have even H count because the two conditioned branches contain exactly the same H gates. To evaluate each amplitude, convert X and CX to H-conjugated Z and CZ, introduce one path bit at each free H output, and fix the initial and final bits to zero. This gives a quadratic sign sum divided by a power of two. Eliminate a quadratic edge $xy$ by writing the exponent as $xy+xa+yb+c$, with $a,b$ affine in the remaining bits. Summing over $x,y$ gives $2(-1)^{ab+c}$. At most a quadratic number of monomials is stored. An affine remainder sums to zero if nonconstant and a signed power of two otherwise. This is the repository's [quadratic sum routine](predictive_compiler.py). All integers have polynomial bit length.

One further consequence is a gap in this particular test. Each nonzero amplitude is a signed power of two with integer exponent. If $W$ is nonzero and nonscalar, $\alpha^2<\beta$ forces $\alpha^2\le\beta/2$. This is a relative gap in normalized squared norm, not a dimension-free conversion of arbitrary Frobenius error into operator error.

The detector removes a successful suffix and multiplies the outstanding sign factor, including any final complement. Each pass shortens the program. If the absolute product falls below $1/3$, the output is in the excluded gap regardless of the prefix. Otherwise the remaining prefix goes to the forward pass. In the swap construction the two conditional actions agree after both layers, giving $\alpha=\beta=1$. Intermediate Pauli expansions are never built. The method also detects attenuating blocks, negative factors and different gate descriptions with the same compressed action.

### Why scalar form on its own cannot finish the proof

The identity for $\beta-\alpha^2$ holds for arbitrary unitaries with adjoints replacing transposes. Efficient evaluation above uses the conditioned Clifford property. To see the missing work, take any source $A$ on fresh zeros. Between the two flag H gates run $A$ independently of the flag and apply a phase $(-1)^{q o}$ where $o$ is the source output. Use H, CX, H to realize this CZ. Every data wire is fresh, so $W$ is a scalar automatically. Yet

$$
\alpha=\langle 0|A^\top Z_o A|0\rangle=1-2p_A.
$$

Even knowing in advance that the scalar test passes leaves the original decision encoded in its sign. This is a reduction to unrestricted evaluation, not a lower bound on all algorithms. A general proof must bound the cost of extracting a decisive sign or interval.

## 5. Reproduction and scope

Run **python invariant_spaces_checks.py** with assertions enabled and SciPy installed in this directory. The [log](invariant_spaces_checks.log) records the following tests.

* On 64 duplicated blocks, width three with long strings disabled used 36,992 questions on 257 wires and proved probability zero. A final complement cost one more question. Without the joint subspace splits both intervals were $[0,1]$.
* The explicit threshold equations were checked for every syndrome on both signs for one through five pairs. The two-sum detector recovered $1/4$ and $3/4$ through 128 swap pairs. Dense small instances checked 160 compressed moment pairs. Another 120 random conditional Clifford suffixes were checked end to end.
* A phase hidden by H, fan-out and its inverse was visible by following a long X string. Inserting a controlled nonlinear operation and its inverse at the middle blocked that single-string rule. The two-sum detector handled both. This is an implementation check, separate from the threshold theorem.
* In the fixed 1,650-case panel, the width-three forward pass gave 973 exact probabilities. The joint pass was tried on every remaining case and tightened 298 intervals, including 43 more exact results. All intervals contained the independent reference probabilities. The joint verifier reconstructed its inequalities and rechecked both rational bounds.

| Panel outcome | Cases |
| --- | ---: |
| Unconditional classification, including GAP | 1,029 |
| Promise-only label on a promised input | 49 |
| Promise-only label inside the excluded gap | 67 |
| Still open | 505 |

The 67 conditional labels inside the gap do not classify those inputs. The previous 24-row search left 920 cases open. These are different work budgets. The panel is a regression check, not a runtime comparison or an estimate of general coverage. An exploratory width-four run with splits everywhere and long strings was killed on the 64-block case. The fixed-width polynomial bound can have a substantial memory cost. The reported large duplicate test uses width three, splits at obstructions, and no long strings.

**Next question.** For a nonscalar compressed operator, can the compiler preserve the action on the actual prefix using a sequence of cheap conditional operations? The test must account for the number of different remaining prefix questions after composition. Declaring many individually cheap blocks gives no such bound by itself.
