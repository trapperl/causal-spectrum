# Which combinations of controls reach the measurement?

[Previous question and separate-target family](winding_reduction.md) · [Implementation](surviving_controls.py) · [Reproduction](surviving_controls_checks.py) · [Log](surviving_controls_checks.log)

**Result.** One backward pass finds a sufficient list of quadratic functions of the fair controls for the final measurement. It works through arbitrary intervening H, X, CX and CCX gates. It never constructs the list of individual Pauli paths or computes their coefficients. The list can include unnecessary functions. A missing dependence is certified irrelevant under the conditions below.

Two different reductions follow. Binary elimination removes all simultaneous translations invisible to this list in polynomial time. Even when that removes nothing, a short list lets us count groups of controls exactly and sometimes decide the winner while entire groups remain unevaluated. Neither result establishes a polynomial-time decision algorithm for every promised quantum circuit.

## 1. The quantity to preserve

Use zero initialization, one measured wire and the project's real gate set. The output probability $p$ is promised to be at most $1/3$ or at least $2/3$. A fair control first appears in an H, is subsequently used only as a control and is never the measured output. Take all such wires or any chosen subset. The other wires are called data.

The selected preparations can move to the start. Their labels $y$ are unchanged, so tracing them out averages uniformly over $y$ even if they become entangled with the data. With $m$ selected wires, let $p_y$ be the conditional probability when they are fixed to $y$. We have

$$
p=2^{-m}\sum_y p_y.
$$

**Theorem.** There is a deterministic polynomial-time procedure producing binary polynomials $Q_1,\ldots,Q_r$ of degree at most two such that

$$
S(y)=(Q_1(y),\ldots,Q_r(y)),\qquad S(y)=S(y')\implies p_y=p_{y'}.
$$

The rank $r$ is at most the number of different nonempty selected-control monomials on the gates, hence at most the gate count $L$. The procedure need not determine any $p_y$. This distinguishes finding what to keep from evaluating it. It preserves the chosen final probability and makes no claim about other measurements.

## 2. Proof by propagating possible dependencies

Start with the measured $Z_o$ and conjugate backward. A formal term on the data has form

$$
c\,(-1)^{Q(y)}X^x Z^z.
$$

Here $c$ is independent of $y$. A binary label stores the two Pauli masks and the coefficient mask of $Q$. Constants in $Q$ can be absorbed into $c$. Only features $y_i$ and $y_i y_j$ occurring as control monomials are needed.

Maintain an affine space of labels containing every contributing term. Store one origin and rows spanning the differences, which may be dependent. No term weights are needed. Allowing extra labels and ignoring cancellations can weaken the result but cannot delete a true dependence.

* An H exchanges the data X and Z coordinates at its wire. X changes only a scalar sign. For a data CX from $a$ to $t$, toggle $x_t$ by $x_a$ and $z_a$ by $z_t$. Apply each linear map to every row including the origin.
* A flip on $t$ controlled entirely by selected wires adds $z_t y_i$ or $z_t y_i y_j$ to $Q$. This too is a linear update of the combined label. In particular, two selected wires may control the same gate.
* A CCX with one selected control implements a data CX when $y_i=1$ and identity otherwise. In the real $X^x Z^z$ convention let $P'$ be the CX conjugate of $P$. The new expression for $P$ is
  $$
  (P+P')/2+(-1)^{y_i}(P-P')/2.
  $$
  If the label never changes, the selected bit disappears. Otherwise append the phase direction $y_i$ and a basis of the possible label changes. These changes are the image of the stored rows under the linear map $P\mapsto P'\oplus P$ on labels. At most two independent data directions and one phase direction are added.
* For a data CCX on $a,b;t$, use $H_t\,CCZ\,H_t$ for the argument. In the middle basis the displacement on these sites is $u=(x_a,x_b,z_t)$. A nonzero $u$ produces the sign of the binary derivative of the cubic $f(w)=w_1w_2w_3$. This derivative $f(w+u)+f(w)$ is invariant under $w\mapsto w+u$. Its Fourier support is therefore inside $u^\perp$, shifting only $(z_a,z_b,x_t)$ in the original basis. Zero displacement contributes no change. If the local projections of the stored rows including the origin span one dimension, add the corresponding orthogonal plane. If they span more, all three directions are a safe bound. Only containment is required.
* Crossing the first forward use of a data wire allows its zero-input matrix element. Intersect the affine space with $x_i=0$ by one pivot elimination and erase $z_i$. An empty intersection forces the conditional sign to vanish for every assignment. The output has probability $1/2$ in that case.

Inductively every surviving term is covered. At the input the data masks are gone. Take the linear span of the remaining phase masks **including the origin**, and let the $Q_j$ be a basis. Equal signatures give identical signs for every surviving term, hence equal $1-2p_y$. This proves the theorem.

**Resource bound.** Compact wire labels first. Each stored row has $O(L+1)$ bits and at most three new directions are appended per gate. Scanning the rows for local updates, eliminating the fresh constraints and the final binary basis computation all take polynomial work. A loose bound for this sweep is $O((L+1)^3)$ elementary bit operations on masks, excluding label parsing. The number of formal terms covered by these rows can be exponential. The implementation discards their weights, so it cannot ordinarily recover the expectation from these rows alone.

## 3. Two uses of the same list

### Remove invisible changes simultaneously

For each $Q_j$ define the binary polar matrix $B_j$ by

$$
Q_j(y+v)+Q_j(y)=y^T B_j v+Q_j(v).
$$

The polynomials have no constant term. First solve $B_jv=0$ for every $j$. On this common kernel each $Q_j(v)$ is linear, since its polar form vanishes there. Solve those linear equations as well. The resulting space $K$ contains precisely the translations preserving the **computed signature** for every assignment. There may be further symmetries of $p_y$.

Choose an echelon basis of $K$ and fix all its pivot bits to zero. Every coset has exactly one such representative, and each has $2^{\dim K}$ points. Uniformly preparing just the remaining bits therefore preserves $p$ exactly. The code deletes the corresponding H gates, propagates known basis bits, and removes gates outside the output cone. Both rounds of binary elimination take polynomial work. All substitutions refer to the same measurement, so the winding and promise are unchanged.

### Count groups even if no translation survives

For signature $s$, the number of assignments in its group is

$$
N_s=2^{-r}\sum_{a\in\mathbb F_2^r}(-1)^{a\cdot s}
\sum_y(-1)^{\sum_j a_j Q_j(y)}.
$$

This follows by summing binary characters. Each inner sum is quadratic. Eliminate a pair with the identity

$$
\sum_{u,v}(-1)^{uv+uA+vB+C}=2(-1)^{AB+C}
$$

where $A,B$ are affine in the other variables and $C$ is at most quadratic. A remaining nonconstant affine sign sums to zero. Use the same count with successive bits fixed to find one representative of each nonempty group. Then

$$
p=2^{-m}\sum_{s:N_s>0}N_s p_{y_s}.
$$

This construction costs at most $4^r$ times a polynomial in $L+1$, including the representative search. The numbers have polynomial bit length. It is polynomial for logarithmic $r$. The default code cap is six and a larger rank returns an explicit abstention before enumeration. Solving the residual circuits is a separate cost. Even a single signature can leave an arbitrary quantum computation.

**Promise use.** Only the parent has a promise. If known zero and one groups have respective weights $w_0,w_1$, normalized to total weight one, then $w_1\le p\le1-w_0$. In particular $w_0>1/3$ excludes YES and $w_1>1/3$ excludes NO. If both are excluded, the original input violates the promise. The implementation evaluates only children with no remaining H after cleanup. It assigns all others the interval $[0,1]$. It never calls a promised decision oracle on a child.

## 4. What this buys at arbitrary size

**Separate product wires.** Prepare $x,y_1,\ldots,y_n$ fair, write $t_i=xy_i$ on distinct zero wires and XOR $t_2,\ldots,t_n$ into $t_1$. This is the [earlier obstruction](winding_reduction.md). The backward CX updates first put Z on every product wire. The CCX gates then write a single phase

$$
Q=x(y_1+\cdots+y_n)
$$

over the binary field. Its period space fixes $x$ and allows every even-parity change of the $y_i$. Thus the pass keeps $x$ and one $y_i$. With the tested wire order it keeps $y_1$, reducing $3n$ gates to three and retaining $p=1/4$. Complementing gives $3n+1$ to four and $p=3/4$. There is no estimate of the individual product probabilities in the reduction. More generally, if all subsequent uses of the product register access only its collected parity, the selected controls still enter the later computation through this single value. The rest can contain arbitrary quantum gates.

**Interference and an exponential Pauli expansion.** Use the collected parity $s$ above. Prepare $n$ independent equal pairs $a_i,b_i$ with H, CX and X on each member, and XOR their products into a fresh $d$. Apply H on $o$, H on $d$, CCX from $s,o$ to $d$, H on $d$, then H on $o$. On computational labels the middle three gates supply the phase $(-1)^{sod}$, so the final output reads $sd$. The parity in $d$ is fair and independent of $s$, giving $p=1/8$.

Just before the data products, the full output sign is

$$
Z_o\left[\frac{I+Z_s}{2}+
\frac{I-Z_s}{2} Z_d\prod_i (-1)^{a_i b_i}\right].
$$

Each two-bit factor has four nonzero diagonal Pauli coefficients. The displayed operator has $2+2\cdot4^n$ different words. The selected-control phase space still only needs $Q$ because the product register is reached through $s$ alone. The test at $n=64$ used 130 direction rows at peak and shortened 517 gates to 327. The reduction does not expand that operator.

**No removable fair bits, two groups.** Take $2n$ fair controls, form $D=\sum_i u_i v_i$ on a data wire, and write $Db$ to the output with $b$ independently fair, prepared by H then X. The polar matrix of $D$ has full rank. No nonzero translation survives. Yet the dependence found by the sweep has just one basis polynomial, $D$. Since the mean sign of one product is $1/2$, independence gives

$$
\Pr[D=0]=(1+2^{-n})/2,\qquad \Pr[D=1]=(1-2^{-n})/2.
$$

The first group forces zero. Its weight alone already rules out YES. The second group has conditional probability $1/2$, outside the promise. The solver leaves it unknown. The parent probability is $(1-2^{-n})/4$, so the example satisfies the promise at every size. The complement works as well. This is tested through 256 selected bits.

## 5. A limit that applies to any exact grouping by conditional probability

Take $m$ fair controls $y_1,\ldots,y_m$ and a separate fair string of length $m$. Output $y_i$ if the first zero in that string occurs at position $i$, and zero if there is no zero. The conditional output probability is

$$
a_y=\sum_{i=1}^m 2^{-i} y_i.
$$

These are $2^m$ distinct values. A linear-size implementation maintains the running product of the separate string. The XOR of successive products indicates the first zero. The tests use H followed by X for each auxiliary bit so it is treated as data.

To put this obstruction inside the promise, gate the result by two more independent fair auxiliary bits. All conditional probabilities become $a_y/4$, still distinct, and every instance is NO. A final complement gives YES. Thus even an optimal grouping requiring equal conditional probabilities can need exponentially many groups. This is a limitation on the requested equality, not a decision lower bound. The two-bit gate itself gives a short probability bound.

The same distinction survives coupling to an arbitrary promised source. Use three independent copies and take majority with probability $q$. On a fresh event of probability $1/16$ output the first-zero result, otherwise output the majority. The resulting conditional probability, averaging over everything except the designated controls, is

$$
p_y=15q/16+a_y/16.
$$

The three-copy bound gives $q\le7/27$ for NO and $q\ge20/27$ for YES. The new probability is at most $11/36$ for NO and at least $25/36$ for YES. It still has $2^m$ distinct conditional values for either source. This wrapper has linear size in the source length and $m$. It also shows why discarding a small total weight can be preferable to recovering every distinction.

## 6. Checks and interpretation

Run `python surviving_controls_checks.py` next to [bqp_experiment_v5.py](bqp_experiment_v5.py). The [test log](surviving_controls_checks.log) reports deterministic checks.

* Verified all 64 local CCX Pauli labels and compared 300 small quadratic systems with exhaustive translation and histogram calculations.
* On the earlier 200 circuits, 83 were promised and only 10 of those had any eligible fair controls. Seven permitted deleting at least one selected preparation, with no improvement over ordinary constant propagation and cone cleanup on that panel.
* On 500 additional random circuits deliberately containing fair controls, 172 became shorter than the same cleanup alone. The checks compared all 3,860 selected assignments with exact simulation. Among the 149 promised parents the mass rule decided 42, including 13 with positive unresolved weight. These are results on this generator only.
* Small instances were checked by exact simulation. The largest structured tests checked the generated certificates, gate counts, reduced circuits where tractable, and group weights. The all-size statements use the arguments above. The distinct-value tests directly cover the first-zero core through seven controls. The two promised wrappers are analytical deductions.

The next question is how to certify enough probability **mass** from the gates without enumerating the entire signature space. A complete induction would also need a polynomial bound on the total work of every residual question it chooses to evaluate.
