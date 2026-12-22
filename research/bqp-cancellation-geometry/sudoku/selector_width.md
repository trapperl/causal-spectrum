# A width lower bound for every selector order

[Why reusable cubic equations suffice on the selector examples](cubic_proofs.md) · [Implementation](cubic_proofs.py) · [Checks](cubic_proofs_checks.py)

[Previous model](selector_parity.md) · [Construction](selector_width.py) · [Checks](selector_width_checks.py) · [Proof status](proof_status.md)

**Research draft for independent review.** This resolves the worst-case width question posed in [Section 3](selector_parity.md#3-a-specific-test-for-sharing) for the fixed-order linear state model. The reduction here uses a different family from the locally independent examples used to bound expansion. It requires a published lower bound on monotone span programs. The solver is unchanged.

**Theorem.** There is a family of impossible systems of affine factor pairs on which, after the project's [rank reduction](rank_selection.md), every selector order has a cut where **every valid contradiction rule** has binary rank at least $2^{L^{\Omega(1)}}$, with $L$ the input bit length. The cut may be chosen before seeing the rule. Thus polynomial width is impossible even with unlimited time to choose the order, matrices and output map. The same family rules out polynomial width for fixed schedules that read each selector at most a sufficiently small constant times $\log L$ times.

This concerns a particular type of universal NO certificate. It gives no separation of complexity classes. Indeed the constructed inputs have short direct explanations of impossibility.

## 1. Model and external input

All vector spaces in the reduction are over $\mathbb F_2$. Each check is a pair of affine forms $(A_i,B_i)$ on assignment bits. It passes if $A_i B_i=0$. A selector $y_i$ picks the first form at zero and the second at one. Write $r_i(y_i)$ for the selected affine form, including its constant.

A rule outputs coefficients $w(y)$ with the following **identity of affine forms** at every selector string.

$$
\sum_i w_i(y)r_i(y_i)=1. \tag{1}
$$

The value on the right is the constant form. Such coefficients exist pointwise by elimination precisely when the selected equations cannot all vanish. A rule for all strings exists precisely when the system is impossible.

In the previous model a binary row state starts at a fixed vector, is multiplied by one of two matrices at each selector, and ends with a linear map to the output coordinates. Width $W$ bounds every state dimension. At a cut write the selector string as $uv$. The matrix with entries $H[u,(v,i)]=w_i(uv)$ has rank at most $W$ because it factors through the state after $u$. In Section 4 we also allow a fixed sequence of repeated indices. All choices of the sequence and matrices may depend on the entire instance.

**External theorem used.** There are monotone Boolean functions $f$ on $N$ bits with polynomial-size monotone circuits and monotone span program size over $\mathbb F_2$ at least $2^{N^{\Omega(1)}}$. See Pitassi and Robere, [*Lifting Nullstellensatz to Monotone Span Programs over any Field*](https://eccc.weizmann.ac.il/report/2017/165/download/), introduction item 2 and Theorem B.2 in the ECCC version. Only this separation is needed. We may take fan-in two AND/OR circuits, simplifying constants and expanding larger gates with polynomial overhead.

A monotone span program here consists of vectors labeled by positive input indices and a fixed nonzero target. On input $x$ it accepts if the vectors with $x_i=1$ span the target. Size counts the labeled vectors.

**Attribution.** The proof strategy of interpolating a split instance and then allowing a permutation to defeat arbitrary orders is adapted from Hakoniemi, Limaye and Tzameret, [*Hard CNF Instances for Ideal Proof Systems*](https://arxiv.org/abs/2605.04544), Sections 3–4. Their CNF proof system and the present selector model have different variables and identities. Below we give the transfer directly for (1), including the core and reread arguments. We make no priority claim.

## 2. A split system forces a span program

Make two disjoint copies of a monotone circuit for $f$, with respective input words $a,b$. Force the left output to be one and the right output zero. Introduce fresh shared bits $z_i$ and use exactly one link on each side for each input.

| Side | Pair | Implication |
|---|---|---|
| Left | $(a_i,1+z_i)$ | $a_i\le z_i$ |
| Right | $(1+b_i,z_i)$ | $z_i\le b_i$ |

Encode a gate with inputs $p,q$ and output $t$ by these two pairs.

| Gate | First pair | Second pair |
|---|---|---|
| AND | $(p,q+t)$ | $(1+p,t)$ |
| OR | $(p,1+t)$ | $(1+p,t+q)$ |

Checking the two values of $p$ proves the gate equations. A pin $t=d$ uses $(t+d,1)$. The system is impossible since $a\le z\le b$ would imply $1=f(a)\le f(b)=0$. With $G$ gates there are $m=2(2G+1+N)$ checks, equally divided.

### Restrict selectors to a rectangular table

Let $P=f^{-1}(1)$ and $D=f^{-1}(0)$. For each $a\in P$ evaluate the left circuit. In every gate and pin select a form that vanishes there, taking the first in a tie. In a link select the private form $a_i$ if $a_i=0$, and the shared form $1+z_i$ otherwise. These selectors depend only on $a$. For $b\in D$ do the corresponding operation on the right, selecting $1+b_i$ if $b_i=1$ and $z_i$ otherwise. These depend only on $b$.

For any pair $(a,b)$ restrict (1) to those selectors. Substitute only the private wire values, leaving all $z_i$ symbolic. Write $l_i(a,b),r_i'(a,b)$ for the two link coefficients. Every private contribution disappears. What remains is

$$
\sum_{i=1}^N a_i l_i(a,b)(1+z_i)
 +\sum_{i=1}^N (1+b_i)r_i'(a,b) z_i=1.
$$

Compare the $z_i$ coefficients and then the constant. The matrices

$$
T_i[a,b]=a_i l_i(a,b)=(1+b_i)r_i'(a,b)
\quad\text{satisfy}\quad \sum_i T_i=\mathbf 1_{P\times D}. \tag{2}
$$

In particular $T_i$ is zero outside the rectangle $a_i=1,b_i=0$. These identities hold for **any** pointwise choices of the contradiction coefficients.

### Extract the program

For each $i$ take a basis of the row space of $T_i$ in $\mathbb F_2^D$, labeled by $i$. Use the all-ones vector as target. At a positive input $a$, the rows $T_i[a,*]$ sum to the target by (2), and only available labels contribute. At a negative input $b$, every available vector has coordinate $b$ zero, so the target is unreachable. Consequently

$$
\operatorname{mSP}_2(f)\le\sum_{i=1}^N\operatorname{rank}T_i. \tag{3}
$$

If the left selectors precede the right selectors, $[l_i(a,b)]$ is obtained from $H$ at the split by taking an output coordinate and selecting or repeating rows and columns. Multiplication by the row bit $a_i$ cannot raise rank. Therefore $\operatorname{rank}H\ge\operatorname{mSP}_2(f)/N$. The exponentially large tables are used in the proof of a lower bound. No algorithm needs to construct them.

## 3. One input that works against every order

We must fix the input **before** the selector order is chosen. Replace the $m$ split checks by $S\ge m$ slot checks $(p_j,q_j)$ on fresh bits and the following guards. For each original pair $(A_i,B_i)$ use $S-1$ fresh bits $d_{ij}$ and let the last $d_{iS}$ be one plus their sum. For every $i,j$ include

$$
(d_{ij},p_j+A_i),\qquad (d_{ij},q_j+B_i).
$$

These are legitimate affine pairs. There are $S+2mS$ checks. Each original check has at least one active guard since its flags have odd parity. At any such slot $p_j=A_i,q_j=B_i$, so passage of all slot checks implies passage of every original check. Conversely assign each original check its own slot, turn on just its corresponding flag, and set unused slot bits to zero. This extends every solution. Injectivity is only needed for this converse and for the following restriction.

**Projection of rules.** Fix any injection $\pi$ from original checks into slots. Set each flag to $[j=\pi(i)]$. Substitute $(p_{\pi(i)},q_{\pi(i)})=(A_i,B_i)$ and set both unused slot bits to zero. Pin each guard selector to its second form when its flag is one and its first form otherwise. Pin unused slot selectors arbitrarily. After substitution all selected guard forms and unused slot forms are identically zero. Only the $m$ active slot forms remain, precisely the selected original forms. Thus picking the output coordinates $\pi(i)$ gives a valid split rule. The flags and substitution depend on the placement alone, never on the private input words $a,b$.

**Any order.** Cut the order just after the first $\lfloor S/2\rfloor$ slot selectors. Put the left checks into distinct slots before that cut and the right checks into distinct slots after it. Guard selectors can occur anywhere since they are pinned. Now apply (2)–(3). The rank at this same cut must be at least $\operatorname{mSP}_2(f)/N$ for every valid rule.

**Core reduction.** The previous algorithm retains certain check names and restricts their linear masks to pivot columns. This restriction is injective on the span of all retained masks. A linear combination giving zero on those columns therefore gives zero on the full masks, with constants unchanged. A core rule lifts to (1) by returning zero coefficients for omitted checks and ignoring their selectors. Extend any core order by inserting the omitted selectors. At any cut the lifted table only duplicates rows or columns and adds zero output columns, leaving its rank equal to that at the induced core cut. This proves the claimed quantifiers for the core, even if some slots or guards disappeared.

**Sparsity check.** The large parity defining the last flag is optional. Use fresh bits $u_{i,1},\dots,u_{i,S-1}$, endpoints $u_{i,0}=0,u_{i,S}=1$, and flags $d_{ij}=u_{i,j-1}+u_{ij}$. Their XOR is one by telescoping. A step from zero to one at slot $\pi(i)$ realizes exactly the required flags. This leaves every argument unchanged and limits each affine form before core reduction to at most three variable bits. The implementation uses the original odd vector.

The bit length $L$ of the routed system is polynomial in $N$ for either $S=m$ or $S=4m^2$, even with dense masks. The previous width lower bound thus has form $2^{L^{\Omega(1)}}$. If size is measured after compression the bound persists since compression does not increase the encoding length by more than a polynomial.

## 4. Even an arbitrary fixed schedule with a limited number of rereads

Use $S=4m^2$ and $k=\lfloor\log_4 m\rfloor$. We show that **even if all the guard selectors may be read freely**, reading each slot selector at most $k$ times in any fixed interleaving requires

$$
\operatorname{mSP}_2(f) \le N W^{4k^2}. \tag{4}
$$

Since $k=O(\log N)$ the lower bound on $W$ remains $2^{L^{\Omega(1)}}$. Since $m\ge N$ and $L$ is polynomial in $m$, this includes a fixed positive multiple of $\log L$ reads per selector for sufficiently large instances. A lifted rule need never read omitted selectors.

**Separating two groups of slots.** Remove guard reads from the schedule for purposes of counting. Group the at most $kS$ slot reads into consecutive intervals of length $\lfloor S/(2k)\rfloor$, except possibly the last. There are at most $4k^2$ intervals since $\lfloor S/(2k)\rfloor\ge S/(4k)$. For each slot $j$ let $I_j$ be the set of intervals that contain it. At most $k$ intervals are in $I_j$. Together they contain at most $S/2$ reads, so at most $S/2$ slots intersect $I_j$. Hence at least $S^2/2$ ordered pairs of slots have disjoint interval sets.

Color the intervals independently red or blue with equal probability. Let $X$ count slots entirely red and $Y$ slots entirely blue. Unread slots count toward both. Each disjoint pair contributes at least $2^{-2k}$ to the expectation of $XY$, so some coloring has

$$
XY\ge S^2/(2\cdot 4^k),\qquad
\min(X,Y)\ge S/(2\cdot4^k)\ge 2m .
$$

Choose disjoint placements for the two halves within the two colors. This is possible even with overlap since only $m/2$ slots are needed on either side. All other slots and guards are pinned as before.

**Rank of the restricted computation.** Each interval now multiplies by a matrix depending on $a$ alone or $b$ alone. Pinned guard transitions can be absorbed into adjacent intervals. With no slot reads every output is constant. Otherwise for a given output coordinate, expand the product over the state indices at the boundaries between the $t$ intervals. There are at most $W^{t-1}$ summands, each a product of a function of $a$ and a function of $b$. This bounds the matrix rank for that coordinate by $W^{4k^2}$, and the same holds after multiplying by $a_i$. Equations (2)–(3) give (4).

The schedule must be fixed independently of the selector values. The argument does not address adaptive access, arbitrary nonlinear state updates, unrestricted rereads or symbolic preprocessing that changes the proof representation.

## 5. Research consequence and reproduction

The [earlier exponential expansion bound](selector_parity.md#2-a-lower-bound-using-all-the-input-data) allowed the possibility of sharing through polynomial-width linear states. The theorem above closes that possibility in the specified model, independently of the expansion bound. It does not settle the width of the earlier random family. The universal claim needs to hold on every input, so a different family suffices to refute it.

There is an important check against overinterpretation. On this family the odd flags imply the original checks, the gates compute a monotone function, and the links contradict its monotonicity. A proof handling these implications symbolically can be short. The lower bound concerns the work forced by encoding contradictions in the form studied here. It does not imply a time lower bound on every solver, a lower bound for the separate signed approximation model, or a conclusion about P versus NP or P versus BQP.

From `research/bqp-cancellation-geometry` run

```sh
python -B -m sudoku.selector_width_checks
python -B -m sudoku.selector_parity_checks
python -B -m sudoku.rank_selection_checks
```

The width checks exhaust the gate tables, odd flags through four slots, all 24 four-slot placements and all 16 selector strings for each placement. For these 384 cases they check one solution and a kernel basis of the coefficient system through the actual core lift and slot substitution. They also extract span programs for a three-bit majority circuit at eight placements with extra slots and check 24 shuffled schedules. These are finite checks of the reduction. The asymptotic claim depends on the proof and external theorem above.
