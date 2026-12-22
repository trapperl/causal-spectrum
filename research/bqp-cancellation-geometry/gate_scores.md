# Choosing a useful gate direction without constructing it

[Previous selection rule](path_selection.md) · [Scalar solver](gate_scores.py) · [Tests](gate_scores_checks.py) · [Run log](gate_scores_checks.log)

**Follow-up.** [Interval refits and local progress](interval_refit.md) show which scalar measurements can remain open and give a sufficient precision for repeated updates.

**What the gates tell us.** Once the current fit has been computed, its small matrices already certify a useful next direction. No new gate evaluation is needed to select it. This works for every chain of orthogonal projections, including noncommuting and repeated tests. The number of additions needed for the promise is polynomial even without the previous sparse-path hypothesis.

**What still costs work.** To use the new direction we need the next set of scalar overlaps. We give a circuit construction for obtaining them without forming the candidate state vector. Its intermediate tables can still grow exponentially. Section 5 also shows that estimating the exact importance of a specified candidate can encode an arbitrary promised circuit decision. Fortunately the selection proof only needs a lower bound.

## 1. What counts as importance?

Use the [projection readout](projection_influence.md) and [multiple-target reduction](joint_turns.md). Let $x_0=v$ be a unit input and $x_i=P_i x_{i-1}$ for $m\ge1$ orthogonal projections. The sign $\mu=\langle v,x_m\rangle$ is at least $1/3$ for NO and at most $-1/3$ for YES before any output complement.

Let $B$ have independent columns starting with $v$, span $W$ and projector $\Pi$. At the current fit, $z_i=Bc_i$ minimizes

$$
J=\sum_{i=1}^m \big(\|(I-P_i)z_i\|^2 + m\|P_i(z_i-z_{i-1})\|^2\big),\qquad z_0=v.
$$

From [the path certificate](projection_rounds.md), $\|z_i-x_i\|\le\sqrt{2J}$ at every time. To get the vector inequality apply the telescoping argument to the prefix with an arbitrary unit terminal vector. The drift weight $m$ is at least the prefix length. Thus $J<1/18$ suffices for the promise. The code also uses the sharper interval from the previous note.

The half-gradient $g_i$ is orthogonal to $W$ by stationarity. For a unit direction $d$ outside and orthogonal to $W$, define $S(d)=\sum_i |\langle d,g_i\rangle|^2$. Refitting after adding $d$ reduces $J$ by at least $S(d)/(1+4m)$. Indeed the quadratic part on any variation $h$ starting at zero is at most $(1+4m)\sum_i\|h_i\|^2$. Substitute $h_i=-d\langle d,g_i\rangle/(1+4m)$.

This is a measure of how much a direction can help the certificate. It does not claim that removing a gate changes the output by that amount.

## 2. A length difference that cannot disappear everywhere

The fit already supplies $G=B^TB$ and $H_i=B^TP_i B$. Define

$$
T_i=(I-\Pi)P_i B,\qquad K_i=T_i^TT_i=H_i-H_iG^{-1}H_i.
$$

Only $K_i$ is evaluated. Differentiating the objective and dropping the zero component of the gradient in $W$ gives

$$
g_i=T_i a_i+T_{i+1}b_i,\quad
a_i=(m-1)c_i-mc_{i-1},\quad b_i=m(c_i-c_{i+1}).
$$

Omit the second term at $i=m$. Put $A_i=\|T_i a_i\|$ and $D_i=\|T_{i+1} b_i\|$, with $D_m=0$. The squares of both lengths are small quadratic forms. Their relative angle requires extra information.

**Theorem.** At any fit,

$$
\boxed{\max_i |A_i-D_i|^2\ \ge\ \frac{J}{2m^2}.}
$$

When $J>0$ take the longer contribution at a maximizing index and normalize it as $d$. Its inner product with $g_i$ has magnitude at least $|A_i-D_i|$ regardless of the angle. Its recipe is one projection applied to a linear combination of retained directions. We can add that unnormalized projected combination since its component in $W$ makes no difference to the enlarged span.

**Proof.** First, on any chain realizing the small matrices, the exact path has zero defect. Pair the fitted defect with the difference between the fitted and exact defects. By linearity of the defect map on variations,

$$
J=\sum_i\langle g_i,z_i-x_i\rangle
\le \sqrt{2J}\sum_i \|g_i\|.
$$

Now change the chain for purposes of the proof. Conjugate each occurrence of $P_i$ by an orthogonal map fixing $W$ pointwise. This preserves $G,H_i$, the entire restricted objective, the fitted coefficients and $J$. On $W^\perp$ it rotates both contributions from that occurrence by the same arbitrary orthogonal map.

Choose these rotations from left to right. After the rotation at $i$ is fixed, rotate the contribution $T_{i+1}b_i$ to point opposite the already fixed $T_i a_i$. If either is zero there is no constraint. This choice affects the following row but leaves all earlier rows fixed. The last row has a single term. The resulting chain attains $\|g_i'\|=|A_i-D_i|$ **simultaneously** in every row. This is possible because the couplings form a path. Even identical original projections may be rotated independently in this auxiliary chain. The inequality just proved only requires orthogonal projections, so the auxiliary chain need not be realizable by the original gates.

Apply that inequality to the rotated chain and its own exact path. The result is $\sum_i|A_i-D_i|\ge\sqrt{J/2}$ for positive $J$. Taking the maximum and squaring proves the claim. At zero defect it holds trivially.

## 3. A rational implementation and a bound on the whole search

For nonnegative squared lengths $x,y$ use

$$
q(x,y)=\frac{(x-y)^2}{2(x+y)},\qquad q(0,0)=0.
$$

This is between one half and all of $(\sqrt x-\sqrt y)^2$. Select a row maximizing $q$, with value $Q\ge J/(4m^2)$. Write its larger contribution as $u=T_j a$ and the smaller length as $D$.

For any proposed coefficient vector $w$ with $T_jw\ne0$, calculate

$$
C=\frac{(w^TK_j a)^2}{w^TK_j w}.
$$

When $C>D^2$, the normalized new component has score at least $q(C,D^2)$ by the triangle inequality in that row. Try individual existing columns $w=e_k$ first and take the first one with this certificate at least $Q/4$. Otherwise round $a$ to a dyadic vector $w$ and use the same check. These tests include rejected candidates and require no new scalar contraction.

**Why rounding suffices.** All fits satisfy $J\le m$ by taking $z_i=0$ for $i>0$. Hence $\|z_i\|\le 1+\sqrt{2m}$. The unrounded combination $Ba$ has norm at most $2m(1+\sqrt{2m})$. Inductively keep each stored column's norm at most $8m^2$, starting with $v$. At rank $r$, choose a power of two $d>1024rm^3$ and double it if necessary until $8rm^2/d\le\sqrt Q/8$. Rounding coefficients to multiples of $1/d$ gives $\|B(w-a)\|\le8rm^2/d<1$ and the projected error is no larger. Projection cannot increase norm, proving the column bound.

Set $\epsilon=\|T_j(w-a)\|$. The component of $u$ along normalized $T_j w$ is at least $\|u\|-2\epsilon$. It exceeds $D$ by at least $3\sqrt Q/4$. Therefore $q(C,D^2)\ge9Q/32>Q/4$. A positive certificate guarantees independence. While the promise is undecided $J\ge1/18$, so only $O(\log(rm+1))$ fractional bits are needed for this rounding.

**Guaranteed decrease.** The accepted direction satisfies

$$
S(d_{\rm new})\ge\frac{J}{16m^2},\qquad
J_{\rm new}\le\left(1-\frac{1}{16m^2(1+4m)}\right)J.
$$

Consequently more than $16m^2(1+4m)\log(18m)$ additions suffice to reach $J<1/18$ from the worst initial bound. This counts additions assuming exact access to the scalar data for every refit. It gives an explicit progress guarantee for this adaptive selection rule. A chronological path also has a short formal description. Neither fact settles the computational cost of evaluating that description.

The solver stores each new column as a recipe $B_k=P_{j_k}\sum_{l<k}w_{kl} B_l$, where $B_0=v$. No amplitudes of $B_k$ are requested. There are $O(r^2)$ coefficients. For the native gates every projected word has paired Hadamards. After removing the common uniform-selector normalization, denominators are dyadic with exponent increasing by at most the frame Hadamard count plus the recipe rounding bits per level. The column norm bound then bounds amplitude numerator lengths. Gram entries also have polynomial bit lengths. Fit coordinates and inverses are ratios of minors of polynomial-sized rational matrices, which bounds the integer parts of the rounded weights even for ill-conditioned columns.

## 4. Closed scalar calculations from gates

For a specified candidate $y=P_j Bw$, put $d=(I-\Pi)y/\|(I-\Pi)y\|$. If its exact score is wanted, then

$$
S(d)=\frac{\sum_i |\langle y,g_i\rangle|^2}{w^T K_j w}.
$$

Expand each $g_i=z_i+P_i Ba_i+P_{i+1} Bb_i$ before taking the inner product. The only extra data are entries of $B^TP_jP_i B$. The optional `exact_score` computes them directly from scalar gate contractions. The default `select` never requests these extra entries.

To refit, the overlap of a new column with the old columns is $H_j w$, and its squared norm is $w^TH_jw$. For the generating projection its new compressed row is the new Gram row, since $P_j y=y$. Other compressed entries are closed expressions $\langle B_k,P_i B_l\rangle$. Through rank $r$ with $u$ distinct tests, at most $O((u+1)r^2)$ such scalar queries are needed, counting the original fit. The code reuses identical expressions and their reversals and collapses adjacent identical projections.

**How a recipe becomes one scalar network.** On each side of the requested overlap, start one unit of binary flow at the desired column. At an active recipe node choose exactly one earlier parent, weighting the edge by its signed coefficient. All inactive edges have weight one. Local sum constraints split or merge flow. Indices strictly decrease to zero. Each allowed flow describes one term of the recursive expansion. Summing flows in the network implements linearity without first listing all paths. Denominators are powers of two and are cleared at each node, including a compensating numerator on an inactive node.

Apply enabled projections in increasing recipe order on the input side and decreasing order on the return side. A framed projection runs the frame, filters the tested bit and runs the reversed frame. Disabling only the filter leaves the identity. A virtual selector is a single shared binary variable wherever it occurs, averaged once. H introduces a path bit and the factor $(-1)^{ab}/\sqrt2$ for incoming and outgoing bits $a,b$. Reversible gates compose local Boolean functions. The program replaces large intermediate Boolean expressions by local equality constraints on fresh bits. The two endpoints fix the data wires to zero.

**Cost boundary.** This network has polynomial description size. Eliminating a binary variable whose incident factors involve $w$ variables in total costs order $2^w$ times polynomial overhead. The program uses a greedy order and records the largest such width. Its work meter charges the incident factor count times $2^w$ at each elimination. Network construction, finding the order and small rational algebra are separately polynomial. Logarithmic elimination width throughout the polynomial sequence of queries gives polynomial time with adequate budgets. There is no general width guarantee here. Even the initial one-test overlap can encode an arbitrary acceptance probability, by testing a source output in its preparation frame.

## 5. A score can reveal a decision the outer circuit does not need

Take an arbitrary source circuit on zero input, output-one probability $p$. Add two independent fair bits. Let $V$ prepare the source, those bits and a clean helper holding their AND. Write $D=V^T(I-2E)V$, with $E$ testing that both the helper and source output are one. On their common zero input $v_0$,

$$
r=\langle v_0,Dv_0\rangle=1-p/2\in[1/2,1].
$$

Add a zero flag. Use the three projections $A,C,C$ in that order, with $A=(I+X_{\rm flag})/2$ and $C=(I+X_{\rm flag}\otimes D)/2$. These are native masked tests. For $A$ use H on the flag before the tap and undo it. For $C$ run $V$, put H on the flag and flip that flag controlled by the helper and source output before the two taps. The circuit generator is `challenge` in the tests.

The outer sign is $(1+r)/4\ge3/8$, always NO. In the initial one-dimensional space all three compressed entries equal $1/2$. The fit coefficients are $(1,57/97,36/97,27/97)$, independent of the source. For the extension $Cv$, the normalized new component is $d=|1\rangle\otimes Dv_0$. Its three signed gradient components are

$$
\frac{63-177r}{194},\quad -\frac{36}{97},\quad -\frac{27}{97}.
$$

Thus $S(d)=((177r-63)^2+72^2+54^2)/37636$ increases on the specified interval. If the source is NO then $S(d)\ge60961/150544$. If it is YES then $S(d)\le11125/37636$. Even after additive error $1/20$, the threshold $7/20$ separates the cases.

An efficient general estimator with this accuracy would therefore decide arbitrary promised source circuits in the same gate model. This is a reduction, not an impossibility proof. In particular it does not force the solver to ask this question. The length certificate is computable from the initial compressed entries alone. Later refits can still encounter difficult overlaps.

## 6. Reproduction

Run `python gate_scores_checks.py` in this directory. The code uses the Python standard library. The default caps are rank 8, width 14 and five million charged elimination units. Caps preserve every completed interval. The two archived 22-test runs use width 16 and forty million units.

| Check | Result |
| --- | --- |
| 700 native masked circuits, default caps | All 226 promised answers correct, 221 at rank one and five at rank two. Ten off-promise runs reached a cap. |
| Exact importance audits | 89 certified lower bounds checked against exact scores, including 27 mixed inputs |
| Independent expansion | 144 scalar overlaps matched the earlier diagram implementation on small recipes |
| Flat family from the previous note | At 64 and 256 payload bits, rank two and peak width nine. Identical tests simplify by idempotence. |
| Archived NO | Exact at rank two, 50 scalar queries, peak width 11 |
| Archived YES | Rank three, 96 scalar queries, peak width 15. The default width stops at rank one. |
| Three-test reduction | Exact formula checked at five source probabilities and the threshold inequalities verified rationally |

The result closes the question of finding a guaranteed improving direction from a completed fit for projection chains. It leaves open how to obtain enough information for the next fit when a scalar contraction is too wide. The proof uses projection identities and does not extend as stated to arbitrary reflection chains.
