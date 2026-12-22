# How many combined directions suffice for the winner?

[Earlier depth theorem](influence_space.md) · [Implementation](projection_rounds.py) · [Checks](projection_rounds_checks.py) · [Run log](projection_rounds_checks.log)

**Follow-up.** [Choosing a direction from the gates](path_selection.md) proves a decrease per selection and a search bound when a low-defect sparse path exists.

For a chain of $m$ orthogonal projections, **one combined vector per test, updated in $O(\sqrt m)$ rounds, suffices for the promised decision**. The updates use a predetermined sequence of linear combinations and reflections. They never list the words in the earlier depth theorem. A separate certificate can check a cheaper approximate path using only two sums of squared errors.

The cost unit matters. There are $O(m)$ live vector slots and $O(m^{3/2})$ projection applications. Even one slot can be expensive to represent. Section 5 gives an exponential lower bound for the exact weighted diagrams used here, together with a one-direction certificate for the same family. The general cost of finding a compact certificate remains open in this project.

## 1. Check any proposed path

Use the [private-mask reduction](projection_influence.md) and [multiple-accumulator ordering](joint_turns.md). The input $v$ has norm one. Write $x_0=v$, $x_i=P_i x_{i-1}$ and $s=\operatorname{Re}\langle v,x_m\rangle$. Before any final output flip, $s=1-2p$. NO has $s\ge1/3$ and YES has $s\le-1/3$. A flip negates the sign. Here $m$ counts projections after the reduction. A chain of general unitary gates need not have this form.

Take **any** vectors $z_0=v,z_1,\ldots,z_m$. Let $Q_i=I-P_i$. Measure the part outside each passing space and the disagreement inside it by

$$
M=\sum_i\|Q_i z_i\|^2,\qquad
D=\sum_i\|P_i(z_i-z_{i-1})\|^2.
$$

Then the candidate sign $t=\operatorname{Re}\langle v,z_m\rangle$ satisfies

$$
|t-s|\le\sqrt M+\sqrt{mD}
\le\sqrt{(1+m/h^2)(M+h^2D)}\qquad (h>0).
$$

**Proof.** Set $u_m=v$ and $u_{i-1}=P_i u_i$. Telescope the pairings of $u_i$ and $z_i$. The difference at step $i$ is

$$
\langle Q_i u_i,Q_i z_i\rangle+
\langle P_i u_i,P_i(z_i-z_{i-1})\rangle.
$$

The first set of backward vectors has total squared norm $1-\|u_0\|^2\le1$, by Pythagoras. The second has total squared norm at most $m$. Apply Cauchy–Schwarz separately and then to the two scalar terms. No backward vector needs to be computed.

Thus $J=M+mD<1/18$ suffices to decide the promise. Larger values can still decide it when the interval excludes a side. All estimates here hold without the promise. A label obtained by excluding one side uses the promise.

## 2. Find the best path inside a supplied space

Take independent columns $B$ starting with $v$. Let $G=B^*B$ and $H_i=B^*P_i B$. For $z_i=Bc_i$, $c_0=e_1$, the exact objective is

$$
J=\sum_i c_i^*(G-H_i)c_i+
m\sum_i(c_i-c_{i-1})^* H_i(c_i-c_{i-1}).
$$

Only Gram matrices inside the chosen space are needed. No direction outside it is enumerated. In particular $G-H_i$ charges the full rejected norm even when the space is far from invariant.

The Hessian divided by two has diagonal blocks $G+(m-1)H_i+mH_{i+1}$, with $H_{m+1}=0$, and blocks $-mH_i$ between $i-1$ and $i$ for $i>1$. The right side starts with $mH_1 e_1$ and vanishes elsewhere. For a variation with zero initial value, zero cost forces $z_i=P_i z_{i-1}$ at each step, hence all variations vanish. This proves positive definiteness.

`fit_path(G,H)` solves these equations by block elimination in $O(mr^3)$ rational arithmetic operations at rank $r$. It reports the optimizing coordinates, $J$, the sign estimate and an outward-rounded error. The optimum cannot increase when the span grows, since old paths remain feasible. The sign interval itself need not shrink monotonically. Intersect valid intervals when refining. Obtaining the Gram data is separate work.

## 3. Construct shallow combined vectors without a guessed space

For $m\ge 1$ take $h=\lceil\sqrt m\rceil$ and $R_i=2P_i-I$. Start $y_i^0=0$. At round $k=0,1,\ldots$, set $z_0^k=v$ and compute

$$
z_i^k=\frac{y_i^k+h z_{i-1}^k}{1+h},
\qquad
y_i^{k+1}=R_i(2z_i^k-y_i^k).
$$

Every $z_i^k$ depends only on the old array and the input. The first recurrence is an affine prefix computation. All $m$ reflections can be applied in one layer after that computation. A serial program can stream the prefix and overwrite each slot. Count one reflection as one projection application plus vector arithmetic.

Let $\bar z_i=K^{-1}\sum_{k=0}^{K-1} z_i^k$. Output $t_K=\operatorname{Re}\langle v,\bar z_m\rangle$. Put $a=m+h^2$ and $\|y\|^2=\sum_i\|y_i\|^2$. The following bounds hold together.

$$
|t_K-s|\le \min\left\{
\frac{\sqrt a\,\|y^K\|}{2hK},
\frac{a}{hK},
\sqrt{\frac{a}{2hK}}
\right\}.
$$

In particular $K=\lfloor3a/h\rfloor+1$ gives error strictly below $1/3$. This is a bound on layers of projection applications. Each layer also requires vector arithmetic. For short chains the ordinary chronological product may use fewer applications and fewer layers.

**Proof of the first bound.** The update gives the identity

$$
(y_i^{k+1}-y_i^k)/2=-Q_i z_i^k-hP_i(z_i^k-z_{i-1}^k).
$$

Sum over $k$ before taking norms. The two terms are orthogonal at each $i$, so the averaged path has $M+h^2D=\|y^K\|^2/(4K^2)$. Apply section 1. This cancellation across rounds is why the certificate can use just the final array and the running sum of scalar readouts.

**Proof of the uniform bounds.** A fixed point is $y_i^*=x_i+h(x_i-x_{i-1})$. Its prefix is $x_i$, and the reflection preserves $x_i$ and negates $x_i-x_{i-1}$. These terms are orthogonal. Consequently

$$
\|y^*\|^2=\sum_i\|x_i\|^2+h^2(1-\|x_m\|^2)\le a.
$$

Let $e^k=y^k-y^*$ and $w_i=z_i^k-x_i$, so $w_0=0$. The old error is $w_i+h(w_i-w_{i-1})$ and the new one is $R_i(w_i-h(w_i-w_{i-1}))$. Subtract squared norms using the isometry of $R_i$ and sum in $i$.

$$
\|e^k\|^2-\|e^{k+1}\|^2
=2h\left(\|w_m\|^2+\sum_i\|w_i-w_{i-1}\|^2\right).
$$

Thus $\|y^K\|\le 2\sqrt a$, giving the second bound. Summing the equality over all rounds gives $\sum_k\|z_m^k-x_m\|^2\le a/(2h)$. Averaging and applying Cauchy–Schwarz gives the third.

**What is bounded?** At round $k$ each $z_i^k$ is a linear combination of projection words of length at most $k$ by induction. The span of $v,\bar z_1,\ldots,\bar z_m$ has dimension at most $m+1$ and contains a sufficient path at the stated cutoff. The entire construction uses $O(mK)$ vector operations and $O(m)$ live vectors, including optional running averages. This avoids generating a basis for all short words. A single vector can contain contributions from exponentially many words. The exact chronological path also has only $m+1$ vectors, but can use word depth $m$.

## 4. What survives approximation?

Section 1 checks arbitrary approximate paths, including paths obtained by truncating after every update. For a second option suppose the prefix is exact for the current array, but the reflection update adds an error $\delta^k$ to the new array. The first bound in section 3 still holds with $\|y^K\|$ replaced by $\|y^K-\sum_k\delta^k\|$. This follows by summing the perturbed update identity. A safe upper bound is $\|y^K\|+\sum_k\|\delta^k\|$. The unperturbed uniform bounds cannot simply be assumed in this setting.

There is also a sufficient tolerance for the entire run. The difference between an exact and a perturbed update from two arrays cannot grow before the additive error, by the same squared-norm identity with equal boundary inputs. Hence $\|y^K\|\le2\sqrt a+\sum_k\|\delta^k\|$, giving

$$
|t_K-s|\le\frac{a}{hK}+\frac{\sqrt a}{hK}\sum_k\|\delta^k\|.
$$

For instance $K>6a/h$ and mean array error at most $1/10$ suffice since $\sqrt a/h\le\sqrt2$. This tolerance is for the joint Euclidean norm over all $m$ slots. The implementation provides exact rounds and a separate path fit. It does not assume a cheap truncation oracle.

## 5. Exponential exact diagrams by round two, yet one direction suffices

Let $m=n$ be even and at least four. Use $n$ data bits and $n$ additional bits initially zero. At test $i$ (one-based), reject the joint event that data bit $i$ passes the zero line, all other data bits pass the plus line, and the first $i$ additional bits pass the plus line. Other additional bits are unrestricted. The native construction in `weighted_family` applies H on the plus-line wires, tests the all-zero condition by a reversible conjunction on clean scratch, taps the flag with a private fair mask, then undoes the preparation. The clean scratch subspace is preserved.

Write $v$ for the zero input. On the slice where the additional bits and scratch are zero, the amplitude of $Q_i v$ at data string $x$ is

$$
2^{-(n-1+i)}\mathbf 1[x_i=0].
$$

Each $Q_i v$ is a product vector. Each $R_i v=v-2Q_i v$ is cheap here as well, since adding the zero basis vector changes only one branch per level of a product diagram.

Set $r=h/(1+h)$. On the first round $z_i^0=r^i v$ and $y_i^1=2r^i R_i v$. On the second round the prefix recurrence gives

$$
z_n^1=r^n\left(v+\frac{2}{1+h}\sum_i R_i v\right).
$$

On the specified slice and away from $x=0$, its amplitudes are a common nonzero factor times $\sum_i 2^{-i}\mathbf 1[x_i=0]$. In any data-bit order, fix the first half to any nonzero assignment. Each residual function on the remaining bits equals a distinct constant plus the same nonconstant function, up to the common factor. Distinctness follows from uniqueness of finite binary subset sums. Two such functions cannot be proportional, since their differences between two fixed suffixes are equal and nonzero for a suitable pair of suffixes.

A weighted ordered decision diagram shares a node only for proportional residual functions. Fixing the other wires to zero can only remove nodes by bypassing their tests. Hence the full diagram needs at least $2^{n/2}-1$ distinct residual nodes. This lower bound concerns explicit exact representation of this aggregate in the specified model. A program could calculate a scalar readout without materializing it.

**The winner is easy on the entire family.** Take $z_i=v$ for all $i$. Then $D=0$ and

$$
M=\sum_{i=1}^n 2^{-(n-1+i)}=2^{1-n}(1-2^{-n})<1/8.
$$

The sign is at least $1-\sqrt M>1/3$. One direction proves NO without even invoking the promise. This is why a bound on the number of vectors and a bound on the cost of representing them must be tracked separately.

## 6. Reproduction and scope

Run `python projection_rounds_checks.py` from this directory. The native `solve` routine uses the framed actions and weighted diagram reader from [influence_space.py](influence_space.py). On a selected arm, the reflection of a zero test is a Z gate in the same frame. The other arm remains the identity. A shared integer denominator absorbs powers of $1+h$ and the powers of two from paired Hadamards. Each round adds at most $m\log_2(1+h)$ plus the largest frame Hadamard count in denominator bits, up to rounding. Intermediate integer magnitudes have polynomial bit length in the gate and round counts. Diagram node counts have no such guarantee. The caps apply to diagram operations and nodes. A stop retains the last completed interval.

| Check | Outcome |
| --- | --- |
| 700 native circuits, 523 with virtual selectors | All 226 promised cases decided correctly. 683 runs completed the full round count. The other 17 hit the 100,000-node cap. Every completed interval was checked against direct simulation. |
| 22-test NO and YES pair | The direct aggregate diagrams hit 100,000 nodes after 3 and 2 complete rounds, respectively. |
| Same pair in separately verified invariant spaces | Ranks 2 and 4. First certified decisions at rounds 7 and 9, versus a sufficient count of 29. |
| Minimum-defect fit on nested prefixes of those bases | First decisions at ranks 2 and 3. The checks verify the normal equations exactly. |
| Second-round lower-bound family | 3, 15 and 63 distinct residual nodes at 4, 8 and 12 data bits. Rank one excluded YES in each case. |
| Plane lines turning by $\pi/4096$ per projection | Floating-point sanity check only. The interval first excluded NO at round 59. The uniform count was 385. |

The invariant-space cross-check constructs the full small space by probing columns, with raised diagram budgets. It agrees with the direct runs at every round they completed. This is a separate computation and carries its own discovery cost. The rotating-line experiment compares against the analytic sign $-\cos(\pi/4096)^{4096}$.

The result proves a bound on combined vector operations for projection chains. General reflection chains lack the projection loss identity used above. Even inside the projection class, a polynomial-time classical algorithm still needs a way to produce and verify a cheap path from the gate list. Sections 1 and 4 give explicit error budgets for that task.
