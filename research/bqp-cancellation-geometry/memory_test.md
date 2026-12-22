# Can a redundant memory survive correlated bit flips?

[Compiler guide](compiler_guide.md) · [Previous theorem](promise_width.md) · [Reproducible checks](memory_test.py) · [Run log](memory_test.log)

**Result.** With 243 data qubits and a 25% flip probability for each, the computed logical error probability was about $6.18\times10^{-7}$ for independent flips and $1/4$ with a shared cause. In both cases the existing compiler received only gates and the measured wire. This is an idealized error-correction calculation. It tests a bit-flip channel with perfect encoding and recovery. It is neither a hardware experiment nor a test of protection from arbitrary noise.

**Why this advances the proof.** Even *after* exhaustive affine cancellation, a promised measurement can require linearly many independent parity restrictions to become quadratic. The same residual calculation can be evaluated using only two numbers per subtree. The lower bound applies to partitioning into quadratic slices. The upper bound uses a specific tree structure. This distinction is important when looking for a general polynomial-time compiler.

## 1. The experiment

Use a full ternary tree with $n\ge3$ leaves and $m=(n-1)/2$ internal nodes. The balanced case with $L$ levels has $n=3^L$. Initialize one data qubit with H and copy its computational-basis label onto the other data qubits and a noiseless reference by CX. This makes an entangled state. For each data qubit implement a controlled flip using two environment bits prepared with H. Keep all environment wires, so distinct noise labels are orthogonal.

* **Independent.** Use a separate pair $x_i,y_i$ for each leaf. The flip is $x_i y_i$.
* **Shared.** Use the same first bit $x$ for every leaf and a fresh $y_i$ for the second. The flip is $x y_i$. When the shared bit is zero no flip occurs. When it is one the flips are independent fair bits.

At each internal node apply CX from the first child to the other two, then CCX from those two back to the first. Its new value is the majority $a+(a+b)(a+c)$ over binary arithmetic. Keep the other wires. Compare the decoded root with the reference by CX. One on the measured qubit means disagreement. Complementing the output gives the opposite promised answer. This tests logical bit disagreement, not a full quantum process fidelity.

Majority commutes with complementing all children, so the initial logical bit drops out of the comparison. On independent subtrees with error probabilities $a,b,c$ the parent error is $ab+ac+bc-2abc$. For equal probabilities the update is $3p^2-2p^3$. It is monotone in each input on the unit cube and keeps errors at or below $1/4$. In the shared case the two conditional failure probabilities are zero and one half by complement symmetry. Both models are always promised. For background on the three-qubit code see [IBM's repetition-code tutorial](https://quantum.cloud.ibm.com/docs/en/tutorials/repetition-codes) and [majority-vote calculation](https://eu-de.quantum.cloud.ibm.com/learning/en/courses/tools-for-quantum-advantage/error-correction-ii).

| Data qubits | Independent failure probability | Shared failure probability | Independent core bits | Largest joint scope used, independent |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 0.15625 | 0.25 | 8 | 6 |
| 9 | 0.0656127929688 | 0.25 | 32 | 5 |
| 27 | 0.0123501845906 | 0.25 | 104 | 8 |
| 81 | 0.000453813703585 | 0.25 | 320 | 10 |
| 243 | 0.000000617653710 | 0.25 | 968 | 12 |

The calculation compares exact fractions before rounding. The shared model left zero core bits at every size. At 243 data qubits the independent circuit had 730 wires including environment and reference, 1,337 gates and 1,704 original path bits. The solver counted 38,470 joint table assignments after reductions. That counter excludes preprocessing. No speed advantage over the elementary recurrence is claimed.

Run **python memory_test.py** from this directory with Python 3.12. The script also tests 60 randomly shaped trees with both models and eight small cases against explicit state simulation. The frozen V2 benchmark and the [compiler](promise_width.py) are unchanged.

## 2. Deriving the residual phase from native gates

The following steps use only the [affine-difference rule](promise_width.md) until the final residual phase is reached. This matters because merely writing a different formula with the same answer would not establish a bound on the compiler's core.

**Merge the two histories.** First retain the H gates around every classical target update, before canceling adjacent pairs. Inserting or removing a consecutive HH on a wire is compatible with affine reduction. An intermediate bit $b$ contributes $b(a+c)$ between endpoints $a,c$. Summing it identifies the endpoints with the appropriate factor of two, canceled by the two H normalizations. When both endpoints are fixed zero this is just a free bit. The generated circuits have only a preparation layer of H before the classical operations. Every operation is in the output cone and there are no repeated identical updates separated solely by disjoint wires.

For a reversible update $r'=r+f$ with target $r$ and control function $f$, the two H gates and diagonal phase introduce a multiplier $u$ with term $u(r+r'+f)$. In the doubled measurement the two sides have identical prepared input bits. Work forward in the order of the original updates. Assuming the old bits have already been identified, shifting the two multipliers of a matching operation together has affine difference $r'_{\rm left}+r'_{\rm right}$. Sum along that direction to identify the new bits, retaining one multiplier for the ordinary update equation. If the targets already meet at the center the difference is zero and the extra direction is free. No later operation uses a multiplier as a control. The central measurement supplies the final comparison bit as a linear phase. This leaves the forward circuit equations with one binary Fourier multiplier per update, normalized by one half per equation, and a uniform average on the preparation bits.

**Keep only the nonlinear controls.** At node $v$ write $A_v,B_v$ for the two differences produced by its CX gates and $j_v,k_v$ for their equation multipliers. All other intermediate data values enter the phase at most quadratically. They occur as linear terms, as values in update equations, or as controls of CX. The nonlinear controls are exactly the environment pairs and the retained $A_v,B_v$. Summing an intermediate data value thus solves an affine equation for its defining multiplier. Equivalently, if its terms are $u(r+f)+rL$ with $L$ affine, summing $r$ sets $u=L$ and leaves $fL$. Process the data values backwards. The encoding label cancels against the reference and is free.

Propagate a coefficient $q$ down the tree, starting at $q_{\rm root}=1$. For node $v$ with children $a,b,c$, the phase contribution before eliminating child values is

$$
q_v(a+A_v B_v)+j_v(A_v+a+b)+k_v(B_v+a+c).
$$

Consequently the incoming coefficients at the three children are

$$
q_a=q_v+j_v+k_v,\qquad q_b=j_v,\qquad q_c=k_v.
$$

The residual terms at the node are $q_v A_v B_v+j_v A_v+k_v B_v$. Each independent leaf contributes $q_i x_i y_i$. At the root sum the two difference bits by affine elimination, producing $2(-1)^{j_r k_r}$. The phase is now

$$
P=j_r k_r+
\sum_{v\ne r,\ {\rm internal}}(q_v A_v B_v+j_v A_v+k_v B_v)
+\sum_{i\ {\rm leaf}} q_i x_i y_i.
$$

Before the root elimination the normalization divides by $2^{2n+2m}$ for the fair noise bits and two equation multipliers per node. Thus the measured sign is $2^{-(3n-2)} Z(P)$ where $Z$ is the raw signed sum. The core has $2n+2(m-1)+2m=4n-4$ variables. Its amplification exponent is $d=(4n-4)-(3n-2)=n-2$.

For the shared model replace each $x_i$ by $x$ and use the appropriate uniform noise normalization. Simultaneously shifting all $y_i$ gives difference $x\sum_i q_i=x$ because the three child coefficients sum to their parent's coefficient. The affine rule therefore enforces $x=0$. The remaining difference bits vanish by summing the lowest node multipliers first and working upward, using the expression before root elimination. Any leftover noise variables are free. This explains why the more correlated case is simpler for this pass.

## 3. A general lower bound after all affine cancellations

Consider any phase whose only cubic terms are

$$
\sum_{i=1}^M \ell_i(t) u_i v_i,
$$

with disjoint pairs $u_i,v_i$ outside the $s$ selector bits $t$. Each $\ell_i$ is a nonzero linear form and together they span the selector dual. All terms of degree at most two are arbitrary.

**Claim.** Its cubic radical is zero, and the minimum codimension of a nonempty affine slice on which it is quadratic is exactly $s$.

**Proof.** Contract the third difference with a direction having a nonzero selector component. On the pair coordinates the resulting bilinear form has a nonsingular two-by-two block wherever the corresponding linear form is one, hence at least one. For a direction supported only on pairs, choose a moved coordinate and contract against its mate and a selector where that pair's form is one. This proves the radical statement.

Let $W$ be the direction space of a quadratic slice. Its selector projection has dimension $b$. The linear forms restricted to that projection span its dual. Choose $b$ independent ones and take a direction in $W$ making them all one. Its contraction on the pair space has rank at least $2b$. The subspace of pure pair directions in $W$ must be totally isotropic for this contraction, since the third difference vanishes on $W$. Its codimension in the pair space is at least $b$ because deleting one row and matching column lowers rank by at most two. Thus $\dim W\le b+(2M-b)=2M$. The slice has codimension at least $s$. Fixing the selectors attains equality. The argument also applies after any invertible affine change of coordinates.

**Application.** The leaf coefficients $q_i$ are affine functions whose sum is one. Conversely, any odd-parity vector of leaf coefficients determines the coefficient of every subtree by summation, then $j_v,k_v$ by reading its second and third children. The linear parts of the leaf coefficients therefore span all $2m=n-1$ selector dimensions. Every proper subtree has a nonempty proper set of leaves, whose parity varies on the odd-parity hyperplane. Every pair in the displayed phase has a nonzero linear coefficient. The claim applies, proving that this really is a terminal core by the previous order theorem.

Every complete partition into quadratic affine slices now requires at least $2^{n-1}$ nonempty leaves, even with adaptive choices. At $n=243$ this is $2^{242}$. The bound excludes neither exact symbolic summation nor reuse, pruning, or deciding only the sign. In particular it is not a lower bound on the table fallback or on classical simulation in general.

## 4. Two numbers suffice when the tree is available

Define $M_v(q)$ as the raw partial sum in a subtree with incoming coefficient $q$, retaining the root pair until the end. A leaf sends $(4,2)$ by summing its two noise bits. For internal nodes let

$$
K(q,j,k)=\sum_{A,B}(-1)^{qAB+jA+kB}.
$$

For $q=0$ this is four if $j=k=0$ and zero otherwise. For $q=1$ it is $2(-1)^{jk}$. Sum just four terms for each incoming value,

$$
M_v(q)=\sum_{j,k} K(q,j,k) M_a(q+j+k) M_b(j) M_c(k).
$$

Then $M_r(0)=2^{3n-1}$ and $M_r(1)/M_r(0)=1-2p$. Induction on the subtrees proves the recurrence by distributivity. There are linearly many integer operations on numbers of $O(n)$ bits. The two entries describe how a subtree responds to either possible incoming coefficient. No list of full selector assignments is needed.

This tree algorithm is an independent check, separate from the gate-only run. The tree is given to the check. The gate-only compiler obtained the reported answers without receiving a tree or a noise model. There is no proof that its greedy table schedule always stays narrow. The general research question is whether the compiler can discover sufficiently small responses across cuts of arbitrary reachable cores and bound the total work of composing them. See [block interfaces](block_compiler.md) and [reuse](reuse_compiler.md).
