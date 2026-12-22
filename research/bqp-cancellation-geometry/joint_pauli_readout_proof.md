# Joint rotations chosen by the readout

**Result.** The three-wire obstruction from the [local-basis proof](local_basis_readout_proof.md) has a gate-discovered joint coordinate system. More generally, the solver below tracks the measured sign as a bounded-degree Boolean function of commuting, possibly many-wire Pauli observables. It discovers coordinates from gate commutation and removes all redundant linear coordinates without enumerating their eigenvalue labels. It can further reduce the calculation using stabilizers of the actual prefix. For fixed degree the two sweeps have deterministic polynomial total cost, including attempts that stop.

On a constructed family, the new route obtains exact probabilities $1/4$ and $3/4$ where the previous combined entry point returned $[0,1]$. A different two-Toffoli example has no jointly Pauli-diagonal readout at the indicated cut. Arbitrary continuous rotations have no comparable representation-cost guarantee here.

Two ideas transfer from the physical workbench. R131 used commuting algebras to separate shared labels from quantum degrees of freedom. R136 pulled accessible measurements backward to determine which distinctions a process can observe. Here the dimensions count independent **measurement labels** in a circuit. The calculation makes no assumption about the number or origin of spatial dimensions. The use of Clifford circuits to diagonalize a given commuting Pauli set is established. The question addressed here is how to discover and update that set along an output-dependent trajectory. [R131](../../docs/quantum-index.md) · [R136](../../docs/quantum.md) · [Pauli-set diagonalization](https://www.nature.com/articles/s41534-024-00901-1)

## Three wires

Let $G$ be Toffoli with controls $a,b$ and target $t$. Pull the measured sign $X_aX_b$ back through $G$. On a computational string the two conjugating Toffolis disagree on whether to flip $t$ exactly when $a=b$. Thus

$$
G^\dagger X_aX_bG = X_aX_b\big[(I-Z_aZ_b)/2+(I+Z_aZ_b)X_t/2\big].
$$

The algorithm finds $P=X_aX_b$, $U=Z_aZ_b$ and $V=X_t$. They commute: $P$ and $U$ anticommute on each of two individual wires, so the two minus signs cancel. If $s,u,v$ denote their minus-eigenvalue bits, the entire sign is $(-1)^{s+(1+u)v}$. Conjugation by CNOT$(a;b)$ sends $P,U$ to $X_a,Z_b$. Keeping the three Pauli words symbolically has the same effect on the calculation and requires no added gate in the supplied circuit.

## Finding the dimensions a sign uses

Write a readout as $(-1)^{f(y)}$ on the eigenvalue bits $y$ of independent signed commuting Pauli words $A_1,\ldots,A_r$. Every binary label is attainable on the full register. Compute all translation periods $D=\{u:f(y+u)=f(y)\ \forall y\}$. The solver stores the products $A^w$ for a basis of $D^\perp$. These are sufficient because $f$ is constant on every coset of $D$.

This coordinate count is minimal among exact commuting-Pauli descriptions of the unrestricted operator. In the Walsh expansion of the sign, each frequency $w$ gives a distinct physical Pauli product $A^w$. A translation preserves the sign exactly when it is orthogonal to every nonzero-coefficient frequency. Their linear span is therefore $D^\perp$. By uniqueness of Pauli coefficients, every other exact commuting-Pauli description must generate that same support. The minimum is $r-\dim D$. A restriction to reachable prefix states can reduce it further.

The solver finds $D$ without computing a Walsh table. Begin with all translations. For derivative degrees $j=d-1,\ldots,0$, restrict to translations for which the degree-$j$ coefficients of $\Delta_u f=f(\cdot+u)+f$ vanish. On the surviving space, all derivatives already have degree at most $j$. Their degree-$j$ part is linear in $u$: the identity $\Delta_{u+v}f(y)=\Delta_u f(y+v)+\Delta_v f(y)$ preserves top-degree coefficients under the shift. Evaluate that part on a basis and take its binary kernel. This gives exactly the next space and includes the final constant-coefficient test. It extends the [earlier quadratic essential-coordinate calculation](cancellation_geometry_v25.py).

Take reduced echelon rows for $D^\perp$. Set nonpivot coordinates of the old $y$ to zero. Each pivot coordinate then directly equals its corresponding new bit. Restricting $f$ to this section produces the new polynomial without raising degree.

## Passing a Toffoli in the joint coordinates

Each Clifford gate in the native alphabet conjugates every signed word to another signed word. A Toffoli reflects the common minus eigenspace of the three commuting axes $T=(Z_a,Z_b,X_t)$. Associate to each gate axis a bit vector marking which current $A_i$ it anticommutes with. This vector is the translation it induces on the joint measurement labels.

If all three vectors are zero, the gate preserves the readout. If their span has rank one, let $s$ be its sole nonzero vector. The map from combinations of the three gate axes to translations has a two-dimensional kernel. For a kernel basis $h_1,h_2$, the words $T^{h_1},T^{h_2}$ commute with the readout axes and with one another. Add only linearly independent words and derive the signs of dependent words by actual Pauli multiplication. The marked minus sector requires the eigenvalue bit of each $T^h$ to equal the parity of $h$.

Let $B$ be the product of the indicators of these two affine equations. On $B=0$ the gate is identity. On $B=1$ the remaining gate-axis bit selects the marked sector, and the reflection acts as a representative Pauli outside the kernel, up to sign. Its conjugation translates the old labels by $s$ and leaves both kernel labels fixed. The exact new bit is

$$
f_{\mathrm{before}}(y)=f(y)+B(y)\,\Delta_s f(y).
$$

The derivative lowers degree by at least one and $B$ has degree at most two. Thus the temporary degree increases by at most one. The procedure minimizes coordinates again after the update. Rank at least two stops this rule. Such a stop alone does not prove that no other representation exists.

## Using the actual prefix

At each cut the existing forward track supplies a signed Pauli stabilizer subgroup $S$ for the prefix. Binary elimination computes the intersection of the joint-axis group with $S$ up to signs. Each intersection word fixes a parity of the $y_i$; the product signs determine its value. Also, conjugation by each stabilizer translates the joint labels by its anticommutation vector. All labels in one orbit of these translations have equal probability.

Substitution of the fixed parities is valid on every reachable state. One sweep continues with the resulting smaller readout; another preserves the unconditioned operator. At a quadratic cut, the solver feeds the affine support and uniform shifts to the [existing quadratic-sector calculation](quadratic_sector_proof.md). It bounds the sign over all the allowed orbits. In particular, a Clifford prefix on a basis input prepares a full stabilizer state. Measuring independent commuting Pauli words there gives the uniform distribution on the allowed affine space: in its character expansion only products in the state stabilizer survive. The quadratic average is then exact.

At most $n$ commuting independent Pauli generators fit on $n$ wires; a word needs two $n$-bit masks and a sign. For fixed degree $d$, even the temporary polynomial of degree $d+1$ has at most $\sum_{i=0}^{d+1}\binom ni$ monomials. The derivative of one monomial visits at most $2^{d+1}$ submasks. All kernel, parity and coordinate operations use binary elimination of polynomial size. The quadratic evaluator has polynomial bit cost by the earlier proof. There are two backward sweeps of at most $L$ gates, one forward stabilizer pass and, at the combined entry point, at most one call to the previous polynomial solver. This is a sufficient deterministic decision method, with an explicit abstention. It does not assume that all circuits satisfy the rank and degree conditions.

## A scalable separation on the original gate lists

For even $m\ge 2$ use $m$ disjoint triples $(a_j,b_j,t_j)$ and two additional fair controls per triple. Bell-pair the $a$ wires in successive pairs. Prepare each $b_j$ in $|+\rangle$. Prepare the targets in an X-basis cat state, so their X measurement bits are all the same fair bit $v$. The registers are initially independent. Before each Toffoli$(a_j,b_j;t_j)$, perform a controlled simultaneous flip $X_{a_j}X_{b_j}$ selected by the two extra controls. This uses CNOT, Toffoli, CNOT. It can change both controls of the following Toffoli. Finally measure the joint sign $P=\prod_j X_{a_j}X_{b_j}$ using Hadamards and CNOTs into one output.

Across the bank the raw joint bit is

$$
s+\sum_{j=1}^m(1+u_j)v_j,\qquad
(-1)^s=P,\quad (-1)^{u_j}=Z_{a_j}Z_{b_j},\quad (-1)^{v_j}=X_{t_j}.
$$

Each principal Toffoli has only one nonzero translation on the current joint axes. For an unprocessed triple only $P$ has components on that triple; after minimum-coordinate changes its appearance can be spread across generators, but the two control commutation vectors remain identical and the target vector is zero. The controlled simultaneous flip commutes with $P$, the equality checks and the target checks. Across its two encoding CNOTs the axes simply change coordinates. Thus the raw sweep crosses the whole bank at degree two. Without the prefix restriction the corresponding physical sign has $4^m$ nonzero Pauli coefficients, since every disjoint factor contributes four distinct nonzero products.

At the Clifford preparation cut, $s=0$ by the Bell pairs and the plus states. The parity of all $u_j$ is fair, since the corresponding Z product has zero mean on the independent $b$ register. It is independent of $v$. With $m$ even, the output bit therefore equals the product of two independent fair bits. Its probability is $1/4$; an output X gives $3/4$. This also proves that the new solver's raw sweep can obtain an exact result throughout the family.

| Wires | Gates | Prior combined entry | Joint-coordinate result |
|---:|---:|---|---|
| 40 | 111 | UNRESOLVED | $1/4$, NO |
| 40 | 112 | UNRESOLVED | $3/4$, YES |
| 60 | 167 | UNRESOLVED | $1/4$, NO |
| 60 | 168 | UNRESOLVED | $3/4$, YES |

The probability has both the derivation above and independent statevector checks at $m=2,4$. The larger instances were checked by the exact joint solver and the prior entry point. These are constructed comparisons, not estimates of average coverage. The new standalone route abstains on the earlier 340-gate witness; the combined entry retains the [previous local-frame solution](local_basis_readout_proof.md).

## Where rotations genuinely run out

Use two overlapping Toffolis in forward order, first $(a,t;b)$ and then $(a,b;t)$. Measure $X_a$ (a final Hadamard makes this a standard Z output). In the unique Pauli expansion of the sign before both gates, $X_a Z_t$ and $X_a X_t$ each have coefficient $+1/4$. They anticommute. The check calculates the coefficients exactly on the three wires. Since a function of jointly commuting Pauli coordinates has only mutually commuting Pauli terms, no Clifford rotation into a single commuting frame can represent this sign. This is a statement about the full observable at this cut.

One can quantify the remaining directions. For $m$ independent copies with the parity of the output bits measured, the physical sign is a tensor product. In one block all nonzero Pauli terms flip $a$, since both gates preserve $a$. Their pairwise binary differences span the five independent directions $X_b,Z_b,X_t,Z_t,Z_a$. The first four follow by comparing support terms with $X_a$; the last follows by comparing the words with masks $(X_aX_b,Z_aZ_b)$ and $(X_aX_b,I)$, then adding $Z_b$. These occurrences can also be read from the exact three-wire expansion. Across blocks, differences supply these five directions independently. All remaining support is generated by appending one global $\prod_j X_{a_j}$. The resulting binary span has dimension $5m+1$. Its commutation matrix has rank $4m+2$: the $b,t$ pairs give $4m$, and the global X word has a nonzero pairing with the $a$-wire Z span. Binary symplectic rank is invariant under Clifford conjugation.

Hence any representation placing this **Pauli support algebra** into commuting labels and fully quantum coordinates needs at least $2m+1$ quantum coordinates (each can contribute at most two to that rank). The tensor product itself is still succinct. This highlights a next candidate beyond one rotated frame: retain small noncommuting blocks when their joint contribution can be combined without expanding the tensor product. There is no claimed lower bound for more general simulators or for the original fixed-input decision problem.

## Reproduction

Run the following in the research directory.

    OPENBLAS_NUM_THREADS=1 python joint_pauli_readout_checks.py
    OPENBLAS_NUM_THREADS=1 python local_basis_readout_checks.py

Checks include 160 small period and minimality comparisons, 141 accepted Toffoli identities compared term for term with direct Pauli conjugation, 19 rank stops, 180 independent random statevector comparisons (173 exact), both promised labels, and exact support-algebra rank checks for up to three copies of the obstruction. [Solver](joint_pauli_readout.py) · [Checks and circuit generators](joint_pauli_readout_checks.py)
