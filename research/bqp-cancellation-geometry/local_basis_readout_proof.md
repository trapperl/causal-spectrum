# Keeping an X readout compact on reachable prefix states

**Result.** The gate list of the unchanged 82-wire, 340-gate witness now gives a deterministic **NO** certificate. The final Hadamard changes the measured sign to $X_{81}$. The new solver follows it backward in local X/Z bases. At cut 292 it proves agreement on the reachable prefix with $Z_{56}$. The remaining 255-gate cone has the earlier probability bound $[0,1/2]$. The independently checked probability of the full circuit is $97576081/536870912$.

**Theorem.** Given a cut, a wire and a requested X or Z measurement, the longest preceding segment whose gates are signed basis permutations in a moving local Hadamard basis can be found in polynomial time. Here each explicit Hadamard toggles its wire's basis and every other gate leaves the basis fixed. The endpoint bases of unmeasured wires are unknown. With fixed forward block size $b$ and backward Boolean degree limit $d$, combining this search with reachable-support reductions and polynomial single-wire fallbacks has polynomial **total** cost. With $b=4,d=3$ this procedure recovers the source readout for the whole family of rotated linked layouts defined in the [previous proof](reachable_readout_proof.md), for any number of cells. Recovering the source problem gives a decision whenever its cone is decided by the fallback or a further reduction.

## How the solver discovers the bases

At each boundary choose a product frame $H^f$, one bit per wire. Bit zero denotes the computational basis and bit one the Hadamard basis. Pin the measured wire's endpoint bit to its requested axis. Moving backward through $H_q$ toggles $f_q$ and has identity matrix between the two successive frames.

Each X, CNOT or Toffoli gate is a reflection. It gives a minus sign on the common minus eigenspace of its Z control axes and its X target axis. After changing local bases, each axis is still X or Z. On the sector where all Z axes are minus, the action on the $k$ X axes is $I-2|-\rangle^{\otimes k}\langle-|^{\otimes k}$, with the zero-axis case understood as the scalar minus one.

* If $k=0$, the reflection is diagonal. It leaves a diagonal readout unchanged.
* If $k=1$, it flips the unique X-axis bit, conditioned on all other axes. The effective target can differ from the physical target.
* If $k\ge2$, the active matrix has nonzero diagonal and off-diagonal entries in every column. It is not a signed permutation of computational strings in this frame.

Thus every pair of axes in a gate gives one constraint: at least one of the two axes must be Z. The frame at that gate equals the endpoint frame XOR the known parity of intervening Hadamards on each wire. Each pair constraint is therefore a binary clause in the unknown endpoint bits. There are at most three clauses per gate. The measurement pin adds one unit clause. This proves necessity and sufficiency for **gatewise** compatibility on a specified segment.

The implementation uses strongly connected components of the implication graph and a topological order to find a satisfying assignment. Extending the segment backward only adds constraints. Binary search finds its earliest feasible start in $O((n+L)\log(L+1))$ graph work for $n$ wires and $L$ gates, apart from bit-indexing costs. The earlier [complementary phase split](chain_cancellation_proof.md) also used 2-SAT, on a different set of constraints. The new variables describe physical measurement bases for primitive gates. [Aspvall, Plass and Tarjan](https://doi.org/10.1016/0020-0190(79)90002-4)

There is a useful invariance for the **raw** readout. If two frames work on the same segment, its pulled physical sign is diagonal in both bases at every shared cut. On a wire where they differ it commutes with both $X_q$ and $Z_q$, so it acts as identity there. On the wires that affect the raw Boolean bit its axes and truth table consequently agree. In particular, choosing a solution that extends further into the circuit cannot increase the raw degree on the shared suffix. Reachability-based rewrites can introduce new variables, so we make no claim of finding the best reduced trajectory over every frame.

## Joining the two directions

In the current frame track the **measured bit** as a multilinear Boolean polynomial $Q$, with sign $(-1)^Q$. A conditioned flip with effective target $y$ substitutes $y+\prod z_j$ for $y$, where addition is XOR. A diagonal phase commutes with the sign, even on a coherent state. A Hadamard changes the basis label instead of expanding the polynomial.

The forward pass retains the previous solver's certified local subspaces $S_B$ on disjoint blocks of at most $b$ wires. At a cut it rotates the subspace **columns** by $H^{f_B}$ before taking their nonzero rows. Rotating just the list of populated strings would lose interference information. The true state lies in the tensor product of the rotated subspaces, with arbitrary entanglement allowed within that containment. The earlier monomial-column reduction then checks equality of readouts on the product of the local allowed rows. Its replacement degrees never increase. Equality here ensures agreement in measured probability on the actual state.

The search follows a raw and a support-reduced trajectory. If one exceeds its degree allowance, the other can continue. Agreement with one frame bit yields a question about an X or Z measurement of a single physical wire at an earlier cut, optionally complemented. A constant gives an exact probability. At the initial cut the computational input is fixed on Z-frame coordinates and independent uniform on X-frame coordinates for diagonal readouts. If the pinned polynomial is quadratic, the program uses the project's exact quadratic Gauss sum. Unknown input phases in the rotated description never enter this diagonal average.

For fixed $b,d$, each block rotation adds at most $b$ unnormalized Hadamards to the exact local calculation with polynomial bit sizes established in the [reachable-support proof](reachable_readout_proof.md). One gate substitution raises degree by at most one before reduction, so there are at most $\sum_{j=0}^{d+1}\binom nj$ intermediate monomials. At most $4n(L+1)$ distinct questions are processed, indexed by cut, wire, axis and complement. Each question gets one frame search, one scan and at most one call to the specified polynomial fallback. No tree over the $2^{n-1}$ unpinned endpoint frames is required.

## The 340 gates and the scalable family

In the previous rotated construction, the copy into the fresh target is written as a controlled Z and the corrections as controlled-controlled Z gates, with Hadamards on different physical helper wires. In the appropriate moving frames these have the same bit updates as the original classical tail. Its primitive basis changes are visible to the clause construction; the solver receives no gate grouping or copy of the unrotated circuit.

Immediately after the encoded copy and before the corrections, the physical observable has the form

$$
X_t\,(-1)^{\sum_{j=1}^m c_jd_j+(c+ab)d},
$$

with the last term on the separate final cell. Each ordinary cell contributes one controlled-Z factor with four nonzero Pauli coefficients. Their disjoint supports give at least $4^m$ distinct Pauli words in an explicit expansion. In the local frame the same observable is a single Boolean sign with a target bit and a degree-three phase. By the cut just after the source, the raw bit is

$$
t+o+\sum_{j=1}^m (a_jb_j+c_jd_j)+ab+(c+ab)d .
$$

It has $2m+5$ monomials and degree at most three throughout this segment. There is a natural feasible frame extending from the output through the links to that cut, returning to computational coordinates there. The raw observable is independent of any wire on which another feasible frame differs. Rotating unused wires does not change which patterns of the **used** coordinates appear in the projection of a local subspace's basis support: this follows by taking the marginal on those coordinates, or by invariance of the norm of each vector slice. Thus the support equality below is available in the frame actually found.

At the source cut $t=0$, $a_jb_j=c_jd_j$ on every ordinary cell's reachable rows, and $ab=(c+ab)d$ on the last cell's rows. This reduces the measured bit to $o$ without expanding the Pauli sum. The same argument can be applied at each intact nested layer with disjoint fresh cells; the count of distinct cut questions already bounds the composition. The source itself can be arbitrary and can remain unresolved.

| Input | Verified outcome |
|---|---|
| Unchanged 340-gate, 82-wire circuit | Old combined solver UNRESOLVED. New solver NO with interval $[0,1/2]$. At most 15 raw monomials of degree at most three down to cut 292. |
| Same input with one output X | YES with interval $[1/2,1]$; the raw polynomial adds one constant term and gives the complemented source wire. |
| Three nested rotated encodings of a small NO or YES source | Exact $1/4$ and $3/4$, respectively, by the quadratic input calculation. |
| Nineteen-wire frame-discovery check | Pinning the output to Z forces X endpoint frames on all eighteen helpers for whole-segment gatewise compatibility; the implication graph finds them. |

The full 340-gate input admits a gatewise frame even back to cut zero. The degree-limited certificate above uses the cut at 292 and the existing source solver. Whole-circuit frame feasibility alone does not supply the exact output probability.

## Coverage limits and a next target

Even three wires can require joint coordinates. Pull $X_aX_b$ backward through $\mathrm{CCX}(a,b;t)$. The result is

$$
X_aX_b\big[(I-Z_aZ_b)/2+(I+Z_aZ_b)X_t/2\big].
$$

This flips $a,b$ together and flips $t$ exactly when $a=b$. Its Pauli expansion has independent X and Y components on $a$ with different operator coefficients on the other wires. Consequently it commutes with no nontrivial single-qubit axis on $a$. No product of single-qubit bases diagonalizes it. The requested two-X readout itself can be generated from a single measured output by two Hadamards and a CNOT. This is an obstruction to the representation at this cut, not an unresolved example for the entire portfolio.

One CNOT coordinate change on $a,b$ sends the commuting pair $X_aX_b,Z_aZ_b$ to $X_a,Z_b$. In those coordinates the same sign is diagonal in the product axes $X_a,Z_b,X_t$. This isolates a further discovery question: can a gate-derived, efficiently updated collection of *joint* Pauli coordinates retain both prefix support and a bounded-degree readout? The local-basis theorem does not assert such a bound.

There is also a complexity distinction for the compatible subclass. Promised one-bit circuit acceptance restricted to **whole-circuit gatewise-compatible** inputs is PromiseBPP-complete under deterministic polynomial-time reductions. For membership, find the frame and sample the independent fair X-frame input bits, then apply the resulting classical bit permutations; diagonal phases cannot affect this measurement. For hardness, implement a polynomial-time randomized Boolean circuit reversibly, retaining workspace and using Hadamards to supply its fair input bits. The classical portion is already a permutation circuit in the computational basis. This characterization gives a randomized simulation for that subclass, without a general deterministic polynomial decision theorem. All witness certificates above are deterministic.

## Reproduction

Run the following from the research directory.

    OPENBLAS_NUM_THREADS=1 python local_basis_readout_checks.py
    OPENBLAS_NUM_THREADS=1 python reachable_readout_checks.py

Checks include the exact local gate matrices in every frame, exhaustive frame comparisons on small inputs, 200 seeded circuits with 1,008 cut equalities checked against independent statevectors, 96 independent quadratic averages, both promise labels and the three-wire obstruction. The 340-gate circuit is reconstructed by the frozen generator. Its full probability is verified by the earlier unitary identity and the independent 57-wire source calculation, without an 82-wire statevector.

[Solver](local_basis_readout.py) · [Checks and witness reconstruction](local_basis_readout_checks.py) · [Original rotated encoding](reachable_readout_checks.py)
