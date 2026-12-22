# Following joint measurements backward

Research note · 11 December 2026 · [Earlier single-wire result](single_wire_induction.md)

**Result.** A backward sweep can carry exponentially many Pauli terms together. Its total cost is polynomial when the vectorized measurement has logarithmic stabilizer nullity at every cut after projection onto certified prefix constraints. There are promised circuits on which every single Clifford basis requires exponentially many coefficients at a forced cut. A Boolean readout handles that same family with four final cases. This leaves open whether a uniformly affordable choice of representation exists for general circuits.

## 1. One measurement and a changing basis

At each cut t let Π_t project onto the space certified by the repository's forward Pauli stabilizer tracker. Start with M_L = Π_L Z_out Π_L and for the next gate G work backward by

    M_(t−1) = Π_(t−1) G† M_t G Π_(t−1).

The actual state is in the retained space at every step. Consequently all expectations agree. At cut zero the operator is (1−2p)|0…0⟩⟨0…0|, which gives p. This argument needs no conditional promise.

A gate replacement only needs to agree on the incoming certified space. For example a known one control can be dropped. The forward tracker transports a subgroup of the previous stabilizers under these effective gates. Hence the incoming space maps into the next space, and at equal ranks it maps onto that space. Only rank drops need a new projection in the reverse sweep, plus the initial projection at the output.

Stack the entries of M into a real vector on N=2n binary coordinates, with a row register and a column register. Store a real Clifford circuit F and a sparse amplitude vector v with a common power of √2. Their product represents the whole vector. The starting Z measurement is a signed product of Bell pairs before projection. Clifford gates acting on both registers extend F. A Toffoli uses

    CCX(a,b;t) = I + (X_t − I)(I − Z_a)(I − Z_b)/4.

There are at most eight distinct Paulis after collecting the identity. Conjugating each through F gives a signed shift on v. Apply the expansion once on each register. Each prefix stabilizer projection (I+S)/2 uses the same mechanism. Merge equal labels by exact integer addition and discard zeros before searching for further symmetries.

### How the sweep finds a smaller description

For nonzero v, fix one occupied label a. Any stabilizing Pauli with a nonzero displacement must shift a to another occupied label b. Try every x = a XOR b. Require equal magnitudes on every pair u, u XOR x. The required sign equation is

    v[u XOR x] = (−1)^(d + z·u) v[u].

All remaining unknowns are linear over the binary field. Solving these equations either rejects the shift or supplies a signed symmetry. Real amplitudes imply x·z = 0. Use CNOTs from a pivot of x to clear its other bits, then CZ gates and a possible Z to remove the phase. A Hadamard on the pivot turns the symmetry into a fixed zero. Absorb the inverse gates into F. Each success halves the support exactly. Search again until no shift survives.

Define k as N minus the rank of the full Pauli stabilizer group of the nonzero vector at this cut. Clifford basis changes preserve k. When no nonzero displacement remains, all N−k independent stabilizers are diagonal. Their equations confine the remaining labels to an affine space of dimension k, so at most 2^k labels remain. The zero operator terminates with p=1/2.

**Cost including discovery.** If B bounds the retained labels at each gate boundary, there are at most 64B labels after the two local expansions. Each subsequent nonzero Pauli projection cannot increase nullity. To see this, if a stabilizer anticommutes with the measured Pauli, keep its index-two commuting subgroup and add the measured Pauli. Otherwise keep the entire stabilizer group. For a bound in B alone, a projection also cannot increase compressed support size. The two shifted copies either overlap so their union has at most twice the old size and a nonzero displacement symmetry halves it, or the shift is zero and the projection only deletes labels. The output projections start on a stabilizer vector.

With s occupied labels, there are at most s candidate shifts and at most s equations per shift. Each elimination has N+1 unknowns. There are at most logarithmically many successful halvings per operation. The Clifford list grows polynomially, since each success adds O(N) gates. Integer bit lengths grow polynomially from the constant-size gate sums and polynomially many projector sums. At the end a nonzero result has one residual label. The sign of its Clifford image is obtained by an exact quadratic path sum. Each Hadamard introduces a binary variable, each wire is affine, and eliminating a paired term uses

    Σ_(u,v) (−1)^(uv + uA + vB) = 2 (−1)^(AB).

Thus the bit cost is polynomial in n, L and B, including rejected searches. The cap is checked after a whole gate. A failed attempt returns no probability. In particular k = O(log(n+L)) at every nonzero cut is sufficient for polynomial exact evaluation.

## 2. What gate order can save

All wires start at zero. For each group j prepare fair a_j,b_j with H, then c_j = a_j b_j by CCX. The first group is indexed by 0.

* Quadratic test. For j>0 XOR b_j into c_j. Accumulate the XOR of all a_j c_j into a zero output. Only group 0 can contribute. The probability is 1/4, or 3/4 with a final X. At the data cut the phase is a product of m CZ gates with 4^m distinct Pauli terms. Its vector is a stabilizer state up to scale. As each preparation is crossed backward, the projected local expectation is a scalar and the remaining factors stay Clifford. The implementation needs one retained label at every cut.
* Cubic test. Instead flip c_j for j>0. Compute r_j = a_j b_j into fresh scratch and XOR r_j c_j into the output. Again the probability is 1/4 or 3/4. Placing all preparations first leaves a product of m cubic phases at the data cut. In a depth-first ordering that visits the output target's predecessor before the controls, every group is prepared just before its contribution. The backward sweep finishes one group at a time.

In the latter ordering the pending group contributes at most one cubic phase on three free bits. After the scratch computation the outstanding phase on r,c is quadratic. Before that computation projecting the scratch to zero gives the cubic phase. Vectorizing a diagonal sign is equivalent by CNOTs to its sign vector with a zero register. Thus the one-group nullity is at most three. Earlier groups leave Z on the accumulator after the inactive groups are contracted, and the first group gives a scalar upon projection. Unused registers are stabilizer factors. This proves the eight-label upper bound for all m. The ordering routine preserves order on every physical wire, so it only interchanges gates on disjoint wires.

## 3. A cut that reordering cannot avoid

For m≥2 use the cubic test and insert two sweeps between preparation and scratch computation. First XOR every a_j for j>0 into a_0. Then XOR every b_j for j>0 into a_0. Write R for the parity of these 2(m−1) independent bits. With a_0 referring to its initial value, the output is

    (a_0 XOR R) b_0 (a_0 b_0) = a_0 b_0 (1 XOR R).

The probability is 1/8 or 7/8. Every ordering preserving each wire's gate order has a cut just after the first sweep. Each preparation CCX must precede it via the a wires. Each scratch CCX must follow it via the b wires or a_0. Any pending flips of c_j and the second sweep are Clifford operations.

There are no nonidentity Pauli stabilizers on the prepared data at that cut. Before the Clifford changes each triple has support (a,b,ab). Its four labels affinely span all three bits, excluding diagonal constraints. No nonzero translation preserves the graph, since a nontrivial shift in a,b changes ab by a nonconstant affine function. Products preserve the absence of stabilizers, as do Clifford transformations. Fresh output and scratch are projected to zero.

The restricted sign at this cut is therefore, up to Clifford changes and stabilizer factors, a tensor product of m copies of the normalized vector

    |h⟩ = 8^(−1/2) Σ_(a,b,c) (−1)^(abc) |a,b,c⟩.

Indeed each scratch is fresh, the final measured Z reads the XOR of the triple products, and vectorization of a diagonal matrix duplicates its label, removable by CNOTs.

### Lower bound for every single Clifford basis

For |h⟩ the identity expectation is 1 and all other diagonal Pauli means vanish. For any of seven nonzero displacements the derivative of abc is quadratic with polar matrix of rank two. Its Walsh transform has four nonzero normalized coefficients of magnitude 1/2. To verify the rank, the three off-diagonal entries of the alternating matrix are the three displacement bits in reverse pair order. A nonzero three-dimensional alternating matrix has rank two. A binary change of coordinates reduces the quadratic to uv plus affine terms, giving the four coefficients directly. Hence the fourth Pauli moment divided by dimension is

    (1 + 28/16)/8 = 11/32.

This quantity multiplies over tensor factors, equals one for stabilizer states and is invariant under Clifford transformations. For the normalized vector ψ at the cut and any stabilizer vector s, expand |s⟩⟨s| as the average of its 2^N signed stabilizers. The fourth-power mean inequality gives

    |⟨s|ψ⟩|² ≤ (2^(−N) Σ_P |⟨ψ|P|ψ⟩|⁴)^(1/4) = (11/32)^(m/4).

Here P ranges over unsigned Hermitian Pauli strings. Each member of every Clifford basis is a stabilizer vector. Retaining B members in any one such basis captures at most B times this squared overlap. Consequently relative Frobenius error ε<1 requires

    B ≥ (1−ε²)(32/11)^(m/4).

This rules out a universal polynomial bound for this representation, including constant relative error. It concerns the whole projected operator. Predicting its expectation on the actual input can be much easier. The result does not cover general sums from different bases, arbitrary circuit rewriting, or all classical solvers.

## 4. Following a different relation through the same forced cut

For Hadamards only on untouched zero wires, the initial fair bits may be treated as independent classical inputs because subsequent gates permute basis strings. Pull the measured Boolean bit backward by substitution over GF(2). Cancel equal monomials by XOR and use x²=x. Stop if degree exceeds three. At the start substitute zero for inputs without H and try all subsets of up to two fair bits. If all conditioned functions for a subset are affine, a nonconstant affine function is balanced and constants are immediate. Average the at most four probabilities.

On the linked construction, substituting each scratch gives a cubic. The two sweeps substitute an affine form. On group j>0 the factor a_j b_j (1 XOR a_j b_j) vanishes. On group 0 the surviving expression is a_0 b_0 (1 XOR R). No intermediate degree exceeds three. Fixing a_0,b_0 leaves affine functions. All candidate searches are polynomial with at most O(n³) monomials and O(n²) pairs. This solves the family at every size using only gates. A Hadamard on a previously touched wire can invalidate the fair-input argument. The procedure declines that case.

## 5. Checks and open question

Run `python backward_relations_checks.py` beside the files in the BQP directory at 8fb5d57 (source revision `8fb5d57ae9`, [snapshot](README.md)). The accompanying log records the executed checks.

| Test | Observed result |
|---|---|
| Earlier 49/50-gate examples | One retained entry, eight temporary entries, exact 1/4 and 3/4 |
| 100 seeded encoded circuits | All exact at cap 128. Two needed more than 64 in this implementation |
| 400 seeded 40-gate circuits | 369 exact agreements and 31 abstentions at cap 64 |
| Quadratic and reordered cubic families, both signs | Peaks of one and eight respectively through 32 groups |
| Three cubic groups, preparations first | 512 retained entries in this implementation |
| Linked cubic family, both signs | Boolean method exact through 128 groups using four leaves |
| Archived 200/201-gate roots | This sweep alone exceeded cap 256 on both. The earlier single-wire route remains useful |

These are checks on particular inputs. The proofs give the family statements. The key unresolved question is whether the solver can switch to an affordable representation when interference prevents the Boolean reduction, while charging all searches and subsequent questions to one global polynomial budget.

### Background

[Unitary stabilizer nullity](https://doi.org/10.1103/PhysRevApplied.19.034052) and [operator stabilizer entropy](https://doi.org/10.1103/p7xt-s9nz) provide context. The fourth moment above concerns the vectorized projected measurement as a state. It is distinct from the fourth moment of the measurement's own expansion in physical Pauli strings. The proof is included to specify the scope. No novelty claim is made.
