# Universal coverage and the complexity of the abstentions

**Theorem.** Fix the sector/charge decision algorithm at commit ae73ba53d6f567132f5869c1d6b15eb58f3f45b9 with its default settings. Given any promised circuit V over H, X, CX and CCX with measured wire o, there is a uniform polynomial-time construction of a circuit W for which

1. the acceptance probability is exactly the same as for V, and
2. the algorithm completes with the interval [0,1] and label UNRESOLVED.

The construction adds 25 wires and 51 gates to the active source circuit on zero input. A linked version adds 69 gates and the same 25 wires. That version also defeats the support-reduction rule developed below at its default settings. Consequently the promised decision problem restricted to the frozen algorithm's abstentions is PromiseBQP-complete under deterministic polynomial-time many-one reductions. The same conclusion holds for the specified support-augmented algorithm. This is a statement about named algorithms. It proves neither a time lower bound for other classical algorithms nor a separation of complexity classes.

The [earlier two-wire reduction](two_wire_mass_reduction.md) encoded a hard decision into the mass of a supplied sector. The [previous p/4 reduction](quadratic_sector_proof.md) encoded a hard probability into inputs all on the NO side. Here YES and NO are both preserved and all exits of the frozen combined decision function are accounted for. PromiseBQP membership on the restricted domain follows by executing the supplied circuit. Hardness follows from the construction below applied to ordinary promised quantum-circuit acceptance. The exact probability identity applies to source circuits already in the project gate alphabet; standard gate-set universality supplies the complexity classification. [Frozen solver](quadratic_sector.py) · [Quantum circuit model](https://groups.uni-paderborn.de/fg-qi/courses/UPB_QCOMPLEXITY/2024/notes/QCT_Masterfile.pdf) · [Hadamard and Toffoli universality](https://arxiv.org/abs/quant-ph/0301040)

## A switch that activates and later cancels

A cell has four zero wires a,b,c,d. Apply H to a,b,c; then apply CCX(a,b;d), CX(d;a), CCX(c,d;a). In the last cell also apply CX(a;c). With a the least significant bit, the exact supports are

| Cell | Equally likely strings, as integers | Relation on every populated string |
|---|---|---|
| Ordinary | 0, 1, 2, 4, 5, 6, 10, 15 | ab = cd |
| Last | 0, 1, 2, 4, 5, 6, 10, 11 | ab = (c XOR ab)d |

In each cell ab is one with probability 1/8. Direct inspection of eight strings proves two more properties: the support has full affine span, and no nonzero bitwise translation preserves it. Hence the pure cell has no nonidentity Pauli stabilizer. A Pauli's X mask would have to translate the support to itself, and a diagonal stabilizer would need constant parity on that support.

Prepare m ordinary cells and one last cell before executing V. The linked option then applies a controlled Z between o and c in every cell, encoded as H(c), CX(o;c), H(c). Now toggle **o itself** by ab in every cell. Copy this masked output by CX(o;t) to a fresh zero wire t. For each ordinary cell toggle t by cd. In the last cell toggle c by ab and then t by cd. Measure t.

On every populated basis label the corrections undo precisely the toggles made to o before copying. The last wire equals the *original* o label on each branch. The optional links affect phases only, and the remaining gates permute basis labels, so the probability identity also holds for arbitrary coherent, entangled source outputs. The construction preserves the measured probability; it can change the final source state. Every added Toffoli in the masking and correction stage is active on one eighth of the populated inputs.

With m ordinary cells and one last cell the overhead is 4m+5 wires and 8m+11 gates, plus 3(m+1) gates when linked. The [generator](coverage_reduction.py) removes source gates outside the output cone, relabels active wires and encodes a supplied computational-basis input with X gates. The quoted constant overhead excludes those initialization X gates. The default m is five.

## Why all frozen routes return [0,1]

**Quadratic cut discovery and stabilizers.** Backward transport of the output bit sees t at the end and t+cd one gate earlier. At the preceding gate it becomes t+cd+abd, so the frozen quadratic scan stops. These are its only two eligible cuts. Additions in this paragraph are over the binary field.

Before masking, a stabilizer of the product of the source and the cells is trivial on every cell. For a promised source the expectation of Zₒ is nonzero, so no source stabilizer can have an X component on o. The optional controlled-Z links commute with all these stabilizers; as Clifford gates they conjugate the complete Pauli stabilizer group bijectively. Thus the same facts hold after linking. At the first CCX into o, the frozen forward tracker has no known control and cannot know an X-positive target. On its three sites any tracked stabilizer is identity or Zₒ. Conjugating Zₒ introduces a controlled-Z factor instead of a single Pauli. The tracker therefore retains only combinations trivial on o and the cells. The independent Zₜ of the fresh target becomes ZₒZₜ upon copying. The first correction CCX into t removes it by the same argument. Subsequent gates on these wires cannot generate a new tracked generator. At both eligible cuts the subgroup is trivial on t and the last cell. Both signs of each readout are attainable on the resulting code, giving the sharp range [0,1].

**Parity-moment fallback.** At the final cut the only required nonconstant word is Zₜ. At the other cut the Walsh expansion of (−1)^(t+cd) uses four words, each containing Zₜ. Pull any such word back through the special-cell gates. It retains Zₜ and a nonzero diagonal factor on special-cell wires. The m ordinary corrections then contribute

    Zₜ · product over j of CZ(cⱼ,dⱼ),
    CZ(c,d) = (I + Z_c + Z_d − Z_c Z_d)/2,

times that separate factor. As operators the controls of different ordinary cells are disjoint. All 4ᵐ terms are distinct and nonzero. All these wires have earlier gates inside the causal cone, so the prefix Pauli routine cannot retire them in this part of the sweep. At m=5 there are at least 1,024 terms, beyond the 384-term cap on **each** requested prefix moment. Increasing the number of moments allowed does not change the per-moment cap.

**Charge transport.** The alternative disjoint-AND preparation reader cannot consume the three initial helper Hadamards in pairs. For the pure-input route, consider the part of the forward charge that anticommutes with Xₜ. Initially it is exactly Zₜ, and no gate touches t before the copy. Immediately after the copy it is ZₒZₜ. After k ordinary corrections it is ZₒZₜ times their k controlled-Z factors, with a nonzero term of weight 2+2k. Other contributions commute with Xₜ throughout and cannot cancel it. On the backward side, after crossing the other m−k corrections the maximum weight is at least 1+2(m−k). At k=floor(m/2) both exceed the default width three. Any cut on either side of this boundary requires one of the transports to cross it. Thus the two-sided exact join declines.

**Conserved one-wire charges.** After the leading Hadamards, the entire remaining unitary commutes with Xₜ. If it conserved a diagonal one-wire sum with nonzero Zₜ coefficient, projecting onto the part anticommuting with Xₜ would force it to conserve Zₜ itself. On unrestricted basis inputs the copy and reversible corrections implement t ↦ t XOR o XOR F(cells) for a function F independent of o. The earlier gates act unitarily on the other wires. Hence conjugation sends Zₜ to Zₜ times a nonidentity operator on them. No such conserved sum exists, even without a weight limit. The final charge bound is [0,1].

Choosing m at least the fixed width and with 4ᵐ larger than the per-moment term cap gives the same argument for other fixed settings. For any specified polynomially growing per-moment term cap and fixed width, m growing linearly with source length (with a sufficient additive constant) also suffices.

## A support-based repair, and its own coverage limit

The [support reducer](support_reduction.py) pulls the measured Boolean bit backward up to a fixed degree bound, by default three. At each reachable cut it checks the existing tracker's exact independent components of up to four wires. If every monomial touching such a component stays inside it, the readout polynomial splits as R+F, with F on that component. The sign expectation factors. Compute the F factor by summing the exact component's basis probabilities; retain its sign and scale. This is valid for coherent component states since the readout at that cut is diagonal. If the remaining readout is constant, the result is exact. If it is a single wire, retain that prefix cone and its scale. Strictly shortening rewrites can be repeated at most L times. For fixed degree, component size and transport width the entire procedure, including the frozen fallback, takes polynomial time and may abstain. Rational scale factors have polynomial bit length.

On the unlinked construction take the cut immediately after V. The full readout is the original o, the initially zero t, and one Boolean correction per cell. Each correction vanishes on that cell's eight-string support by the relations above. This recovers the source problem or an equally valid shorter reduction, without being given the cell identities or their truth tables.

The linked construction proves incompleteness of this repair as well. At the cut immediately after the last link the tracker's structural component contains o and all the cells, already beyond its cap. It never splits this component. Backward traversal cannot pass the last H(c) of the links: the pulled readout still contains the monomial cd from the final cell. Throughout the classical tail before the final output gate, that cd term remains on the large component; the frozen small-component calculation cannot remove it or leave a single literal. At the final cut the readout is t, but its prefix cone contains the entire circuit, so there is no shortening. The source was already cone-pruned. This establishes the linked-version theorem for the implemented support reducer, including repeated application. For a different fixed component cap, choose enough cells to exceed it.

The links themselves expose why this is an algorithm-specific obstruction. A global suffix analysis can recognize these controlled phases and remove them before a classical readout, allowing the unlinked reduction. Even a perfect decoder for these encodings would still receive the original arbitrary V as its residual. A universal proof would need an independent reason that the residual is decidable with a uniform polynomial total budget.

## Reproduction

Run these in the research directory. The second command also runs the historical Round 75 solver to completion on the two 82-wire examples.

    OPENBLAS_NUM_THREADS=1 python coverage_reduction_checks.py
    OPENBLAS_NUM_THREADS=1 python coverage_reduction_checks.py --archived

Checks cover both cell supports, the frozen failure routes separately on both promised labels, 48 full statevector comparisons of small lifts (including nonzero inputs and interleaved Hadamards), and 40 independent comparisons of the support rewrite. The larger source is the [previous 57-wire witness](quadratic_sector_witness.json). Its independently recomputed probability 97576081/536870912 transfers exactly to both lifts. The test does not simulate an 82-wire statevector.

| 82-wire encoding | Gates | Frozen sector/charge | Support reducer plus frozen fallback |
|---|---:|---|---|
| Unlinked | 306 | UNRESOLVED [0,1] | Recovers all 255 original gates and certifies NO |
| Linked | 324 | UNRESOLVED [0,1] | UNRESOLVED [0,1] |

The separate Round 75 solver finished both replays and returned UNRESOLVED with the same interval [0, 9007199254740985/9007199254740992] on each. Thus the linked example is a demonstrated miss for all three implementations. The family-wide completeness theorem applies to the named sector/charge and support-augmented algorithms; the Round 75 results are finite comparisons. [Linked gate list](coverage_reduction_witness.json) · [Checks and generators](coverage_reduction_checks.py)
