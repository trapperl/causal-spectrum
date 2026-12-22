# Finding when to switch measurement representations

Research handoff · 11 December 2026

**Finding.** For the two descriptions defined below, discovery costs polynomial time whenever a suitable description exists at every cut. The algorithm can also certify the first cut outside their union. An explicit promised family forces such a cut in every ordering that preserves gate order on each wire. A further calculation on the actual input solves this family. Coupling the construction to a source circuit preserves arbitrary quantum acceptance exactly.

This is a conditional algorithm and a limit on the specified representations. It leaves P versus BQP open.

## 1. The switching theorem

Use the project's real H, X, CX and CCX gates, zero input, a single measured output and compact wire indices. With L gates and n active wires, define

    M_t = U_(>t)† Z_out U_(>t),      p = (1 − ⟨0|M_0|0⟩)/2.

Here U_(>t) is the suffix after t gates. Track the full observable. Projecting to prefix constraints can be useful, but a projection can abruptly change the structural parameter used below. The switching guarantee here is for the unprojected sequence.

Two formats are available at each cut.

* **A.** A computational-basis diagonal sign (−1)^f with f a multilinear polynomial of degree at most three over the binary field. There are O(n³) coefficients.
* **B.** Stack the matrix entries into a vector on 2n bits. Its stabilizer nullity ν is 2n minus the number of independent signed Pauli operators fixing that vector. Allow ν ≤ k. Store a real Clifford circuit applied to a sparse vector of integer amplitudes with a common power of √2 as scale.

**Theorem.** For any integer k ≥ 0, the two-format procedure takes poly(n,L,2^k) bit operations. It evaluates the exact probability if every M_t belongs to A or B, including arbitrarily many changes of format. Otherwise it identifies a cut belonging to neither. In particular, any fixed logarithmic bound on k gives a polynomial-time procedure with possible abstention.

### Exact tests in B

In the residual vector v, any stabilizing Pauli with nonzero displacement must take a fixed occupied label a to an occupied b. For each candidate x = a XOR b, test equal magnitudes under x and solve

    v[u XOR x] = (−1)^(d + z·u) v[u]

by binary elimination on the signs. Real amplitudes require x·z = 0. With controlled flips, controlled signs and a possible Z, transform this stabilizer to one X. A Hadamard then fixes its wire to zero. Absorb the inverse into the Clifford circuit. Each success halves the support. See the accompanying backward_relations.py for the implementation.

When no shift survives, all residual stabilizers are diagonal. They are exactly the Z strings orthogonal to every b XOR a, with their signs determined by a. Hence ν equals the binary rank of the differences and the occupied support has at most 2^ν entries. Tests include all rejected candidates.

Clifford gates on both row and column registers update the frame directly. For each Toffoli, expand

    I + (X_target − I)(I − Z_control1)(I − Z_control2)/4.

This gives at most eight distinct Paulis on each register. Pull through the frame, merge equal labels and recompress. One gate thus expands the raw label count by at most 64. A doubled Toffoli changes ν by at most six. In each register impose three linear conditions on the old stabilizers, requiring no X on either control and no Z on the target. The surviving subgroup commutes with the Toffoli. Apply the same argument to the inverse for the opposite inequality.

### Converting A to B

For diagonal f, vectorization duplicates its label. Undo the copy by CNOTs, leaving the sign vector and a zero register. A displacement s stabilizes the sign vector up to a Pauli sign exactly when

    f(x XOR s) XOR f(x)

is affine in x. For a cubic f the quadratic coefficient of x_i x_j is the XOR of s_l over terms x_i x_j x_l. Solve all these linear equations at once. If the kernel D has dimension n−r, the vector has nullity r. There is no nonidentity diagonal stabilizer on the full sign support.

Extend the kernel basis by r complementary coordinates. In these coordinates all cubic terms involve only the complementary bits, since taking the derivative along a kernel axis cannot leave a quadratic. Tabulate the cubic sign on those r bits. Prepare the other coordinates with H, apply the remaining quadratic and linear signs by CZ and Z, perform the linear change of variables and duplicate the label. The common scale restores the unnormalized matrix entries. This converts in poly(n,2^r) work.

### Converting B to A

Test each row-column equality by pulling Z_i Z_(i+n) into the residual frame and checking that it fixes v. Failure excludes diagonality. A diagonal real conjugate of Z has entries ±1. From the complete residual stabilizer group, push the generators into physical coordinates. Their displacements are (s,s). Their sign relations give

    f(x XOR s) = f(x) XOR d_s XOR z_s·x.

Take independent shifts and extend them with ν standard coordinate axes. On the complementary cube recover all 2^ν diagonal entries by projecting onto a single label in the Clifford frame. Each projector uses two Pauli terms. A nonzero shift pairs and halves the resulting support and a zero shift only deletes entries, so no exponential chain of projection branches occurs. The remaining scalar sign is a quadratic Clifford path sum. The proof of this subroutine is also in backward_relations.md.

The binary Möbius transform recovers the unique multilinear polynomial on the complementary cube. For each shift coordinate in order add its bit times the corresponding affine sign evaluated on the preceding coordinates. These additions have degree at most two. Thus a term of degree above three on the complementary cube certifies failure, and otherwise inversion of the basis change gives A exactly. A linear substitution on a cubic costs polynomial time.

### Why the greedy choice suffices

Start in A. Through a classical gate, substitute its target update and cancel monomials in pairs. There is at most a temporary fourth degree. A Hadamard preserves diagonality exactly when f is independent of its target. For a dependent bit some pair of signs differs, producing an off-diagonal entry. If A fails, convert the previous A to B. Skip conversion if ν exceeded k before a Hadamard or k+6 before a Toffoli, since the new B would necessarily exceed k. Otherwise perform the gate and test.

In B keep going as long as ν ≤ k. On overflow test A exactly. No earlier representation choice can change the current full operator. All conversions therefore depend only on the current object, and failure of both membership tests certifies a real gap in coverage.

Even a rejected conversion encounters nullity at most k+12 after the gate when the input to conversion was at most k+6. Sparse support and candidate count are bounded by a constant times 2^k, including intermediate gate expansions. The Clifford list grows by polynomially many elementary gates per step. Each integer merge adds only a constant number of bits per elementary operation, and the final Clifford sums involve polynomially many binary variables. All work across at most L transitions, including unsuccessful tests and conversions, fits the claimed bound. The solver never builds a tree of switch histories.

## 2. An unbounded number of useful switches

In the layered test, each stage has m groups (a,b,c,r,s), a fresh z, and a shared measured o. Prepare a,b,c fair by H, copy b into r and c into s. In the very first group also XOR a into r. Each stage executes H(o), H(z), CX(o,z), H(o), then four banks in this order.

1. XOR ac into s in every group.
2. XOR ab into r in every group.
3. XOR rc into o in every group.
4. XOR sb into o in every group.

Pulled backward, the first four Clifford gates of a stage map Z_o to Z_o Z_z. The two output banks contribute rc XOR sb per group. One preparation bank adds abc, and the other cancels it. At the intermediate cut there are m disjoint cubic terms with nullity 3m, even in the presence of quadratic signs. A represents them directly. Between stages a Hadamard gives an off-diagonal observable of nullity zero, which B handles. The initial copies reduce the whole readout to ac in one group, giving 1/4 or 3/4 with a final X.

For t stages the implementation with k=0 starts in A, changes to B t times and returns to A t−1 times. For the 561- and 562-gate cases (m=12, t=5) the nine switches were discovered from the gates. The largest retained A descriptions had 137 and 138 monomials. The largest temporary frame support had eight entries. This is an example of coverage by the union, with no claim about all equivalent rewrites.

## 3. A forced cut outside both descriptions

Use odd m ≥ 3 triples (a,b,c). Prepare a,b fair and c=ab. On the first triple additionally XOR c into b. Apply a graph of controlled signs on the a wires. Hubs 0 and 1 share an edge and each connects to every other vertex. Then in each triple apply W consisting of CCX(a,b;c) followed by CCX(a,c;b), apply H on a and read the XOR of all a wires into a_0.

Implement the graph by opening H on a_0, applying CNOTs from all nonhubs to a_0, then CX(a_1,a_0), then closing H on a_0. Apply the second bank with target a_1 and all nonhubs as controls between two H gates. In every ordering that respects each physical wire, immediately after the central CX all preparation Toffolis have occurred and no W has started. A pending first-triple correction is a prefix operation that may commute past the center in a reordered list. If still pending, it is a Clifford in the suffix. At this cut the observable is a Clifford conjugate of the tensor product of m copies of

    O = W† X_a W.

The preparation on (a,b,ab) has no nontrivial Pauli stabilizer. Its four labels affinely span three dimensions, and there is no nonzero support translation. Products and Clifford changes preserve that absence. Prefix Pauli constraints therefore cannot shrink this cut.

Here is a finite local calculation sufficient for every m. Let G be the eight labels (x,O(x)) in the six-bit graph of this permutation. For each six-bit displacement u and sign v compute the absolute value of the sum of (−1)^(v·x) over x in G with x XOR u in G. The executable check enumerates the complete set.

| Absolute numerator | 0 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| Count | 3,462 | 512 | 120 | 2 |

Only two reach eight, so the local vector has nullity five. The forced cut has ν=5m. The fourth Pauli moment of the normalized local vector, divided by 64, is 23/128. By the stabilizer projector and fourth-power mean argument in backward_relations.md, any one Clifford basis on vectorized entries requires at least (1−ε²)(128/23)^(m/4) coefficients for relative Frobenius error ε<1.

Separately, in the physical Pauli expansion O has 16 terms of absolute coefficient 1/4. This follows by checking the eight inputs for each Pauli and is verified in the script. The tensor product has 16^m equally weighted terms. Any observable diagonal in a physical Clifford basis uses at most 2^(3m) Paulis. Even a sum of R such observables can cover at most R·8^m terms, so relative squared error is at least 1−R/2^m. In particular, even allowing arbitrary Boolean functions in each of polynomially many such bases cannot guarantee a compact representation at the cut. This bound is on representing the full observable. It does not lower-bound the cost of a single expectation or of arbitrary mixtures of the two kinds of descriptions.

## 4. A third calculation uses the state

For a quadratic phase Q and measured parity displacement d, the relative sign on a paired amplitude is

    Q(x XOR d) XOR Q(x) = constant XOR linear(x).

The phase reader peels off the final classical parity and the corresponding final Hadamards. It moves recognized H–CNOT-bank–H phases up to that measurement when their wires are not subsequently targeted. After removing those phases, connected components are discovered from the remaining gates. The initial state is a product and the remaining circuit factors across those components. Evaluate the resulting signed Pauli product separately on each. With component size at most b this costs poly(n,L)·2^b. The reader may decline other layouts.

For the graph above d flips every vertex. Every degree is even and the edge count is odd, so the derivative is the constant one. On an ordinary triple W converts both conditional lines of the b,c register into the same line, giving X_a expectation one. On the exceptional triple the two uniform lines intersect only at 00, giving 1/2. The full mean is −1/2 and p=3/4, or 1/4 with X. This resolves all odd sizes without constructing the expensive intermediate operator.

### Why this still leaves the universal problem

Remove the exceptional correction and use an arbitrary disjoint source with output s. Before W apply a controlled sign between s and a_0. Finally complement the parity output. The extra paired phase is s. All ordinary triples contribute one, and the complement cancels the graph's constant sign. The exact mean left is ⟨Z_s⟩ on the source. This holds for coherent and entangled source outputs. The construction takes one copy and O(m) additional gates.

For the listed ordering the source is prepared after the center. At the center the full observable is, up to a sign and Clifford changes on the triples, the tensor product of the earlier triple observable and the source's full readout. The source cannot reduce nullity. The triple Pauli support already contains noncommuting terms, which persist on tensoring with any one nonzero source coefficient. Thus A and small B still fail. The component procedure can then inherit an arbitrarily large connected source. The 38/39-gate demonstrations exceed its six-wire cap by one wire. Those finite controls include redundant copies and serve only to test the stated procedure. Other solvers may simplify them.

The next proof obligation is to justify a polynomial budget for reducing the remaining connected source itself, or to give a different universal bound that avoids representing its whole readout. A general cheaper-description claim without a specified representation and cost model cannot be inferred from these tests.

## 5. Reproduction

Place the supplied files beside [bqp_experiment_v5.py at commit 8fb5d57](bqp_experiment_v5.py). Run `python switch_checks.py` with NumPy installed for the independent matrix checks. The two-format solver itself uses the standard library and the project files. See switch_checks.log for the run.

* 48 round trips and all 1,008 diagonal entries checked.
* On 160 seeded three- and four-wire inputs, an independent full-matrix calculation computed the minimum k needed across all cuts. The solver agreed on success or abstention at the tested thresholds and matched the reference on every success.
* Independent statevectors confirmed both labels on small layered inputs and on three, five and seven triples. The component calculation reached 131 triples on both labels. Larger cases have the separate algebraic derivations above.
* Twenty seeded small source couplings preserved exact probabilities. The two larger capped abstentions have independent reference answers.

Background includes [Dehaene and De Moor on binary Clifford operations](https://doi.org/10.1103/PhysRevA.68.042318), [Jiang and Wang on unitary stabilizer nullity](https://arxiv.org/abs/2103.09999) and [Amy on circuit path sums](https://arxiv.org/abs/1805.06908). The three-wire observable builds on the project's [joint Pauli readout](joint_pauli_readout_proof.md). No priority claim is made.
