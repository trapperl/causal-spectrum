# Which intermediate equations does the suffix need?

**Result.** From the gates of a fair-coin reversible circuit, the solver can recover in deterministic polynomial time the combinations of quadratic checks that survive repeated averaging over uniform translations. It returns their explicit polynomials and a mask identifying which original checks produced each one. The probability of the original joint event is a known power of two times the probability of the surviving event. The resulting decision algorithm is polynomial whenever the remaining positive normalization exponent is logarithmic in input size. This includes families with linearly many introduced intermediate variables. Exact semantic relevance for arbitrary gates is a different, harder question.

## What reaches the suffix

Use the previous [gate compiler and pattern bound](joint_pattern_proof.md). A circuit on zero input has one initial layer preparing independent fair bits, followed by X, CX and CCX gates. The compiler pulls back a trailing conjunction on fresh targets and an optional output complement. It represents the remaining output factors and consistency equations by a quadratic vector F on uniform bits u, with target t. The bits include h artificially independent names for nonlinear controls. In introduction order each name has just one correct value for each original seed. Before the optional output complement the physical acceptance probability is

$$
p=2^h\Pr[F(u)=t].
$$

The suffix fixes which output factors occur. Some consistency equations that were needed to describe a gate history can disappear when evaluating that particular event. The procedure below integrates them without guessing their values. It also works on any explicitly given quadratic pattern under uniform bits.

## Compute all constant shifts at the current step

First move constants to the target and row-reduce the equations over the binary field, treating distinct nonconstant monomials as columns. This preserves the exact event by XOR and removal of dependent equations. A constant contradiction gives probability zero. For the remaining vector F, write B_i for the polar matrix of its i-th quadratic, so

$$
F_i(u+d)+F_i(u)=F_i(d)+F_i(0)+u^T B_i d.
$$

A direction d changes the whole vector by an amount independent of u precisely when it lies in the common kernel K of these matrices. On K the constant change w(d) is linear in d, since composing translations adds their shifts. Compute the image W and its dimension k by binary linear algebra. This finds every constant output shift induced by a translation of the current input. It permits dense directions involving original seeds and introduced names together.

Let P have as rows a basis of the orthogonal complement of W. For each d, the map u ↦ u+d permutes the uniform input. All targets in t+W therefore have equal mass. These are exactly the targets satisfying P F = P t. Summing their masses gives the exact reduction

$$
\Pr[F=t]=2^{-k}\Pr[P F=P t].
$$

The new checks are quadratic. Recompute the kernel after projection. A term that prevented a shift can vanish in a surviving linear combination, so a second pass can find directions that the first pass could not use. Every productive pass removes at least one equation. At most the original number of equations can be removed, with no branching or search over subsets.

Row operations and projections carry masks over the initial list of equations. For each final check the reported XOR of initial **mismatches** (left side plus target bit modulo two) equals its final mismatch pointwise. This distinguishes retaining a relation from simply declaring its individual operands irrelevant. For example, on fair z,a,b,c,d, the two conditions z+ab=1 and z+cd=0 share z. Translation of z flips both checks. Their XOR ab+cd=1 is the surviving condition, and the original event has half its mass. In this example that mass is (1/2)(3/8)=3/16.

## Bound on discovery and decision

With n uniform variables and r checks, each quadratic has O(n²) monomials. A pass performs Gaussian eliminations on polynomial-size binary matrices, evaluates r quadratics on at most n kernel basis vectors and XORs at most r checks per projected row. Provenance masks have r bits. All discovery and projection work, including the final unsuccessful pass, is polynomial. There is no hidden need to enumerate the elements of K or W.

Let s be the sum of the removed shift dimensions; ordinary dependent-row deletions do not contribute to s. For a consistent reduction with surviving event E the physical probability before the output complement is 2^(h−s) Pr[E]. When E has no checks its probability is one exactly. Otherwise invoke the previous one-pattern estimator with inverse precision D times 2^max(h−s,0). Scale and clip the resulting interval and apply the output complement. The final width is at most 1/D. With r' remaining checks the number of quadratic-sum queries is O(min(2^r', (1+r' D 2^max(h−s,0))²)). All rational quantities have polynomial bit length for fixed D. For every fixed c and D=4 this proves deterministic polynomial-time decision on every promised circuit with h−s ≤ c log₂(L+1), where L is the encoded input length. The condition itself can be checked in polynomial time before making those queries.

## The previous exponential family now takes two passes

For m ≥ 2 blocks take independent fair a_i,b_i,c_i,z,e. The gates toggle z by each a_i b_i c_i using a helper, then measure the NAND of the resulting z and e. After compilation the output factors are z + Σ y_i c_i and e, and the consistency equations are y_i+a_i b_i=0 (all sums here are modulo two). There are h=m artificial names y_i.

1. Translating the seed z or e flips its output factor independently. All other participating variables occur in a disjoint polar pair in an output factor or consistency equation. Hence the image has dimension two and its quotient retains precisely the consistency equations, up to a change of row basis.
2. In the remaining system each y_i is an independent additive shift of its own equation. The second image has dimension m and no check survives.

The pre-complement event has probability 2^(m−2−m)=1/4; the circuit has exact acceptance 3/4. The complete argument holds for every m. The implementation recovered the two dimensions 2 and 256 on the 1,284-gate instance without an exact statevector or enumeration of mask queries for intermediate names.

## A family where the translation-only algorithm takes exponential work

This section describes the solver at commit 023a9b5b59bcff80b1622554003828bf25ed5a5b. The [factored-moment argument](factored_moment_proof.md) applies another project method to the same gates.

Use two disjoint groups of m ≥ 2 independent fair triples. In each group the accumulator starts at zero. Toggle it by the XOR of all triple products using the same helper and nonlinear updates. Measure the NAND of the two accumulators. The two output factors after compilation are Σ y_ji c_ji, and the 2m consistency equations are y_ji+a_ji b_ji=0. All rows are independent as polynomials. For a direction in the common polar kernel, each consistency equation forces its a and b directions to vanish. Each output factor is a sum of disjoint pairs and forces all its y and c directions to vanish. The kernel thus induces no shifts. Echelon row operations preserve the common kernel. The implementation retains h=2m and 2m+2 checks and takes the exact route with 2^(2m+2) mask terms at fixed D=4. This is an actual cost for this entry point.

Each triple product is independently one with probability 1/8. The sign bias of either accumulator is therefore (3/4)^m. By independence the exact YES probability is 1−[(1−(3/4)^m)/2]², strictly greater than 3/4. The calculation by independence explains why the lower bound concerns this algorithm. No bound on the combined power of all project tools follows.

## Why recovering every semantically relevant wire is a stronger requirement

Suppose a procedure must tell whether fixing a marked intermediate bit to zero versus one changes the acceptance probability by *any* positive amount. Given a Boolean formula G(x), build a reversible computation of b₁ OR b₂ OR (t AND G(x)), with b₁,b₂,x independent and fair and t the marked bit. Standard reversible gates with fresh targets implement the formula in polynomial size. With t=0 the acceptance is 3/4; with t=1 it is 3/4+Pr[G(x)=1]/4. Both are promised YES. Detecting a change decides SAT even on this subclass. A satisfying assignment witnesses the difference in this monotone construction. An unconditional polynomial exact relevance finder would imply P=NP. The decision algorithm only needs a sufficient summary within the promise gap. [Cook–Levin theorem](https://theory.stanford.edu/~trevisan/notes/complexitynotes01.pdf)

If relevance instead means that the promised **label** changes between the two settings, gate any arbitrary promised source output V with a fresh control t using a Toffoli into zero. At t=0 the answer is NO. At t=1 it is the source answer. Both settings obey the promise. Conversely, two decisions suffice to test such label relevance when both settings are promised. Thus universal label relevance already contains the original decision problem. The project's earlier [one-qubit interface reduction](prefix_interface_proof.md) uses this same controlled-output construction.

## Verification

Run the [new checks](suffix_relevance_checks.py) and the [original pattern checks](joint_pattern_checks.py) with Python 3. They verify the reported masks pointwise, compare the exact mass identity on 560 random small quadratic systems, exercise shared masks and contradictions, and compare the gate entry point with independent statevectors. The large-size claims follow from the algebra. [Updated gate solver](joint_pattern.py)
