# Exact decisions with a quartic second phase

The two-phase algorithm of Round 59 extends to a genuinely cubic measured derivative of the second phase when a small, discoverable set of parities makes that derivative quadratic on every cell. The first phase stays cubic, and the circuit layout, gate extraction conditions, measured parity and optional complement are those of Round 59. An unbounded family below needs one parity and at most four quadratic Gauss sums regardless of width.

## Prior results checked

| Work | Relevant established result |
|---|---|
| [Round 44 and Round 45](README.md#round-44--two-phase-layers-with-exponentially-many-formal-shifts) | Round 44 admitted arbitrary second predicates with an extractable bounded-width CNF first phase and an approximation argument. Round 45 admitted a cubic first phase and already accepted a quartic second phase when its derivative along the measured shift was quadratic. |
| [Round 47](README.md#round-47--finding-parities-that-only-work-together), [Round 59](cancellation_geometry_v59_proof.md) | Round 47 found parity restrictions making an explicit cubic quadratic. Its two-phase entry point applied the restrictions to the two copies of the first phase. Round 59 grouped differences of first-phase paths against a quadratic frequency weight. |
| [60](cancellation_geometry_v60_proof.md), [61](cancellation_geometry_v61_proof.md), [62](cancellation_geometry_v62_proof.md), [63](cancellation_geometry_v63_proof.md), [64](cancellation_geometry_v64_proof.md) | Conditioning on the readout, recovering Fourier-support constraints and parity planes, and projecting onto directions visible to the readout extended the covered families. Round 64 proved an exact sampler and deterministic decision guarantees under additional restrictions. Their two-phase readout weight was quadratic or lower. |
| [65](cancellation_geometry_v65_proof.md), [66](cancellation_geometry_v66_proof.md) | Doubled phases, block decomposition and exact boundary sums handled interacting examples, including complete-graph readouts. |
| [67](cancellation_geometry_v67_proof.md), [68](cancellation_geometry_v68_proof.md), [69](cancellation_geometry_v69_proof.md) | The gate-to-cubic compiler covers general circuits. Its normalization matters for decision. Raw elimination width can grow linearly, and symbolic signs or forced sectors can resolve some such circuits. |
| [70–72](cancellation_geometry_v72_results.md), [73–74](cancellation_geometry_v73_results.md), [75](cancellation_geometry_v75_results.md), [76](cancellation_geometry_v76_results.md), [two-wire reduction](two_wire_mass_reduction.md) | These established benchmark coverage, projection and sector bounds, and a polynomial-time optimizer for a specified cut score. A later reduction showed that estimating a supplied two-wire mass for arbitrary prefixes can already encode PromiseBQP. Here the signed overlap is derived from the recovered phases. No sector probability is taken as an oracle. |

The extension below uses the Round 47 search on the *second-phase derivative*, then the Round 59 evaluator on each quadratic weight. The claim is relative to those stated algorithms. Other project methods or published algorithms may also decide particular members of this family.

## Theorem and input

Let L count the explicitly listed data width n and input description length. Accept explicit multilinear Boolean polynomials F of degree at most three and G of degree at most four, or the verified Round 59 gate layout with recoverable predicates. The gate reader tracks intermediate degree at most four in each reversible compute block. The output mask is s. Over the binary field form H(w)=G(w)+G(w+s), which has degree at most three.

Let k be the minimum number of independent linear parities needed to make H quadratic on every cell where their values are fixed. Use the masks returned by Round 47's deterministic minimum-size search and the pivot substitutions below. Let D be the largest Round 59 path-difference dimension in the consistent calls generated from those masks. Take D=0 if they are all inconsistent.

The exact output probability can be computed deterministically in

    [2^O(k²) + 4^k 2^D] poly(L)

bit operations. For k=0 the search has only polynomial overhead. Thus k=O(sqrt(log L)) and D=O(log L) suffice for polynomial time, including discovery. The caps on k and D may be set before execution for a polynomial-time algorithm that declines outside its coverage. This guarantee uses D for the masks actually found. The algorithm does not optimize D over all parity bases.

## Proof

1. **Recover the quadratics.** Fixed-degree Boolean polynomials have polynomially many coefficients. The gate layout, extraction and construction of H therefore take polynomial time under the stated input assumptions. The Round 47 search for masks, run with increasing budgets, costs at most 2^O(k²) poly(L) up to its first success. The criterion is that the third derivative tensor vanish on triples of directions in the common kernel. Write the recovered masks as the rows of P. On each of the 2^k cells Pw=b, eliminate k pivot coordinates by affine substitution. The resulting polynomial Q_b in the remaining physical coordinates has degree at most two. Interpret it on the full space by ignoring the eliminated coordinates. On its own cell Q_b(w)=H(w). This also gives a direct check of the returned masks.

2. **Keep the signed amplitudes.** Let A(w) be the normalized Walsh amplitude of the first phase. For any real weight f define the linear functional
       
       M(f) = sum_w A(w) A(w+s) f(w).

   Pulling the measured parity through the last Hadamards shows that its expectation is E=M((-1)^H). The terms A(w)A(w+s) may have either sign. For a binary vector j of length k, use the character (-1) raised to its binary dot product. The exact cell indicator is

       1[Pw=b] = 2^(-k) sum_j (-1)^(j·b + (Pᵀj)·w).

   If Pw=b every term is one. Otherwise the terms cancel in pairs along a bit where Pw and b differ. Substituting this identity into the sum over the cells gives

       E = 2^(-k) sum_{b,j} (-1)^(j·b) M((-1)^[Q_b(w) + (Pᵀj)·w]).

   There is no intermediate measurement or independence assumption. This identity also handles arbitrary Fourier amplitudes equal to zero. For k=0 it is exactly the original quadratic-weight overlap.

3. **Price and evaluate the calls.** Each inner weight is a quadratic sign because the character adds only a linear form. Round 59's overlap derivation accepts any quadratic frequency weight with the original path shift s. Its translation cancellations, quadratic interpolation and normalization work even when a twisted weight is not itself a phase derivative. A consistent call computes its dimension d by elimination and uses 2^d quadratic Gauss sums; an inconsistent call vanishes. There are 4^k calls. The 2^(-k) factor and the common Round 59 denominator 2^(2n) keep accumulation exact with O(n+k) bits for signed numerators, allowing also for the number of terms. Finally p=(1−E)/2, or (1+E)/2 after a complement. These costs give the theorem. With fixed logarithmic caps every candidate layout is checked within polynomial time, and the existing gate reader produces polynomially many candidates.

## A growing promised family outside the earlier second-phase condition

Use t=m+2 pairs of data wires, m≥1. Write x,y for the two registers before the middle Hadamards and a,b for their dual frequency labels. Indices start at zero. Set

    F(x,y) = x·y + R(y)
    G(a,b) = b₀ [a₀ + a₁ sum_{i=2}^{m+1} a_i b_i].

Here R is any cubic or lower, for example a sum of disjoint cubic products on y. Prepare, apply the two phases and measure the parity with shift along b₀ as specified above. The measured derivative H=a₀+a₁ sum a_i b_i has genuine degree three. Fixing a₁ gives two quadratic restrictions. Thus k=1 for every m. In every inner call, translations of the input x coordinates lie in the cubic radical of F; their affine derivatives are the individual y coordinates. The Round 59 cancellation equations fix every y component of the path difference to the corresponding x component of s. The remaining differences vary only in x directions, all in the radical. Consequently D=0 independently of which successful selector the search chose.

For an independent analytical check, summing over x first gives A(a,b)=2^(-t)(-1)^[a·b+R(a)]. The product of the two shifted amplitudes supplies precisely the sign (-1)^a₀. After cancellation with the a₀ in H, E is the uniform mean sign of a₁ sum a_i b_i. For a₁=0 that sign is one. For a₁=1 each independent pair contributes mean sign 1/2. Hence

    E = (1+2^(-m))/2,        p = (1−2^(-m))/4.

The original and complemented versions are promised NO and YES at every width. Removing the quartic part would instead give p=0 before complementing. The quartic terms affect the observable. The Round 59 and Round 45 two-phase entry points respectively require cubic G and quadratic H; this family increases the domain of the specified exact route. The existing analytic paired-Walsh identity helps verify this example. The algorithm and its bound apply beyond that identity.

## Verification and remaining limit

The implementation shares the existing gate reader, selector search, affine restriction and signed-overlap routines. Run the following from this directory.

```sh
python quartic_readout_checks.py
```

The 41 comparisons against a separate exact gate simulator comprise four small members of the analytical family, a circuit requiring two masks (one multiwire mask), and 36 small gate lists with varied phases and measured parities. The two-mask test returned 17/32 in the promise gap, useful for checking exact normalization and signs. Larger family members were checked against the formula, including both complements at m=10 on 24 data wires. The all-size guarantee follows from the proof.

Either structural cost can still grow. Even with k=0, Round 59 already gives promised inputs with linear d for this evaluation strategy. One remaining proof question is whether correlations among the twisted weights can be used to evaluate their *combined* signed sum cheaply when individual calls have large d.

[Implementation](quartic_readout.py) · [Verification code](quartic_readout_checks.py) · [Recorded output](quartic_readout_checks.log)

Standard mathematical background includes character orthogonality and representations of quantum circuit sums by Boolean polynomials. [O’Donnell, Analysis of Boolean Functions, chapter 1](https://www.cs.cmu.edu/~odonnell/papers/Analysis-of-Boolean-Functions-by-Ryan-ODonnell.pdf) · [Montanaro, Quantum circuits and low-degree polynomials](https://arxiv.org/abs/1607.08473)
