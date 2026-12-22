# Cancellation geometry tool inventory

This is a map of the reusable tools in the P versus BQP side project through the [aligned-branch proof](aligned_branch_proof.md). It groups revisions of the same algorithm together. The physics workbench on the main branch has a different purpose. Round numbers below refer to the cancellation-geometry branch.

## Which tool to reach for

| Tool and source | Input → output | Where it helps and where the cost enters |
|---|---|---|
| [Gate normalization, causal cone, Pauli propagation, stabilizer quotient, tensor and decision-diagram simulators](bqp_experiment_v5.py) | Gates, initial state and measured wire → smaller circuit, exact probability or certified interval depending on the engine | Remove irrelevant gates and equivalent terms before expanding. Pauli term count, diagram size and contraction width can grow exponentially. The small exact statevector is also an independent reference. |
| [Path and decision polynomial compiler](bqp_experiment_v5.py), [normalization audit](cancellation_geometry_v67_proof.md) | General gate list → Boolean polynomial, live variables and a power-of-two normalization | Common entry into signed counting for arbitrary supported gates. Construction is polynomial. The normalized sign sum still has to be evaluated or bounded. |
| [Reversible predicate and phase-block readers](cancellation_geometry_v44.py), [Boolean polynomial extraction](cancellation_geometry_v45.py) | Recognized compute–mark–uncompute gates → first phase, second phase, measured parity and complement | Preserves a two-phase layout whose structure can be lost in general compilation. Enforces its layout and intermediate degree limits. R41–44 also recover bounded-width predicates and use certified density or sparse-state approximations on those families. |
| [Binary kernels, derivatives and exact quadratic Gauss sums](cancellation_geometry_v16.py), [cubic radical](cancellation_geometry_v21.py), [essential parity coordinates](cancellation_geometry_v25.py) | Coefficients → directions that simplify a phase, its effective coordinates, or an exact signed sum | These are the main polynomial-time primitives. A cubic derivative is quadratic, which makes one parity moment cheap on a cubic Walsh branch. A large collection of such moments can still be expensive. |
| [Hidden-coordinate search and selectors](cancellation_geometry_v47.py), [affine support discovery](cancellation_geometry_v61.py) | Phase or frequency polynomial → parity masks, support equations, restricted phases | Find joint conditions from coefficients, including conditions a single wire misses. The complete selector search costs $2^{O(k^2)}\operatorname{poly}(L)$ for $k$ selectors. Support equations for cubic Walsh branches are polynomial to recover. R6–11, 17 and 22–29 also develop lifts, rank reduction, nonlinear coordinate changes, constraint identities and reuse across restrictions. |
| [Sign-reversing translations and conditional flips](cancellation_geometry_v38.py), [translation quotient](cancellation_geometry_v20.py) | Signed groups → exact cancellations or a smaller residual with its scale and sign | R19–21 and R30–40 search for equal and opposite terms, including flips depending on other bits. A verified flip removes its whole group. Completeness depends on the allowed form of the flip. Search and residual work count. |
| [Signed interfaces and residual bounds](cancellation_geometry_v18.py), [verified contraction plans](cancellation_geometry_v50.py), [partial contractions](cancellation_geometry_v58.py) | Phase plus a partition, restriction or ordering → local tables, signed remainder, work estimate or interval | R12–18, R34–37 and R48–58 merge equal boundary behavior, eliminate variables and bound unfinished terms. R68–71 reuse gate order and forecast table entries. Table size can be exponential in width. The [modular/CRT evaluator](bqp_modular_experiment.py) changes arithmetic, but retains the width cost. |
| [Path-difference grouping](cancellation_geometry_v59_proof.md), [split on the measured parity](cancellation_geometry_v60_proof.md) | Two extracted phases → surviving path differences or two weighted Fourier expectations | R59 takes at most $2^d$ quadratic sums after polynomial discovery. R60 changes the problem before computing the dimensions, which sometimes makes a large sum cheap. |
| [Fourier supports and parity marginals](cancellation_geometry_v61.py), [measured-direction projection](cancellation_geometry_v63_proof.md), [quadratic-coset projection](cancellation_geometry_v64_proof.md) | Cubic first phase and readout weight → impossible outcomes, exact joint masses, a smaller readout or a sampler | An exact marginal on $r$ requested parities takes at most $2^r-1$ nontrivial quadratic sums. R62–64 find hidden planes and exploit the part of a distribution the output actually sees. R64's sampler is executable. Its general deterministic approximation in the stated subcases invokes a published generator. |
| [Hidden block decomposition](cancellation_geometry_v51.py), [doubled-phase evaluator](cancellation_geometry_v65.py), [signed boundary tables](cancellation_geometry_v66.py) | Cubic sign sum or quadratic-weight branch expectation → recovered blocks, exact contributions, magnitude bound, or abstention | R65 can consume a quadratic weight under a cubic Walsh distribution. R66 can eliminate a coupled block if only one boundary value survives. It also has a special complete-graph rule. The full polynomial, including lower-degree couplings, must pass the checks. |
| [Symbolic observables and forced sectors](cancellation_geometry_v69_proof.md), [basis-outcome witnesses](cancellation_geometry_v72_results.md), [interior projections and dependency cuts](cancellation_geometry_v73_results.md), [parity sectors](cancellation_geometry_v75_results.md) | Gate list and measured wire → a rigorous interval for acceptance | R69–76 certify from part of the state and can stop early under the promise. A dependency cut optimizes a stated score in polynomial time. Computing the mass at that cut can dominate. [Two-wire mass reduction](two_wire_mass_reduction.md) shows why there is no generic cheap-mass assumption. |
| [Quartic weighted overlaps](quartic_readout_proof.md), [grouped promise approximation](quartic_readout_decision.md), [aligned-branch disagreements](aligned_branch_proof.md) | Two-phase gates → exact probability, theoretical decision guarantee, or certified interval | The exact quartic route links R47 and R59. The grouped approximation controls error by total absolute weight and uses a generator proved elsewhere. This generator route has no timed implementation here. The alignment solver uses linear equations and at most 32 quadratic sums per nonempty disagreement hull. |
| [General decision portfolio](cancellation_geometry_v75.py), [benchmark and independent checking](cancellation_geometry_v75_checks.py) | A gate list → YES, NO, GAP or UNRESOLVED with an interval. A benchmark row can also record timeout or error | The portfolio runs several bounded routes with fallbacks. Independent statevectors, Walsh calculations, equivalent rewrites, controls, ablations and frozen panels check correctness or coverage. They do not supply a worst-case time bound. |

## Where the tools already meet

- **General circuits.** R75 probes one- and two-parity sectors and falls back to R74. R74 uses R71's observable-contraction planner with a dependency-cut and earlier-witness fallback. R70 in that chain already has symbolic, temporal, quotient, signed-search and R67 structural routes. R67 calls earlier radical, block and boundary-table primitives on the general compiler output. Passing through that chain does not run every specialized gate reader.
- **Recognized two-phase circuits.** R59, R60–66, the quartic solver and the alignment solver share extraction and algebraic primitives. They expose distinct entry points. In particular R65's branch-level evaluator can accept a reduced problem even when its original gate entry point rejects a quartic second phase.
- **Cost planning.** R50 and R71 already verify or forecast costs for particular contraction choices. A new planner would need to account for discovering and evaluating reductions across representations, including failed attempts. Merely collecting the existing names in one dispatcher would add little.
- **Limits documented in the archive.** The [R61 tool audit](cancellation_geometry_v61_proof.md) separates the discovery, evaluation, fallback and checking tools. The [R67 coverage audit](cancellation_geometry_v67_proof.md) distinguishes a universal input representation from a universally efficient solution. On one circuit the raw sign bias was $2^{-127}$ even though the acceptance probability was exactly zero. Losing the normalization changes what accuracy is sufficient.

## What binds the calculations

The common quantity is the measured sign expectation $E=1-2p$. For a promised circuit, $E\geq 1/3$ means NO and $E\leq-1/3$ means YES. A reduction can change coordinates, introduce two branches or express E as a weighted sum of residual expectations. What must travel with that sum is the sign, normalization, distribution of each residual, and uncertainty or work still required.

Two individually inconclusive final probability intervals each contain both promise thresholds. Their intersection still contains both. The productive combination happens earlier. One routine derives an equation *inside the calculation*, and a second routine uses that equation to reduce the remaining work. R47 to R59 on quartic readouts is an established example. The following handoff is another.

### A checked handoff that the alignment entry point misses

Let H denote the branch readout, μ the aligned first-branch Fourier distribution, and ℓ the shift aligning the second branch. Define Δ(w)=H(w)+H(w+ℓ) over the binary field. Δ=1 marks disagreements. As H is at most cubic, Δ is at most quadratic. The present alignment solver bounds each direction of disagreement by the mass of its affine hull.

Instead, ask whether a quadratic Q agrees with H on Δ=1. This is an application of the project's Boolean vanishing-relation technique. Match coefficients in $(H+Q)\Delta=0$ by binary linear algebra. The search size is polynomial at these degree limits. If it succeeds, write $M(R)=\mathbb E_\mu[(-1)^{R(w)}]$. Since agreement contributes zero and $1_{\Delta=1}=(1-(-1)^\Delta)/2$, before an output complement the exact identity is

$$
p=\tfrac12-\tfrac14\left(M(Q)-M(Q+\Delta)\right).
$$

Both requested weights are quadratic. They fit the R65 evaluator directly. It may decline. The identity alone gives no general polynomial evaluation guarantee. If it supplies intervals for the two weights through some other sound evaluator, the signs and factor 1/4 likewise specify how to propagate those intervals.

On a purpose-built seven-data-wire, 59-gate input, alignment alone gave [0,1]. The fit and the R65 evaluator gave $M(Q)=1/2$ and $M(Q+\Delta)=-3/8$. The resulting $p=9/32$ matched the independent statevector. The existing R75 portfolio already found $9/32$ by reduced min-fill contraction. This is a verified example of reuse and an alternative explanation of the answer. It establishes neither extra portfolio coverage nor a speedup. The example is a diagnostic in this note.

### The open proof obligation

For this project, even a fixed finite list of sound, uniformly polynomial-time methods would suffice if their covered families together included every promised input. They could all be run. The archive has proofs for subfamilies, counterexamples to particular parameter bounds, and instances where different routes compensate for one another. It lacks that coverage theorem. For repeated reductions one must additionally bound the total cost, including discovery, the number and size of residuals, and the precision lost when recombining them.

A concrete next proof question is when equality *on the surviving outcomes* makes a residual fall into a class an existing evaluator already solves cheaply. For the handoff above this means proving both that the quadratic fit exists and that the two normalized expectations can be bounded within a total polynomial budget on a family missed by the current routes.

## Reproduce the handoff

Run this Python snippet from the research directory with the project's dependencies installed.

```python
from collections import defaultdict
from fractions import Fraction
from itertools import combinations

from aligned_branch_decision import alignment, solve as hull_solver
from bqp_experiment_v5 import reference
from cancellation_geometry_v9 import mul
from cancellation_geometry_v16 import derivative
from cancellation_geometry_v33 import affine_space
from cancellation_geometry_v44 import phase_blocks
from cancellation_geometry_v45 import layout, monomial_oracle, predicate
from cancellation_geometry_v60 import readout_branches
from cancellation_geometry_v65 import certificate
from cancellation_geometry_v75 import decide

# Build a control circuit. Everything below the construction reads the gate list.
a,b,u,v,i,j,k = [1 << t for t in range(7)]
first = {a|u|v, i|j|k, a|b}
second = {b|a, b|u|v, b|a|i|j}
gates, output = layout(7, monomial_oracle(7, sorted(first)),
                       monomial_oracle(7, sorted(second)), [1])
data, prefix, mark1, middle, mark2, shift, flip = next(phase_blocks(gates, output))
n = len(data)
s = sum(1 << pos for pos, wire in enumerate(data) if wire in shift)
H, (f0, f1) = readout_branches(predicate(data, prefix[n:], mark1),
                                predicate(data, middle, mark2), n, s)
_, ell = alignment(f0, f1, n-1)
delta = derivative(H, ell)

# Find a quadratic Q agreeing with H wherever the two readouts disagree.
axes = [1 << t for t in range(n-1)]
terms = [0] + axes + [v|w for v,w in combinations(axes, 2)]
rows = defaultdict(int)
for index, term in enumerate(terms):
    for monomial in mul({term}, delta):
        rows[monomial] |= 1 << index
rhs = mul(H, delta)
fit = affine_space([(rows.get(m, 0), int(m in rhs)) for m in rows.keys() | rhs],
                   len(terms))
assert fit is not None
Q = {term for j,term in enumerate(terms) if (fit[0] >> j) & 1}
assert not mul(H ^ Q, delta)

# Use the bounded Round 65 certificate directly, without an exponential fallback.
means = [certificate(f0, weight, n-1) for weight in (Q, Q ^ delta)]
assert all(result is not None for result in means)
a0, a1 = [result.expectation for result in means]
p = Fraction(1, 2) - (a0-a1)/4
if flip:
    p = 1-p
old = hull_solver(gates, output)
baseline = decide(gates, output)
assert (old.lower, old.upper) == (0, 1)
assert p == baseline.lower == baseline.upper == reference(gates, output)[0]
print(len(gates), old.label, a0, a1, p, baseline.method)

```
