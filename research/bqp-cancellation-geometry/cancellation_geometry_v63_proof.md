# Round 63 — Recovering hidden parity planes after a change of coordinates

The 29 gate lists that stopped Round 62 all yield exact decisions with exponential enumeration disabled. Across all 36 archived rewrites and 18 fresh dense rewrites, the hard branch's hidden two-dimensional parity spaces were also recovered and independently checked. Decision and plane recovery use the same algebra; only the latter needs the full space of quadratic identities.

## What the readout actually sees

In a verified two-phase circuit, Round 60 reduces the output probability to two signed expectations. On either branch let F be the cubic input phase, let H be the quadratic readout polynomial, and let w be drawn with probability equal to the squared normalized Walsh amplitude of F. Round 25 computes independent masks a_i spanning the smallest space W such that H(w)=h(y), where y_i=a_i·w. All polynomials here are multilinear Boolean polynomials over the two-element field.

Compute g_i(x)=F(x+a_i)+F(x). Test whether D_{a_j}g_i vanishes identically for every distinct pair. The same-direction difference automatically vanishes. Passing implies that each g_i is invariant under W and F is affine on every coset of W. The test costs polynomial time in the explicit phase and readout. It is independent of the basis chosen for W.

**Projection identity.** When the test passes, y has exactly the distribution of (g_i(X)) for a uniformly random X. To see this, fix any binary coefficients t_i. Set a to their linear combination of the a_i. Fourier autocorrelation makes the signed parity moment of t·y equal to the uniform average of the sign of D_a F. Telescoping along the selected directions gives D_a F equal to the corresponding sum of g_i at the same X, because translating by earlier directions preserves each g_i. All parity moments of the two distributions therefore agree, which determines the joint distribution exactly. This proof uses the established Walsh autocorrelation identity. [Bera, Maitra and Tharrmashastha](https://arxiv.org/abs/1808.04448)

Substitute the g_i into h and cancel repeated monomials. The resulting polynomial has degree at most four and can be formed in polynomial time. If constant, the signed expectation is known. If quadratic or lower, Round 16 computes it with one quadratic Gauss sum. No statevector or enumeration of assignments to W is needed. The Python solver uses Round 62 as its exact fallback if the projection test fails or the result has degree three or four.

On the shared-mask family, in the original parity chart each hard pair has values xy and x(1+y), whose product vanishes pointwise. On the other branch both entries equal x(1+y), whose square reduces to itself. The pulled readouts are respectively zero and a sum of m independent quadratic block terms. Exact gate probabilities are (1+2^(-m))/4 and its complement as before. Under any invertible binary change of the unmeasured coordinates with the dual change to the other phase, the projection criterion and pulled degree are preserved. Hence the family decision costs polynomial algebra and one quadratic sum for any such change at every size. This count excludes discovery work.

## Recovering individual planes

For the optional diagnostic, substitute the g_i into every constant, linear and quadratic monomial in y. The kernel of the coefficient matrix is precisely the space of all degree-at-most-two identities on occupied projected outcomes. The equality follows from the projection identity and uniqueness of multilinear Boolean polynomial coefficients. This matrix has O(k²) columns for k projected parities and at most O(n⁴) coefficient rows. It does not enumerate the 2^k parity outcomes.

On the hard branch in block coordinates the projected support is a product of triples of allowed corners. Its quadratic identities are exactly the span of the m forbidden products. In one block the constant and the two coordinate functions are independent on its three allowed corners. Taking tensor products proves that all monomials that select at most one coordinate from each block remain independent. This characterizes the full quadratic kernel after the invertible parity change as well.

Let H₀ be the polar matrix of the quadratic readout in its essential coordinates. It is invertible on this family. For each identity with polar matrix K, compute K H₀⁻¹. In block coordinates these operators select subsets of the m planes, acting by identity or zero on each. Their simultaneous image and kernel splittings isolate the individual planes because the identities span every individual block selector. An invertible coordinate change conjugates these operators and carries their common subspaces along with it. This is a deterministic polynomial procedure. The implementation checks invariance and idempotence on the summands, keeps only two-dimensional spaces with a corresponding full Boolean identity, and can return no planes on other inputs. The experiment independently checked that each returned plane has exactly one missing corner via the earlier three-moment method.

## Results

| Data wires | Archived rewrites | Round 62 exact at cap zero | Round 63 exact at cap zero | Additional dense charts solved |
| ---: | ---: | ---: | ---: | ---: |
| 9 | 12 | 5 | 12 | 6/6 |
| 17 | 12 | 1 | 12 | 6/6 |
| 25 | 12 | 1 | 12 | 6/6 |

All 54 cases used one quadratic sum for the decision. Additional marginal checks of the planes are separate. The 9-wire cases were also verified by independent statevectors. On the 193-wire shared-mask circuit the decision took one sum, compared with 145 in Round 62. The large result was checked against the family formula. A further 112 random gate lists matched independent statevector probabilities. The Round 62 verification script reproduced its archived results byte for byte.

## Exact evaluation versus the promised decision

One six-variable control has two independent projected gradients xy and st. They pass the projection test, but their product xyst retains degree four. Its exact signed expectation is 7/8; the implementation correctly uses its fallback. Another control has a nonzero mixed derivative, violating the projection test itself.

There is a theoretical consequence for the original goal. If **both branches pass the projection test**, their signed expectations are biases of degree-at-most-four polynomials. Viola's explicit generator fools fixed-degree Boolean polynomials to constant error with O(log n) seed bits. Enumerating all seeds deterministically and evaluating the pulled polynomial costs polynomial time for fixed degree and error. For example, choose generator error small enough to approximate each signed expectation within 1/8. From Round 60's formula the resulting output probability error is at most 1/16, sufficient for the 1/3 versus 2/3 promise. This deduction covers genuine quartic pullbacks on this circuit subclass. The exact Python solver does not implement or benchmark the generator. Circuits where the phase fails to be affine along the measured directions remain outside this argument. [Emanuele Viola, The sum of d small-bias generators fools polynomials of degree d](https://www.khoury.northeastern.edu/home/viola/papers/d.pdf)

[Solver and plane finder](cancellation_geometry_v63.py) · [Checks](cancellation_geometry_v63_checks.py) · [Results](cancellation_geometry_v63_results.jsonl)

Run `OPENBLAS_NUM_THREADS=1 python cancellation_geometry_v63_checks.py` from this directory.
