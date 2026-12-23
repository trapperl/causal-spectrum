# Math batch · 027, 029 and 030

[Implementation](batch_math.py) · [Tests](test_batch_math.py)

Each world is a separate learning problem with fresh data. Matched alternatives see identical samples. No outcomes feed back from evaluation to fitting. Use 16 paired block means as the units of inference. A required gain must exceed two paired standard errors, a result below minus two is adverse and the middle is inconclusive. Report every decision separately. These exploratory checks have no adjustment for multiple comparisons. Development used bases from 2810000 to 2829999.

| Study | Decisions fixed before the main runs |
|---|---|
| 027 | Require transfer gains over weighted addition and one extra term. Require at least 80% exact support on coupled systems and 90% simple rules on additive controls. Report dense performance separately. |
| 029 | Require joint gains over circle and axis, at least 90% shape recovery, 95% damped rejection and 80% compact recovery on rotations. Report the full quadratic arm even on ties. |
| 030 | Require at least 80% exact proof success and a gain over the small search. Require rejection of every altered map and coefficient. Require a joint gain over the numerical audit. |

## 027 · How do two responses interact?

[025](CUMULATIVE-RESULTS.md) combined previously learned responses using a fixed weighted sum. Here the learner receives paired residuals u and v directly. This isolates composition from sensor errors. The simulator uses three sine modes compressed into rational functions with [024's compressor](scientist_model.py). Each component draws a fresh normalized mixture and scale in [0.62, 1]. Only odd powers under simultaneous sign reversal are permissible. Training, validation and testing use four, three and five distinct pairs respectively, with 15 input amplitudes per pair.

The simulator mixes the two components linearly and adds two random mixed monomials of total degree three or five. A twin omits both extras. Outputs for fitting and selection have shared Gaussian noise of standard deviation 0.013 across twins. The sparse learner fits the two linear terms and up to two of ten further monomials, including pure powers, for 56 supports. It uses ridge 0.005 and selects on quantized validation squared error plus 0.004 squared per reading per additional term. Controls use weighted addition, at most one extra term, or all 12 terms.

**Transfer** and **additive** count worlds with noiseless test RMSE at most 0.025. **Close** counts individual coupled test readings within 0.025. **Support** and **simple** require the exact set of nonzero terms for each twin. Only sparse selection can simultaneously keep two interactions and drop irrelevant powers. Dense prediction remains an important comparison. The exported exponent pairs and coefficients can be applied with `combine(u, v, model['weights'])`. The operator family, degree bound and sparsity budget are supplied.

## 029 · What remains constant?

Half the systems are shifted kick–drift oscillators. The other half are evenly split between origin-centered circular rotation and rotation in unequal, possibly shifted coordinates. Each has a negative twin that contracts deviations from its fixed point by 5% per step. Observe position pairs directly with Gaussian noise of standard deviation 0.006.

The learner lifts coordinates to the five features x², xy, y², x and y. It centers each path separately, then takes the eigenvector of least within-path variation on eight 12-step paths. This uses the project's spectral idea on changing features. Omit the constant solution. Compare circle, linear, diagonal, centered quadratic, axis-aligned with linear terms, and full quadratic. Scale drift by the spread of path means so a nearly constant feature cannot trivially win. Select on six fresh ten-step paths by quantized mean squared drift plus 0.003 squared per extra degree of freedom. Accept only at normalized RMS drift at most 0.04. The circle, axis-aligned and full controls use the same acceptance rule.

**Conserved** requires acceptance and the same drift limit on twelve new noiseless 48-step paths. **Shape** requires acceptance and absolute coefficient cosine at least 0.995 against the hidden quadratic. **Reject** counts declined damped twins. **Joint** requires conservation and rejection on a matched pair. **Compact** counts conserved fits with fewer than five nonzero coefficients on the rotation subset. A numerical invariant may still fail outside tested paths.

## 030 · From a conjecture to a certificate

Use fresh kick–drift systems from the same family as 029. The learner estimates a full quadratic from eight 12-step trajectories at noise 0.0001. Divide coefficients by the signed largest magnitude component. Multiply by integers one through 128 and round to propose small integer polynomials. Select by quantized drift on eight independent, noiseless nine-step paths. The small control sees only the first 16 proposals. Ties prefer the shorter denominator. No simulator parameters enter the proposal.

Only after freezing the conjecture does the checker receive the rational affine map T with denominator D. It expands D² times the difference H(T(x,y)) − H(x,y) with exact Python integers. A proof requires a nonzero polynomial H and six vanishing coefficients, including the constant. Tests independently compare the expansion to arithmetic with rational numbers. The conclusion applies to every real x,y under that specific supplied map.

The numerical audit checks 48 random points in the square with both coordinates in [−1,1] and accepts maximum absolute drift below 0.001 after unit coefficient normalization. Test two near misses independently. Change the first matrix entry by 1/(72 × 65536) or add 1/65536 to the first coefficient before reducing the integer proposal. **Proved** and **numeric** compare the two search budgets on unaltered systems. **Reject** and **changed_coefficient** compare the exact and numerical checks on each alteration. **Joint** requires accepting the original and rejecting both alterations. The perturbations deliberately test the limits of the supplied tolerance.

The first proposal is exported even if invalid. Load its JSON and use `batch_math.verify_proof(model)` to recompute the certificate. This verifies the equation for the map in the file. It does not establish that noisy observations uniquely determine the map, or that the identity is new to mathematics.
