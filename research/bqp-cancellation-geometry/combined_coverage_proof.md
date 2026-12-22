# A promised family missed by the current combined solver

**Theorem.** Fix the public [shared_value_messages.decide](shared_value_messages.py) at revision d3eb2b2, with its zero input and one measured output. Allow any branch/table cap bounded by a fixed polynomial in the input description length. For every sufficiently large parameter r the two explicit circuits below have opposite promised answers, and this entry returns the interval [0,1] on both. The same two inputs also give [0,1] for the separate [paired_disagreements.analyze](paired_disagreements.py) with any fixed polynomial cap of its own. Running both and intersecting their intervals therefore still abstains. The claim covers the actual dispatch chain, including both coherent fallbacks. Historical standalone solvers and future program changes are outside the quantifier.

## Gates and answers

Take r hub sites. For each unordered pair of hubs i,j include the direct edge ij and add a separate site s_ij adjacent only to i and j. Thus m = r + binom(r,2) sites have 3 binom(r,2) edges. Use the existing [two-layer generator](paired_disagreement_families.py). Each site has three bits a,b,c. On all 3m bits apply H, the diagonal sign of

    f = sum_i a_i b_i c_i + sum_{ij an edge} a_i a_j  (mod 2),

another full H, the same phase, and a final full H. Each phase gate is implemented as H/CCX/H or H/CX/H. A layer of X gates followed by a fresh-target AND chain tests return to zero. An optional X on the measured target complements this test. The unflipped count is 21m + 18 binom(r,2) − 1 native gates, and dense wire labels use O(log r) bits. No oracle or auxiliary data are inputs to either solver.

The return amplitude is a signed sum over two successive labels per wire with denominator 2^(9m/2). Hold the two central a labels at each site fixed. Summing the other four bits there gives weights w = (4,4,4,−8) in order 00,01,10,11, including the central Hadamard sign. These weights follow directly by summing the 16 local assignments, as in the [preceding proof](paired_disagreement_proof.md). Each edge contributes a unit sign. The triangle inequality gives p ≤ (20²/2⁹)^m = (25/32)^m. Thus r ≥ 3 suffices for NO, and the flipped circuit is YES.

For an independent exact calculation write h_i for a two-bit hub label. Summing one pair site gives the pair factor K(u,v) = (−1)^(u·v) sum_t w_t (−1)^((u+v)·t), including the direct edge. The remaining sum of products of w and K depends only on the four counts of hub labels. There are binom(r+3,3) such count vectors, each with its multinomial multiplicity. Squaring the integer sum and dividing by 2^(9m) gives the exact p. This also exhibits a polynomial calculation for this family independent of the solver under audit.

## Which routes can run

The last non-complement gate is a single CCX on the measured target, with a preceding CCX on a different target. The raw circuit begins with consecutive H gates and later has H gates following native controlled gates. These features survive either choice of output polarity.

| Public route or dependency | What happens on these inputs |
|---|---|
| Affine trace groups, three-copy key, shared threshold | The trace reader requires an initial H/CX pair. An exactly decoded key must end in CX. The threshold reader needs a final CX after stripping output X. None matches. The bounded sparse simulation inside the key route is reached only after a successful decode. |
| Fair interface, joint compiler, promise shortcuts | The fair interface and joint compiler reject later H gates (or a repeated initial H). Peeling the AND chain leaves all 3m factors, each written repeatedly, including by X. The independent untouched-factor test therefore finds none. All subsequent fair rank, block, conditioning and pattern evaluations require successful joint compilation. |
| Live average and its alternatives | Live averaging, late readout, factor/XOR marginals and agreement all require a classical suffix after initial fair gates. The rescheduled common-control readout also needs at least two consecutive CCXs on the output. |
| Fourier shortening and fresh banks | The parity-tail reader finds no CX tap on the output. In the quadratic bank reader, undoing the last AND and the preceding AND already produces a cubic readout on distinct controls, before any bank is reached. The fresh-bank compiler either rejects the closing bank or finds the final phase bank acting on tags previously written by the initial H gates. The full intervening H layer separates the two banks in the native list. |
| General coherent routes | The public entry now tries the signed block tables and then the coherent residual-function table on the original circuit. Both obstructions below concern the compiled phase these routes actually receive. |

The relevant dispatch and guards are in [shared_value_messages.py](shared_value_messages.py), [promise_grid.py](promise_grid.py), [live_fair_average.py](live_fair_average.py), [joint_pattern.py](joint_pattern.py) and [quadratic_fourier_transport.py](quadratic_fourier_transport.py).

## A common part of the actual compiled decision polynomial

The coherent routes use the matrix element of U† Z U. Consider the free path variables on each data wire between its initial H and the next full H layer. On these first 3m variables, setting all other variables to zero restricts the decision phase exactly to f above, for either output polarity.

To see this with the compiler rewrites, all the wires are in the backwards cone of the AND chain. Lowering a conjugated native flip gives the same diagonal gate, since adjacent H pairs cancel. Commuting and cancelling an H across operations disjoint from its wire can move the opening or closing H on that wire past operations on other wires. Its first local cubic and the next full Hadamard still separate the first path segment from all later segments. Distinct first-layer graph edges occur once there. A Hadamard link to the next segment is quadratic with a later variable, and the zero initial endpoint contributes no phase term. All later diagonal and readout terms use later variables. The same argument works when the compiler first cancels native involutions: removing adjacent wirewise H pairs before lowering removes the same cancelling H pairs in the lowered stream. Controlled gates on the same support in different layers are separated by a basis change on their wires. The [checks](combined_coverage_checks.py) independently extract the first variable on each wire from the actual normalized stream and compare the entire restricted polynomial with f.

### 1. Shared-value tables, including single-bit conditioning

In the graph of variables joined by monomials, all first-layer central hub variables form a clique. For r ≥ 4 they belong to a single biconnected block. For each hub, its cubic triple also forms a triangle. If the triangle is in a different block, its hub variable is a boundary vertex of the clique block and must be pinned there. If it is in the same block, one of its three vertices must be pinned, either as a boundary vertex or by the interior cubic cover. The r triples are disjoint, so this one block needs at least r pins. Extra edges can merge blocks but preserve this argument.

The conditioning fallback deletes one variable and builds a support graph for both of its values. At least r−1 hub triples survive intact with their hub vertices still a clique. The same argument forces r−1 simultaneous pins after every choice. The implementation uses the union of reduced monomial supports, so terms from other parts of the circuit cannot erase these intact triples in its planning graph. Consequently a cap B < 2^(r−1) defeats both the direct table and every single-bit conditioning proposal. [Block construction and cap check](shared_value_messages.py)

### 2. Residual-function tables, in every bit order

Consider any order on all compiled path variables. Cut just after floor(r/2) first-layer hub variables have appeared. Pair each of those hubs with a distinct hub still to come. Each pair has its private intermediate site. If that site's central variable comes after the cut, select the crossing edge from the early hub to the site. Otherwise select the edge from the site to the late hub. Keep the more numerous of the two orientations. There are at least t = ceil(floor(r/2)/2) selected edges.

Between the selected earlier and later endpoints the coefficient matrix is an identity matrix. Every retained edge goes from a hub to its own private site or all go the other way, so the hub clique contributes no cross-entry to this matrix. Distinct pairs use disjoint hubs, and each private site touches only its own pair. Fix all other variables to zero, including the noncentral variables of the cubic triples. Changing the t earlier selected bits produces 2^t different vectors of linear coefficients on the later endpoints. Terms depending only on the later bits are common to every restriction, and constants from the earlier bits cannot identify different linear parts. Therefore the unrestricted original table has at least 2^t distinct residual functions at that cut.

The implementation leaves a common untouched suffix implicit and stores the other polynomials by exact coefficient sets. All assignments to the scanned coherent path bits are enumerated with positive multiplicity; the sign is represented in the residual itself. Thus the distinct functions above require distinct keys, or the budget was exceeded earlier. This proves the obstruction for **every order**, including retirement order and the alternative interaction order. With B < 2^t the coherent summary declines and the combined entry returns its original [0,1]. [Table update and order fallback](residual_summaries.py)

### 3. Separate paired-path pass

For the peeled return test, the two-layer phase has 6m independent Hessian-changing disagreement directions, 4m disjoint cubic triples in the joint coordinate representation, and normalization exponent 3m. These counts from the [path-pair proof](paired_disagreement_proof.md) hold for any simple edge set because its contributions are quadratic. Both exact splitting costs are at least 2^(4m). Even the full cubic matching gives normalized upper bound 2^(3m)(11/32)^(m/2) > 1, which clips to one. The last signed bucket contraction encounters a clique of r central hub variables. At the first elimination of a vertex from that clique its scope has at least r variables, whatever other vertices were eliminated earlier. Hence its table needs at least 2^r entries. Below both thresholds this pass also returns [0,1].

## Quantifiers and replay

Since the bit length L is O(r² log r), any fixed polynomial cap in L is eventually below all the thresholds. This disproves universal polynomial-budget coverage for this frozen dispatcher, including when augmented with the paired pass. The argument concerns its particular tables and recognizers. It gives no classical lower bound for circuit acceptance in general.

Run `OPENBLAS_NUM_THREADS=1 python combined_coverage_checks.py` from the research directory. The script verifies the projected phase on both polarities, tests the cut witness in shuffled orders, checks one-bit deletion bounds on small sizes, and exercises the public decision calls at their actual defaults. It checks the exact count against a sparse statevector on the smallest pair and against the paired solver where that solver succeeds.

| Hubs | Sites | Native gates (NO / YES) | Default decision call | Paired pass |
|---:|---:|---:|---|---|
| 2 | 3 | 80 / 81 | Both unresolved | Both exact |
| 3 | 6 | 179 / 180 | Both unresolved | Both exact |
| 4 | 10 | 317 / 318 | Both unresolved | Both exact |
| 6 | 21 | 710 / 711 | Both [0,1] | Both [0,1] |

The 710-gate probability is about 5.30232 × 10⁻¹³ and the 711-gate probability is its complement. The small-size crossover illustrates why a miss of the public entry alone does not automatically carry over when a separate method is enabled.

The subsequent [gate-derived site-count theorem](site_label_counts_proof.md) resolves this family in the public dispatcher and proves an all-size joint obstruction for the updated version.
