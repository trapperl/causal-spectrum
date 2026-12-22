# Choosing shared wires before summing private paths

**Result.** The public decision entry now certifies both polarities of the entire linked-triple family from the [preceding coverage result](site_label_counts_proof.md). It chooses the shared wires from the compiled gate interactions. Neither a partition nor a list of sites is supplied. The number of visible assignments can be exponential. The algorithm sometimes computes their signed sum exactly and sometimes encloses it tightly enough to decide the promise. Both discovery and each attempted evaluation fit a fixed polynomial at the default budget. A connected periodic-grid family below still defeats the updated entry and the separate paired-path pass for every fixed polynomial cap.

## Rule and complexity

Use the previous zero-input, H/X/CX/CCX, single-output setting. The [path compiler](paired_disagreements.py) peels a verified terminal test and its possible complement. This new rule requires no free traced endpoints. Its underlying event then has probability S²/2^h, where h is the lowered Hadamard count and S is the signed sum of (−1)^F over N binary history variables. F has degree at most three. The compiler retains the physical wire owning each history bit. Unlike the [site-label rule](site_label_counts.py), the new rule may expose a wire before grouping the variables in cubic terms.

Build a graph on the physical wires carrying history bits. Two wires are neighbors if some surviving monomial uses bits from both. For each distinct degree threshold keep the bits of all higher-degree wires visible. Include the two extreme choices. This inspects at most one more cut than the number of wires. It is a sufficient search procedure with an explicit cost, without an optimization oracle.

For a proposed visible set Y, connect private bits that occur together in a monomial. A private component C touches a visible boundary D_C. Separate out the purely visible phase F_Y. With binary visible assignment y, compute the integer table

    W_C(y restricted to D_C) = sum over x_C of (−1)^F_C(x_C,y).

Every term with private bits belongs to exactly one such component. The normalized calculation therefore uses

    S = sum_y (−1)^F_Y(y) product_C W_C(y restricted to D_C).

Two ways to price a private component are implemented. If every local term has at most two private bits, each boundary assignment leaves a quadratic Boolean phase, evaluated using the existing exact [quadratic Gauss sum](cancellation_geometry_v16.py). This permits arbitrarily large private components. Otherwise enumerate the private and boundary assignments together. With cap B, the respective limits are 2^|D_C| ≤ B and 2^(|C|+|D_C|) ≤ B. A failed cap check ends this cut without expanding its table.

First connect visible bits using the scopes of the W tables and the terms of F_Y. If each connected component has at most B assignments, sum it exactly and multiply the independent signed integers. If this attempt is too wide, drop the purely visible sign and compute the following absolute upper bound for |S|:

    A = sum_y product_C |W_C(y restricted to D_C)|.

Here the visible graph uses only the boundary scopes. The algorithm sums each connected component exactly if it has at most B assignments. Overlapping boundaries within a component use the *same* assignment; treating them as independent would give an unjustified product. Isolated bits and signed scalar factors are accounted for. The resulting event interval is [0,min(1,A²/2^h)], oriented at the end for the optional complement. The absolute value is taken after cancelling the private paths.

**Sufficient-condition theorem.** Suppose some inspected cut satisfies the private cap tests and either its signed visible groups fit the cap, or its absolute groups fit and the resulting interval certifies the promise. Then the combined entry decides that input. An earlier decisive certificate may finish first. The new search costs poly(L,B) deterministic bit operations, including failed cuts, where L is the bit length of the gate list. There are O(L) cuts and O(L) groups per cut, each with at most B priced rows or joint local assignments. Each restriction, sign evaluation, quadratic sum, product and connectivity test is polynomial in L. Local entries and their products count signed assignments on disjoint sets of private bits, and visible enumeration adds at most N further bits to an accumulator's bit length. All normalizations are powers of two with polynomial bit length. The public cap is (gate count + 1)² by default and uses the caller's explicit positive budget when supplied. This proof bounds the new search; it does not provide a cost or coverage guarantee for arbitrary additional fallbacks.

## Closing the previous joint miss

At each of m sites the two-layer phase has one cubic a_i b_i c_i per layer. The old hard family adds a graph of quadratic interactions on the a wires and overlapping hub-only cubics. Every b and c wire has exactly two distinct neighboring wires. Each a wire here has at least one further neighbor. The cut after degree two therefore exposes exactly the central wires. The four private history bits at each site interact with just its two central history bits. In central-label order 00,01,10,11 their conditional signed weights have absolute values 4,4,4,8 (the central Hadamard sign can reside in F_Y). They yield total absolute weight 20 per site. The boundary scopes are disjoint, so A=20^m with no enumeration of the 4^m joint central labels. From h=9m one obtains p ≤ (25/32)^m.

This proof permits arbitrary additional quadratic or cubic phases confined to the central wires in either layer, including differing phases in the two layers, provided the gate-derived cut still identifies the same private groups and the phase histories and normalization have the stated form. No exchangeability of the central sites is needed. At six hubs (21 sites) the public calls on 734 and 735 gates certify p ≤ 0.005606 and p ≥ 0.994394 respectively. The old [site discovery](site_label_counts_proof.md) still rejects their oversized cubic component; the new bound applies in the normal decision entry.

## Where the search fails even on connected, bounded-degree inputs

Index m=s² sites by an s by s square grid with periodic boundaries, s ≥ 6. Put a,b,c wires at each site. Use the same two-layer zero-return circuit, with phase

    f = sum_v a_v b_v c_v + sum_{neighbor pairs vw} (a_v a_w + b_v b_w + c_v c_w).

Optionally complement the return test. These are native circuits from the existing phase-return generator. Every wire has two neighbors at its own site and four in its grid. Its compiled wire degree is six, so the only tested cuts are all-visible and all-private. In fact, translations and global permutations of a,b,c act transitively on this interaction graph. Any selector required to return an automorphism-invariant subset of these wires also has just these two choices. Gate order, a choice of origin or a change of variables can break this restriction.

The fully private component contains 6m bits and true cubic terms. The signed all-visible problem also has a connected 6m-bit component. Both exceed every fixed polynomial cap for large s. The all-visible absolute sum is 2^(6m); after squaring and dividing by 2^(9m) its bound clips to one. The earlier site-count rule also declines: each six-bit site's six history bits are all external and the rule accepts at most two. These are structural statements about the two searches.

### The promise from the gates

Each individual a output before the AND is exactly fair. Here is a direct proof, including the effect of the two interfering phase layers. Conjugating Z on a_v backwards across the last H and diagonal phase produces X on a_v and the diagonal sign of the derivative of f in that direction. That derivative is b_v c_v plus the parity of the four neighboring a bits. Expand the sign of b_v c_v into four parity characters with coefficients +1/2,+1/2,+1/2,−1/2. Each resulting term has Z on the support t consisting of the four neighboring a bits and an optional subset of b_v,c_v. This support excludes a_v. Conjugating through the middle H layer, taking the earlier diagonal phase into account and averaging over the initial plus state gives, for this term, the uniform sign mean of

    f(x+t) + f(x) + x_{a_v}.

Choose w two steps east of v. Among the shifted a neighbors, exactly the one a step east is adjacent to w. No wire at w is shifted. Therefore x at a_w occurs precisely as a lone linear term in this phase. Summing its two values cancels exactly, for each of the four characters. This proves the one-bit fairness claim.

Two a outputs at grid distance greater than four are independent. In one diagonal layer conjugation adds at most the neighbors of the incoming X support, because all the diagonal gates commute and the new factors are diagonal. The two phase layers give each pulled-back one-bit projector support within distance two. Choose two sites separated by more than four, possible for every s ≥ 6. Their projectors pull back to disjoint supports, so their expectations factor on the product input. Return to zero requires both fair bits to be zero. Thus p ≤ 1/4 and the complementary probability is at least 3/4.

### Earlier enabled methods on the same grid

The [dispatcher audit](combined_coverage_proof.md) applies to the unchanged initial H layers, internal interfering phases and final fresh-target AND chain. The trace, key, threshold, fair-seed, live-marginal and Fourier-bank readers reject for the same gate-layout reasons. The first-layer projection of the general compiled decision polynomial is f: each cubic or neighbor phase uses the first path bits exactly once and subsequent Hadamard links reach later variables. The following arguments verify the two general fallbacks and the separate paired pass for the new interaction graph.

* **Shared-value tables.** The first-layer a grid is biconnected and belongs to one block. Each of its sites has a private triangle a,b,c. If the triangle is in a different block, its a is a boundary pin. If it lies in the same block it needs a pin in the triangle, either on a boundary vertex or in the interior cubic cover. This gives m disjoint pin requirements. After deleting any one variable choose a square subgrid of side floor(s/2) whose rows avoid the affected site, or any such subgrid if the variable is elsewhere. It is biconnected and has the same disjoint triangles. Thus every one-bit conditioning still needs exponentially many table entries.
* **Residual functions.** In any variable order cut after half (rounded down) of the first-layer a grid. There are Ω(s) crossing grid edges. If at least s/4 rows contain both sides, count one edge in each. Otherwise there must be both a fully early row and a fully late row, since the cut has about half the sites on either side; then every column crosses. A greedy induced matching keeps Ω(s) edges: taking an edge excludes only crossing edges incident to its endpoints or their neighbors, a constant at degree four. Set every other variable to zero. The crossing linear coefficients on the later endpoints distinguish 2^Ω(s) earlier assignments. Terms on just one side cannot merge these residual functions. This holds in both orders the implementation tries.
* **Separate paired-path pass.** Each private cubic still isolates its three directions through its three pairs. The paired profile rank is 6m, the four copies contain 4m disjoint triples, and the normalized bias bound still clips to one as in the [two-layer proof](paired_disagreement_proof.md). Its exact bucket contractor has width at least s. For any elimination order follow the first complete elimination of a grid cross (one full row plus one full column), and let v be the last vertex of that cross. Just before eliminating v, its filled neighborhood including v hits every cross: every other cross intersects this first one, still has a live vertex, and is connected. Follow the first cross from v to an intersection and then the other cross to the first live vertex; the intermediate vertices are eliminated, giving a filled edge if the live vertex is not v. A set of fewer than s vertices misses a row and a column and hence their cross. The first-layer a grid is a subgraph, so additional variables cannot remove this width requirement.

The native gate count grows linearly in m and its bit length is O(m log m). Even the 2^Ω(s) bound grows faster than every fixed polynomial in that length. Consequently the updated public decision call and the optional paired pass both return [0,1] on both polarities at sufficiently large s for any fixed polynomial caps. This is compatible with the short promise proof above. In particular it does not exclude a solver that derives and combines local output marginals directly.

## Reproduction

Run `OPENBLAS_NUM_THREADS=1 python visible_wire_sums_checks.py`. Add `--portfolio` for the full periodic-grid replay. The checks compare conditional signed sums and absolute envelopes against exhaustive enumeration, compare gate intervals and the one-bit marginal calculation with independent small statevectors, exercise a large conditionally quadratic private component, and verify compiled grid projections and linked-triple certificates. [Decision rule](visible_wire_sums.py) · [Checks and circuit generator](visible_wire_sums_checks.py)

The subsequent [output-pattern proof](output_pattern_evidence_proof.md) resolves these grids by reading the required output bits and gives a three-phase obstruction for the updated dispatcher.
