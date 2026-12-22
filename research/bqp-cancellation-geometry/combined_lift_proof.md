# Counterexamples on the probability-preserving circuit transformation

**Result.** Fix the public entry point `pauli_block_join.decide` at 3ec7306 (source revision `3ec7306496`) with all its defaults. There is a six-wire source for which both forms of the [existing transformation](coverage_reduction.py) produce promised circuits on which this entry point returns `UNRESOLVED` with interval $[0,1]$. A separate pair of sources shows that the linked transformation can even hide a decision the same solver makes exactly on the bare source.

| Source | Input to the combined solver | Wires | Gates | True acceptance probability | Returned interval |
|---|---|---:|---:|---:|---|
| Six-wire gate list | Bare source | 6 | 94 | $21/64$ | $[0,1]$ |
| Same | Ordinary transformation | 31 | 145 | $21/64$ | $[0,1]$ |
| Same | Linked transformation | 31 | 163 | $21/64$ | $[0,1]$ |
| Eight correlated triples | Bare / ordinary transformation | 24 / 49 | 63 / 114 | $1/4$ | $[1/4,1/4]$ |
| Same | Linked transformation | 49 | 132 | $1/4$ | $[0,1]$ |
| Eight triples with source output flipped | Bare / ordinary transformation | 24 / 49 | 64 / 115 | $3/4$ | $[3/4,3/4]$ |
| Same | Linked transformation | 49 | 133 | $3/4$ | $[0,1]$ |

## An explicit NO instance

The [witness](combined_lift_witness.json) specifies the six-wire source and all 163 gates of its linked transformation. Each starts at zero. Measure wire 0 on the source and wire 30 on either transformation (wire numbers start at zero). The 94 gates are the causal cone of a six-wire 100-gate sample from the project's generator with Python random seed 8. The explicit list fixes the instance independently of the generator.

Compute the 64 source amplitudes with integers, omitting the common factor of $1/\sqrt{2}$ from each H gate. An H on a pair of target-bit amplitudes replaces $(u,v)$ by $(u+v,u-v)$, and a controlled flip swaps the pair when all controls are one. The sum of squared amplitudes over odd basis labels is 2,752,512. The sum over all labels is 8,388,608, also $2^{23}$ for the 23 Hadamards. Their ratio is $21/64$, exactly $1/192$ below the NO threshold $1/3$.

Both transformations use the standard five ordinary four-wire cells and one final four-wire cell, plus a fresh measured target. On each populated ordinary-cell label the identity $ab=cd$ holds for its four bits. On each final-cell label it is $ab=(c\mathbin{\oplus}ab)d$. The encoder masks the source output with the XOR of the six $ab$ terms, copies it to the target, and applies the six equal corrections. Thus the target ends with the original source output on each populated basis label. The optional phase links are diagonal in this basis, and the remaining gates permute labels. Squared probabilities therefore agree even on a coherent source. The replay verifies both cell identities by enumerating all eight populated labels for each cell type. [Original transformation proof](universal_coverage_proof.md)

Finally, execute the default combined entry point on each complete gate list and its designated output. Each call on the six-wire example and its transformed versions terminates with interval $[0,1]$. The finite computation is reproducible below. Either transformed instance alone contradicts universal decision by this version, regardless of the running time allowed for its deterministic execution.

## How the linked transformation hides an available decision

For the second example use the [eight-triple circuit](pauli_block_join_checks.py) with two coherent binary labels. Conditional on the first label, the two Toffolis per triple either leave its $(b,t)$ register unchanged or apply the same cycle $01\to10\to11\to01$ across all eight triples. Initially the register is an equal superposition of the two strings uniform in $01$ or $10$. It shares exactly one of those strings with its cycled image. Their overlap is $1/2$, the mean sign of the measured parity, so the output probability is $1/4$. Flipping the source output gives $3/4$. The small-source exact simulator verifies both numbers independently. [Source-family derivation](pauli_block_join_proof.md)

On either linked example the compiler finds one component of 41 retained Toffoli reflections. In the reverse expansion the first five local supports contain 4, 10, 40, 160, and 640 signed Pauli terms after exact merging. The default 256-term cap is exceeded at the fifth update, before the join or sector-conditioning step. The full fallback chain still runs to completion and returns $[0,1]$.

The reachable-readout code does find the underlying source. For the 132-gate example it proves that measuring the final bit is equivalent to measuring wire 0 after gate 100. The causal cone at that cut is exactly the bare 63-gate source. For the complemented example the analogous cut is 101. The default implementation calls the block solver on the whole input and then delegates to earlier methods. Those earlier methods use their previously configured fallbacks when they recover a prefix.

We can test this explanation through an existing interface without changing the frozen entry point. Running `reachable_readout.Analysis(linked, out).decide(fallback=pauli_block_join.solve)` returns exactly $1/4$ and $3/4$, respectively. The [reachable-readout theorem](reachable_readout_proof.md) bounds the number of distinct prefix questions polynomially, so pairing that search with the fixed-budget block evaluator is polynomial as well. On both transformed versions of the six-wire witness this pairing still returns $[0,1]$. Recovering the original question suffices only if a method can answer it.

## Reproduction and scope

From the research directory run

    OPENBLAS_NUM_THREADS=1 python combined_lift_checks.py

The script reconstructs both transformations with their default cell count, compares the linked six-wire example gate for gate to the saved list, computes both source families' probabilities by exact statevector simulation, and invokes the public combined entry point without overrides. The diagnostic calls with a different fallback are labeled separately. All reported misses are completed returns. These are counterexamples to the coverage of a specified implementation. They establish no computational lower bound for deciding the circuits by other methods.

[Executable checks](combined_lift_checks.py) · [Explicit source and linked gate list](combined_lift_witness.json)
