# Reading the two-value key from its preparation gates

**Outcome.** For every circuit emitted by the [three-bit comparison reduction](shared_threshold_proof.md), a deterministic polynomial-time decoder recovers one source circuit and its measured wire. Determining which pre-complement key is more likely then has exactly the decision power of determining the source's promise label. The implemented decision procedure succeeds for entire classes of sources, but abstains at its default budgets on both polarities of an archived promised source.

## What can be eliminated for every input

Let p be the acceptance probability of one source copy on the zero state. The three copies act on disjoint registers. The diagonal readout of their majority therefore has the classical majority distribution even when individual copies contain interference. The key K is 0 on a majority of ones and 3 otherwise. Write q for its probability of being 0. Then

    q = 3p² − 2p³,
    q − 1/2 = (p − 1/2)(1 + 2p(1−p)).

The second factor is positive for every probability. On a promised NO source, q ≤ 7/27; on a promised YES source, q ≥ 20/27. Hence the more likely key has probability at least 20/27, including at the promise endpoints. The final comparison probability is 1/8 + 3q/4 as proved in the previous report. The three-copy majority increases the gap but preserves its sign.

The actual constructor emits 3s + 56 gates for a source with s gates. From the length and the first majority gate, locate the candidate first copy and the measured wire even when that wire was untouched. Densely relabel this copy, regenerate the entire candidate reduction, and compare every gate, every operand and the measured output with the supplied circuit. Maintain both directions of the wire-label correspondence. This verifies separation of the copies and all uses of the threshold, key and scratch. Uniform renaming of physical wires is allowed. Acceptance cannot follow from a length or pattern match alone. The implementation handles the constructor's exact schedule and normalized gate aliases. Reading labels, sorting them and verifying the two lists have polynomial bit cost.

**Equivalence.** A deterministic polynomial-time key decision algorithm for all these promised reductions would decide every promised source by constructing its reduction and asking whether its key is more likely 0. Conversely, a deterministic polynomial-time source decider would decide the key by decoding one copy and applying it. Both directions use one solver call. Universal bounded-error circuit acceptance is the relevant promise problem; an all-input deterministic classical result here would in particular imply P = BQP for languages. [Q-CIRCUIT, Definition 3.2](https://theoryofcomputing.org/articles/v014a011/v014a011.pdf) · [Hadamard and Toffoli universality](https://arxiv.org/abs/quant-ph/0301040)

## Using the existing tools

Call `shared_value_messages.decide_key(gates, output)` on the full reduced gate list. A recognized input gives unconditional intervals `zero` and `three` for the pre-complement key. For a promised source, `likelier` is 0, 3 or `None` for unresolved. Unrecognized gate lists return `None` from the entry itself. The public comparison decision entry also uses the result.

First try the project's sparse exact statevector on one densely labelled copy, with the normal source-size table cap B. This guarantees an exact answer in polynomial time on any family where the state support at every source gate is at most B, for polynomial B. In each update there are at most 2B candidate rows before cancellation. The number of weight bits grows at most linearly with source gate count, and dense labels bound the basis indices' bit length. A cap hit leads to the existing decision entry for the source. A source interval [l,u] gives [3l²−2l³, 3u²−2u³] for q by monotonicity. When that bound leaves the comparison unresolved, also run the previous decision routes on the full transformed circuit. A comparison interval [a,b] bounds q by [(8a−1)/6, (8b−1)/6]. Intersect the two. All numerical bounds hold on unpromised sources too. Only the promised-label inference may rule out the gap. Success on the source through a particular polynomial-time route transfers to key classification with polynomial decoding and interval arithmetic; no all-input completeness theorem for those routes is available.

## An archived success and a concrete miss

| Source used by the reduction | Source acceptance | True Pr(K = 0) | Key decision at default budgets |
|---|---:|---:|---|
| Archived 147-gate six-wire circuit | 47/64 | 108241/131072 | 0, exact |
| Its output complement | 17/64 | 22831/131072 | 3, exact |
| Archived linked 163-gate circuit | 21/64 | 33075/131072 | Unresolved |
| Its output complement | 43/64 | 97997/131072 | Unresolved |

The last two full circuits have 545 and 548 gates. In each, both the extracted source portfolio and the previous whole-circuit portfolio return [0,1]. Their intersection leaves both keys possible. The ground truth is independent of this abstention. The checks recompute 21/64 by exact statevector on the six-wire original and reconstruct the archived 31-wire gate list verbatim using the project's [probability-preserving encoding](universal_coverage_proof.md). The positive checks use the separate [six-wire witness](switching_frames_witness.json). The negative instances refute all-input coverage by this implementation at the stated budgets. The fixed examples imply no asymptotic lower bound on another budget or algorithm.

The remaining universal task is to determine the sign of p−1/2, at distance at least 1/6 from zero, from an arbitrary source gate list in deterministic polynomial time. Neither exact probability evaluation nor simulating three copies is required. The key readout supplies no further restriction on that arbitrary list.

Run `python reduced_key_checks.py` from this directory. It checks 44 small circuits against direct measurements of a low key bit before the comparison and against final-output statevectors, along with relabelled and malformed reductions, interval transport, promise endpoints, and the archived results above. [Decoder and interval calculation](reduced_key.py) · [Decision entry](shared_value_messages.py) · [Checks](reduced_key_checks.py)

The [prefix discard result](prefix_discard_proof.md) gives a polynomial-time error budget, an exponential obstruction to a prefix-weighted norm rule, and a reduction from arbitrary sources to a single deletion test.
