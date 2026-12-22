# Deciding a parity without finding its exact probability

Research handoff · 11 December 2026 · [Two-format switching and the coupled source](switching_proof.md)

**Result.** For the promised problem, a polynomial-time search can certify some circuits by transporting a signed integer count and bounding one squared deviation. It can ignore an arbitrary initial quantum computation, even when its exact acceptance probability is encoded in the final probability. The method settles both 38/39-gate abstentions of the preceding component reader. It also has an explicit information limit. No universal decision algorithm follows.

[Implementation](parity_moment.py) · [Checks and generators](parity_moment_checks.py) · [Executed log](parity_moment_checks.log)

## 1. The decision certificate

For output probability p the two allowed cases are p ≤ 1/3 and p ≥ 2/3. A certified interval with upper endpoint strictly below 2/3 excludes YES. A lower endpoint strictly above 1/3 excludes NO. The exclusions use the promise. The intervals themselves hold without it.

Suppose the output at a cut is a known flip f XOR the parity of m distinct bits Y_i measured in the computational basis. For any choices of signs w_i in {−1,+1} let

    A = Σ_i w_i Y_i.

Here Y_i is also the projector (I−Z_i)/2. Since every sign is odd, A modulo two is the required parity for every populated label. For any integer h the predicted bit is b = f XOR (h mod 2). Pointwise, if the actual bit differs, the integer A−h has magnitude at least one. Thus

    Pr[wrong prediction] ≤ E[(A−h)²] ≤ δ.

For b=0 this gives [0,δ], and for b=1 it gives [1−δ,1]. Every δ<2/3 suffices for a promised decision. A bound of exactly 2/3 does not suffice. We can stop as soon as either exclusion is certified. The calculation permits arbitrary correlations and interference before this measurement.

## 2. Getting a uniform upper bound from part of the gates

At an earlier cut, partition the wires into those touched so far and the untouched fresh zeros. Let J append these fresh zeros to any state of the touched wires. Let V be the circuit from this cut to the parity readout. Pull back only the count B = V† A V. Define

    M = J† B J,    T = J† B² J,
    R_h = T − 2h M + h² I.

For every prefix density matrix ρ on the touched wires, the squared deviation is Tr(ρ R_h). The sum δ of the absolute real Pauli coefficients of R_h bounds its operator norm. The test is valid uniformly over ρ, including correlations with spectators. An accepted cut never needs to simulate the omitted prefix. The circuit is still scanned to identify untouched wires.

**The order of operations matters.** Merely squaring M can underestimate the error. For example, X on a fresh zero has compressed mean zero and second moment one. Group the Pauli terms of B by the fresh displacement u they produce on |0⟩. For the resulting operators B_u on the touched register, M=B_0 and T=Σ_u B_u† B_u. The program uses exact rational arithmetic and the real words X^x Z^z, including the transpose sign. A lone positive bit is a projector and has T=M.

Only two centers need testing. Write a and c for the identity coefficients of M and T. They are the first two moments on the maximally mixed touched input with fresh zeros, so c≥a². The identity coefficient of R_h is c−2ha+h² ≥ (h−a)². If the absolute coefficient sum is less than 2/3 then h is within one of a. Testing floor(a) and its successor is sufficient. Centers outside [−m,m] are impossible.

## 3. Finding the signs and accounting for rejected candidates

The solver pulls the final bit back through a trailing run of X and CX gates. It tries the largest parity encountered (first on a tie) and the fully peeled parity. A supplied parity mask can instead start the same procedure. The choice is deliberately limited. It does not cover every possible readout rewrite.

Start independent columns for the m projectors Y_i. Transport them backward through the gates using exact local Pauli rotations. Whenever a word on more than w wires occurs, impose a linear equation making its coefficient vanish in the combined observable. Eliminate a pivot column, carrying out the same elimination on its original coefficients and its image. This adapts the [earlier charge search](transported_charge_proof.md) without requiring conservation, without choosing coefficients in advance and with an integer parity requirement at the end.

Inductively the surviving columns span exactly the combinations whose backward Pauli weight has stayed ≤w at every traversed boundary. Each column keeps its own original free coordinate equal to one and the other free coordinates zero. For rank r every possible sign vector in the span therefore comes from assigning ±1 to those r coordinates and checking the remaining coordinates. A global sign reversal is redundant because it just replaces h by −h. At rank at most the configured limit d, the solver searches all 2^(r−1) assignments up to this symmetry. Above d it tries the all-positive free assignment only, then keeps propagating. A later reduction in rank can restore exhaustive search.

For fixed w there are at most Σ_{j≤w} 3^j binom(n,j) retained words per column. A primitive gate expands each word by a constant factor, and the second-moment calculation costs at most quadratically many word products. There are at most two readouts, L+1 cuts per readout and at most 2^d sign choices per cut. The witness records the cut, signs, center, cost and surviving dimension.

For bit lengths, consider the conceptual linear system obtained by transporting each original column separately, projecting to weight w after each step and recording the discarded coefficients. Orthogonal projection and conjugation are nonexpansive in normalized Hilbert-Schmidt norm. The resulting entries are bounded dyadics with O(L+1) denominator bits. The actual free-coordinate bases are ratios of minors of that system. They and their transported images have polynomial bit length. The total deterministic cost is polynomial for fixed w and d=O(log(n+L)). This is a sufficient search bound, with no general guarantee that a certificate exists.

### Using the earlier phase reduction

The [phase reader](switch_readout.py) now exposes exact small-component signed factors and arbitrary remaining diagonal factors separately. The original exact entry still declines oversized components. The new coupled_bound applies the count test to each remaining Z parity. For a factor with probability interval [l,u], its signed mean lies in [1−2u,1−2l]. Multiply sign intervals by taking the extrema of the four endpoint products, then convert back to probability. The product is justified by the disjoint components after removing the recognized phases. Large factors with X support are outside this extension.

In the earlier 38/39-gate examples the unresolved factor is a seven-wire source. Bounding it with one fair AND control still unevaluated already gives [0,1/2] and [1/2,1]. The promise implies NO and YES. Independent statevectors give 1/4 and 3/4. These examples test the component handoff. Their redundant copies do not establish asymptotic difficulty.

## 4. An all-size separation between decision and exact recovery

Fix any source circuit with output bit S and probability p_s. It may be fully coherent. Use its output only as a control. Prepare a data triple initially 110. With probability α, replace it by

    (a,b,a XOR b XOR S),

where a,b are independent fair bits. The circuit uses a fresh H or an AND of two fresh H bits for α=1/2 or 1/4 and a controlled exchange of the triple with three auxiliary wires. This operation is coherent. The orthogonal control labels are retained and the count is diagonal, so the following probability calculation is valid.

Add l complementary pairs. Each is prepared by H on the first bit, X on the second and CX from the first to the second. Mix the 3+2l data bits through a connected chain of controlled swaps. Apply selected X masks and compensate their parity and the l pair contributions in the output flip. Let f denote an optional extra complement. Each exchange preserves total count. If W counts the pre-mask data ones, choose center 2+l. On inactive labels the deviation is zero. On active labels it is the weight of the selected triple minus two.

| Source label | Active triple weights | E[(W−2−l)² given activation] | Probability of odd triple weight |
|---|---|---:|---:|
| 0 | 0 once and 2 three times | 1 | 0 |
| 1 | 1 three times and 3 once | 1 | 1 |

The compressed squared deviation at the source boundary is exactly αI. Off-diagonal entries in S vanish because the source label is preserved. The uncomplemented probability is exactly α p_s, and the complemented one is 1−α p_s. The certificate needs only α.

* At α=1/2 the two intervals are [0,1/2] and [1/2,1]. On promised inputs this decides. For some sources the constructed circuit falls in the gap.
* At α=1/4 the intervals are [0,1/4] and [3/4,1]. Every source gives a promised circuit, even if the source itself has no promise. Recovering the exact probability would recover p_s by elementary rescaling. For a source evaluating a Boolean formula on k fair bits by reversible gates, 4·2^k times the uncomplemented probability equals the number of satisfying assignments. This reduction makes no claim of an unconditional time lower bound for counting.

**Why the gate search discovers the count.** The generator uses seven successive swaps with independent fresh controls on each adjacent edge. The readout parity is accumulated in place. When it is peeled backward the largest parity contains every data wire. The X masks change signs and add a constant. Each seven-swap run conditionally interchanges its two data wires according to the parity of its seven controls. Unequal coefficients on the two wires produce a nonzero difference term containing all seven control Z operators and one data Z, of weight eight. Width seven forces equality. In reverse edge order the already processed edges preserve the surviving combinations, so every adjacent equality is enforced. A common count survives even inside each CX, CCX, CX decomposition since the two-site contribution never touches more than three wires. The connected chain leaves dimension one, recovering the masked signs up to overall reversal.

Earlier, through the three controlled exchanges, each transported bit depends on the selector and the two exchanged labels. The active third label expands to the XOR on its own initial wire, a, b and S. The selector uses at most three wires including its initialized target. Their union therefore needs at most seven wires per word. Initial Hadamards preserve weight. The complementary-pair terms have weight at most two. Thus the common count survives all the way to the source boundary. Its shift due to the X masks is an integer absorbed into the tested center, and the preceding norm calculation certifies the decision there or earlier in the search.

## 5. Where second moments lose the answer

If activation is certain, every pair of the triple's bits is uniform for either value of S. Every single and pair distribution on the measured data, including the independent complementary pairs, is identical for the two source labels. The controlled random permutations and fixed flips preserve that equality. The parity can still be certainly zero or certainly one. Thus no rule receiving only those computational single and pair marginals at this cut can decide both. In particular, the expectation of every squared affine count is identical on the two laws. A pointwise upper bound on the error from such a square must allow error one for one of the laws and therefore for both.

The limitation persists for any fixed moment degree k by masking S with k independent fair bits and appending their XOR with S. Every proper marginal of those k+1 bits is uniform, and their joint parity equals S. These are statements about the specified summaries. A gate-aware solver can instead follow the full parity or reduce to the source. The family allows arbitrary quantum acceptance to pass through intact at α=1.

## 6. Reproduction and remaining question

Run `python parity_moment_checks.py` in this directory. The script uses the standard library and repository modules. It checks the earlier misses, identical pair laws, independent exact statevectors for 48 small variants and 240 seeded random circuits, and two polarities on 12 larger wire-permuted instances. For the largest pair, 35 signed terms across 299 wires suffice to give [0,1/4] and [3/4,1] without evaluating any of the 101 source gates. At the successful cut the count has 63 Pauli terms and the compressed squared deviation has only the identity. Large-case correctness rests on the algebra above. In the random checks 186 were in the gap, 32 of the 54 promised cases were classified, and 22 were unresolved. All computed intervals contained their exact reference. The sample is a regression test, not a coverage estimate. The older 200/201-gate collective swaps remain unresolved by these new standalone bounds. Their [exact earlier-wire reduction](single_wire_induction.md) still applies.

The next question is how to choose higher-order parity tests directly from the gates when a count fails, while keeping a polynomial bound on the total tests and preserving a useful error interval after composition. The α=1 construction requires the next test to detect genuinely global information or reduce the source itself.

The inequality is a direct pointwise moment bound. Related context includes [Bertsimas and Popescu on moment inequalities](https://doi.org/10.1137/S1052623401399903). The gate search builds on the repository's existing bounded-weight elimination. No historical priority claim is made.
