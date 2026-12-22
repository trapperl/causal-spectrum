# Five final outcomes certify the six-wire counterexample

The [preceding counterexample](combined_lift_proof.md) has acceptance probability $21/64$. The project already had an exact statevector calculation of that value. Its combined promise solver nevertheless returned $[0,1]$ on the source and on the ordinary and linked transformations. Here we derive a decision from five outcome probabilities, give a polynomial-time rule that finds them, and compose it with the existing prefix reductions. Two infinite families show when this rule succeeds and when it necessarily runs out of mass.

## A short NO certificate for the saved gate list

Take the [94-gate source](combined_lift_witness.json) on the all-zero input. Wire 0 is the low bit in the final string label. Propagate the input forward to the cut after gate 45. There are at most 32 populated strings up to this cut. For each final label below, propagate that basis vector backward from gate 94 to the same cut. Each reverse sweep also fits in 32 strings. Compute the dot product of the two signed integer vectors at the cut, with the common $1/\sqrt{2}$ factor omitted at each Hadamard. The amplitude denominator is $\sqrt{2^{23}}$ because the circuit has 23 Hadamards.

| Final label | Sum of positive dot-product terms | Absolute sum of negative terms | Amplitude numerator | Exact probability |
|---:|---:|---:|---:|---:|
| 8 | 0 | 1,024 | $-1,024$ | $64/512$ |
| 4 | 896 | 0 | $896$ | $49/512$ |
| 12 | 768 | 128 | $640$ | $25/512$ |
| 22 | 896 | 256 | $640$ | $25/512$ |
| 32 | 128 | 768 | $-640$ | $25/512$ |

For example, the positive and negative contributions for label 32 give $128-768=-640$. Signs interfere within a string. Across distinct measured strings the squared amplitudes add. All five labels have wire 0 equal to zero. They contribute $188/512=47/128>1/3$ to rejection. Consequently acceptance is at most $81/128<2/3$. The promise rules out YES, proving NO without computing the remaining probabilities.

## Finding and verifying the strings

Use a positive integer support cap $K$ and the project's existing backward causal cone. Work in its compact wire coordinates. Let $F$ be the prefix ket at the latest cut before its exact sparse forward propagation would first exceed $K$ nonzero entries. If it fits to the end, return the exact probability. The computation combines identical strings with signs and drops zeros after every gate.

Otherwise continue a *separate* trial ket from $F$. When a gate produces too many entries, retain the $K$ largest absolute integer coefficients, breaking ties by the binary label. Use its final labels as candidates, plus the zero string and the string with just the measured bit set. This gives at most $K+2$ candidates. Truncation can erase genuine outcomes or give a poor ranking. None of its amplitude estimates enters the certificate.

For each distinct candidate $z$, start an exact reverse propagation at $|z\rangle$. All gates in this alphabet are self-inverse. Skip a candidate if the inverse suffix would exceed $K$ entries, including after any intermediate gate. For a completed reverse vector $B_z$, compute the signed integer $s_z=B_z^T F$. If $h$ is the number of Hadamards in the cone, the true probability of this string in the cone circuit is $s_z^2/2^h$, since the removed normalization factors of the two sweeps multiply to $2^{-h/2}$. The cone preserves the measured marginal; the individual row probabilities refer to this reduced circuit. In the saved six-wire source the cone is the supplied gate list.

Let $m_0$ and $m_1$ be the sums of the verified probabilities with output zero and one respectively. Orthogonality of the candidate strings gives the certified interval
$$
m_1 \leq p \leq 1-m_0 .
$$
For promised instances, a verified mass strictly greater than $1/3$ on either side suffices for decision. This argument allows an arbitrarily inaccurate trial ket. Soundness comes entirely from the two exact propagations and from counting each completed row once. Computing selected output amplitudes is an established simulation task. The project-specific construction here is the choice of cut and candidates, the resulting partial-mass certificate and its use at recovered prefixes. [Selected-amplitude simulation interface](https://quantumai.google/reference/python/cirq/SimulatesAmplitudes)

**Time bound.** Let $L$ be the number of gates and $n$ the number of active wires. One H emits at most two terms per active entry, so testing for overflow costs a bounded $O(K)$ contributions and at most $2K$ temporary entries. The trial sorts at most $2K$ entries per step. At most $K+2$ reverse sweeps cost $O(L(K+2)K)$ term updates in total. Labels have $n$ bits. Each forward or reverse sweep uses signed integers of $O(L+1)$ bits, since a Hadamard at most doubles the sum of absolute coefficients and all other gates permute them. Products, sums, comparisons, indexing and sorting have polynomial bit cost, including a conservative polynomial cost for dictionary lookups. This is a uniform deterministic polynomial-time interval algorithm for any fixed or polynomially bounded $K$. A decision is guaranteed whenever the generated and completed candidates contain the requisite mass, or the exact prefix finishes on a promised circuit.

## Combining the previously separate calculations

At $K=32$ all 32 candidates complete on the source. Their rejecting mass is $313/512$ and their accepting mass is $41/256$. The interval $[41/256,199/512]$ contains the independently verified $21/64$. Flipping the measured bit yields YES with interval $[313/512,215/256]$.

On the 145- and 163-gate transformations the direct row calculation completes no candidate. The existing [reachable-readout algorithm](reachable_readout_proof.md) can recover an equivalent prefix question. The new entry point applies the row calculation and the [block evaluator](pauli_block_join_proof.md) to those prefix questions, with the earlier combined solver available on an unresolved original problem. It recovers the source interval on **both** transformations and the complemented interval on their output-flipped-source counterparts. On the separate linked 132- and 133-gate correlated-triple examples the prefix block evaluator returns the exact $1/4$ and $3/4$. No embedding parameters or known source boundary are given to the entry point.

The prefix search memoizes states indexed by cut, wire and polarity, with at most $2n(L+1)$ distinct questions. Each uses bounded polynomial-time interval algorithms. The fixed-budget wiring therefore preserves the earlier polynomial-time guarantee, including searches that end unresolved. The previous entry point stays available for replaying its original counterexamples.

## A constant-budget decision with exponentially many populated strings

Take $m\geq1$ pairs $(x_j,y_j)$, a common control $c$, and the measured output $t$, all initially zero. Apply H to $c$. For each pair apply H on $x_j$, Toffoli$(c,x_j;y_j)$, and H on $x_j$ again. Finish with Toffoli$(c,x_j;t)$ for each pair. All pairs belong to the measured causal cone.

When $c=0$ the pair gates cancel, every pair returns to zero, and the output stays zero. This branch produces the single all-zero final string with probability $1/2$. When $c=1$ each pair first becomes a Bell pair and the final H gives four equally likely computational labels. The $m$ pairs are independent conditional on that control. The output copies the parity of their $x_j$ bits, which is fair. There are therefore $4^m+1$ populated final strings and the overall output probability is $1/4$. Flipping $t$ yields $3/4$.

With $K=4$ the exact prefix cuts after the third gate, just before the first pair's last H would create five nonzero strings. For the all-zero candidate the reverse classical suffix preserves $c=0$. The two Hadamards for each complete pair cancel in that branch, and the backwards ket has at most two entries at any intermediate gate. The incomplete first pair also fits. Thus its half-mass is verified for every $m$, independently of trial quality. The complemented construction uses the other always-included candidate. This gives an infinite promised family with an exact polynomial-time decision even as complete forward state enumeration grows exponentially. At $m=64$ the gate list has 130 wires and 257 gates before the optional output flip.

## A limit of certifying individual strings

Prepare $n\geq2$ independent plus states. Compute the parity of the first $n-1$ bits into the first of them by CNOTs, and write its AND with the last fair bit into a fresh zero target using a Toffoli. The first $n$ output bits still uniformly enumerate $2^n$ distinct strings because the parity update is reversible. The target is one on exactly one quarter of them. All wires occur in the target cone. Each complete string therefore has probability exactly $2^{-n}$.

Once $2^n>K$, the exact sparse prefix exceeds the cap. Even if every candidate's reverse sweep finishes, the whole verified mass is at most $(K+2)2^{-n}$. For polynomial $K$ and sufficiently large $n$ this is below $1/3$. No choice of polynomially many individual strings can certify either side by summing their probabilities on this family. This lower bound applies to the specified row-mass rule. The output is easy to determine from the joint parity and the final bit. A proof toward wider coverage must be able to aggregate many strings in such cases.

## Reproduction

Run in the research directory:

    OPENBLAS_NUM_THREADS=1 python outcome_overlap_checks.py
    OPENBLAS_NUM_THREADS=1 python combined_lift_checks.py

The first script checks 180 seeded circuits against exact independent simulation, 225 signed row numerators against dense integer arithmetic, the explicit five-row certificate, both forms of the lift on both promise labels, the correlated-triple fallback, and both infinite-family constructions at finite sizes. The second replays the preceding solver and its documented misses. [Solver](outcome_overlap.py) · [Checks and circuit generators](outcome_overlap_checks.py)
