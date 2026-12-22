# What knowing the two checks buys

## Prior result and question

Round 69 proved that a sector of mass greater than one third which forces an output suffices for a promised decision. It also observed that allowing an unrestricted projector can simply encode the original answer. Round 75 proved a one-parity obstruction at a particular cut and implemented two computational-basis checks. Round 76 supplied timed baseline misses on a deliberately guarded family. The question here is whether restricting the sector to two named physical wires, with an elementary output implication and individually trivial marginals, makes its mass generically easier to determine.

## Proposition

For polynomial-size quantum circuit prefixes, consider two specified wire values at a specified cut. Distinguishing joint mass at least 9/20 from joint mass at most 1/20 is PromiseBQP-complete. Hardness holds with both individual wires exactly fair and one fixed Toffoli after the cut. With the chosen sector the suffix always forces output one. The whole circuit also obeys the ordinary one-third/two-thirds decision promise.

## Reduction

Take an arbitrary bounded-error circuit. Amplify its decision by a constant number of independent repetitions and reversible majority, giving an output bit B with probability p of one, where p is at least 9/10 on YES and at most 1/10 on NO. Prepare two fresh independent fair qubits U and W with Hadamards. On the output wire compute V = B XOR U by CNOT. Declare the cut here. The final gate is Toffoli(U,W;V), and the measured wire is V. Bit equations describe computational-basis labels; the CNOT and Toffoli permute those labels, so all probability identities hold even if B is entangled with workspace. No intermediate measurement is required.

U and V are individually uniform. When U=0, V equals B, giving

    Pr(U=0, V=1) = p/2
    Pr(U=0, V=0) = (1-p)/2.

The first sector forces one and the second forces zero, because the final Toffoli is inactive. The first mass is at least 9/20 or at most 1/20. The winning sector on either promised input has mass strictly greater than one third. The specified two-wire mass test therefore recovers the source decision. Amplification and the extra gates take polynomial time to describe. Membership follows by executing the prefix, measuring both wires and estimating the joint event against a constant-gap threshold with bounded error.

It remains to check the *full circuit's* promise, since a one-sided certificate alone does not guarantee that a circuit is promised. The measured bit is B XOR [U AND (1−W)]. Its flip relative to B has probability 1/4 independently of B. Its acceptance probability is therefore 1/4 + p/2, at least 7/10 or at most 3/10.

The full-space suffix rule V XOR (U AND W) is balanced and nonlinear. Constancy on half of any nonzero parity partition would force the whole function to equal that parity or its complement, as in Round 75. Thus a single parity at this cut cannot force an output by the worst-case sector-range criterion. The parity U XOR V *does* encode B; evaluating its bias is precisely the hard prefix task. This distinction matters when comparing possible uses of a parity.

## Consequence for the proof strategy

The implication of the sector, its location and the choice of wires are all explicit. A general deterministic polynomial-time method even for the promised coarse mass test would yield a deterministic polynomial-time decision algorithm for arbitrary promised quantum circuits. This is a reduction, not a lower bound against all classical algorithms. It sharpens Round 69's unrestricted-projector observation for a two-wire rule with fair marginals. The reduction uses ordinary amplification and reversible masking; no literature-priority claim is intended.

A positive proof using these ideas must explain how to bound the required correlations from the input gates within a total polynomial cost, or give a different uniformly sufficient decision argument. The existence of a short rule alone supplies neither step.

[Round 47, joint parities for cubic phase simplification](README.md#round-47--finding-parities-that-only-work-together) · [Round 59, restricted running-time theorem](cancellation_geometry_v59_proof.md) · [Round 69, forced sectors](cancellation_geometry_v69_proof.md) · [Round 75, fixed-cut obstruction](cancellation_geometry_v75_results.md) · [Round 76, engineered timing comparison](cancellation_geometry_v76_results.md) · [Watrous, Quantum Computational Complexity, classical error reduction](https://arxiv.org/abs/0804.3401)
