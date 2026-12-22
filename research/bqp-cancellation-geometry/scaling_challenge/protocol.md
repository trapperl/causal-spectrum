# Fixed scaling challenge V1

The research question is whether the same deterministic compiler can decide every promised input in this test with bounded work, including discovery. This is an experiment. Even a perfect score cannot establish worst-case polynomial complexity.

## Freeze and scoring

1. Freeze [the generator and runner](run.py) and this protocol on the research branch. Use the existing width-three moment compiler and its joint pass from [the earlier audit](../proof_audit.md). The runner verifies both solver module digests. No case-specific fallback, circuit rewriting, hand labels or reference solver is allowed in prediction.
2. Draw one 256-bit seed from the system after this commit. Publish it. Use every generated circuit once. Commit hashes of both prediction CSVs before running the references. These are self-administered held-out tests. The author knows how the inputs are built.
3. Score YES when the actual probability of one is at least 2/3 and NO when at most 1/3. Exclude the open interval between the two from the winner denominator. Report gap cases, including conditional calls there, separately. Every returned interval must contain the true probability even off promise. A definite GAP call on a promised case is wrong. Missing results, solver failures, resource limits and abstentions on promised cases fail coverage.
4. **Pass** requires correct calls on 100% of promised cases, zero invalid intervals or invalid unconditional labels, successful independent scoring of every case, and no solver or resource failures. At least one promised instance per track and size is needed to claim coverage there. Do not combine these tracks into a forecast for general circuits. No change to a scored group after viewing outcomes. Diagnose any verifier or harness fault transparently using the original predictions wherever possible.

## Resource limits and measurements

Use the unmodified Plan forward pass with width 3 and at most 1,000 expanded keys. Single-child bridges and obstruction splits are on. Try the joint pass only when the forward result leaves both promised sides possible. Its numerical proposer gets 10,000 iterations per direction. Only rationally rechecked bounds count. Queued but unexpanded questions remain unknown. Each case runs in a separate forked Linux process with 20 CPU seconds soft, 21 hard and 2 GiB address space. Record gate counts, distinct and expanded questions, splits, joint pass usage, CPU and elapsed milliseconds and process peak resident memory (KiB). Timings exclude generation, startup of the parent and reference scoring. Imported NumPy and SciPy pages count toward resident memory. The budget censors scaling, so a flat work curve with abstentions is not evidence for efficient decision.

## Cases and independent scoring

| Track | Wires | Cases per size | Verification |
| --- | --- | ---: | --- |
| Dense random | 8, 12, 16, 20 | 40 | Exact integer state vector, sparse cross-check up through 12 |
| Streaming | 50, 100, 200, 500, 1,000 | 24 | Exact reduced density, tracing wires at last use |
| Cubic phase | Same large sizes | 24 | Recover the diagonal phase from the native gates and sum its directional derivative |
| Graph control | Same large sizes | 8 | Same independent phase verifier, with no cubic terms |

Total 440 circuits. The dense track uses two random body lengths with connected readout and no answer filter. Streaming circuits pass one qubit between cells containing interference and controlled exchanges. This admits a small active register in the verifier. The phase track prepares an even cycle graph state, applies mixed diagonal signs and measures the parity after a Hadamard layer. The cubic terms are designed with complement symmetry and one remaining triple, making the all-wire readout biased. The first eight instances per size share their cycle and linear signs with simpler Clifford controls. The verifier must derive the answers from the actual gates. Validate both large-track methods against direct small state-vector calculations. Large structured cases test handling of known structure. They do not sample arbitrary large quantum circuits. No performance claim at untested sizes follows.
