# Two parity conditions add four decisions on a constructed circuit family

The unchanged Round 75 solver decided five of five constructed direct circuits under the project's four-second deadline. Round 74 decided one. Both YES and NO are represented among the four additional decisions. The one-check search returned unresolved on all five. This is an existence test using an engineered output rule. Coverage on independently generated circuits without that rule remains open.

## Head-to-head results

| Wires | Seed | Exact acceptance | Round 74 | Round 75 | Round 75 seconds |
|---:|---:|---:|---|---|---:|
| 18 | 76001 | 1409/2048 | YES | YES | 0.0408 |
| 22 | 76001 | 360311/524288 | Timeout | YES | 0.0263 |
| 24 | 76001 | 22527/32768 | Timeout | YES | 0.0278 |
| 22 | 76002 | 180251/262144 | Timeout | YES | 0.0346 |
| 22 | 76003 | 10249/32768 | Unresolved | NO | 0.0313 |

The last circuit complements the final output. Its baseline returned [0,1] in 3.8677 seconds. The three timeouts used the full four-second deadline. Timing depends on the host. The three sizes with seed 76001 were exploratory. Two further seeds used the same construction. The five circuits do not constitute an unstructured holdout or five independent tests of different mechanisms.

## Why two bits suffice

Prepare four independent fair bits. Let u be the AND of the first pair, and v be one minus the AND of the second pair. Then Pr(u=0)=Pr(v=1)=3/4. A separate register undergoes a random quantum circuit and a reversible linear mixing layer. Its selected output bit w controls the last Toffoli together with u. The output is v XOR (u AND w), optionally complemented. No reversal is planted.

The joint event u=0 and v=1 has mass 9/16 and guarantees output 1 before the optional complement. The joint event u=0 and v=0 has mass 3/16 and guarantees output 0. Both guard bits are preserved by the suffix and the output projector commutes with their checks, so these sector masses give valid bounds even with coherence. Round 75 obtained [9/16,13/16] or, after the flip, [3/16,7/16]. Each interval rules out one promised answer. The cut, parity masks and moments were discovered by the archived code from the gates, initial bit string and measured wire.

A separate exact calculation uses r, the probability of w=1 on the independent register. The flip probability u AND w is r/4, independent of v. Before the optional complement the acceptance probability is 3/4 − r/8. The experiment computed r using the integer statevector and used this formula to verify every result. On all four 18- and 22-wire gate lists it also checked the complete circuit by integer statevector. On the 24-wire circuit the exact reference used the 18-wire independent register and the formula. This distinction matters because the timed solver never receives the factorization or the reference value.

## Connection to the previous checkpoint

A replay of the original 20-wire example reproduced gate 73, 4,096 equally populated strings, 1,536 selected strings, the interval [3/8,7/8] and exact probability 3/4. A second replay selected every promised gate list missed by the then-current candidate on the Round 72 and Round 73 confirmation panels, including reordered encodings. Round 74 subsequently decided all seven in the initial replay. Standalone Round 75 parity decided none. Six exhausted the 96-term backward expansion before reaching an eligible cut, and the seventh had candidates whose bounds stayed inconclusive.

The new construction separates an inexpensive joint guard from a more costly readout contribution. Its repeated register structure and long linear layer help expose the checks. A natural next test is to freeze an unstructured direct-circuit generator and a common deadline, retain all draws and compare both solvers on every promised circuit, including any baseline abstentions. The evidence here gives no polynomial bound for finding suitable checks on arbitrary circuits.

## Reproduce

The source solver revision is aa1f214bba088316c3424ec2838f2ade0293108f. Runs used Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0. From this research directory run

```sh
OPENBLAS_NUM_THREADS=1 python cancellation_geometry_v76_checks.py
OPENBLAS_NUM_THREADS=1 python cancellation_geometry_v76_checks.py --replay
```

[Experiment code](cancellation_geometry_v76_checks.py) · [Constructed cases and timings](cancellation_geometry_v76_guarded.jsonl) · [Archive replay and failure reasons](cancellation_geometry_v76_archive.jsonl) · [Round 75 checkpoint](cancellation_geometry_v75_results.md)
