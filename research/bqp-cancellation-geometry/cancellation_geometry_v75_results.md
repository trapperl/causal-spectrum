# Two parity checks on direct circuits

Two conditions selected enough probability to certify a 20-wire circuit with no planted reversal. At the selected cut, no single parity of any subset of the 20 wires could force an output value. The result concerns certificates based on sector masses and worst-case output ranges at that cut. The existing solver already decided the circuit through a different route.

## The 20-wire certificate

At gate 73, the prefix populated 4,096 basis strings uniformly. Write u, v and w for bits on wires 1, 2 and 3 (numbered from zero). The remaining circuit's measured bit has the following Boolean rule at that cut.

$$
f(u,v,w)=v\mathbin{\oplus}\bigl(u\mathbin{\land}(1-w)\bigr).
$$

Thus u = 0 and v = 1 guarantees output 1, regardless of the other 18 bits. This sector contains 262,144 possible strings, of which 1,536 actually occur. Their combined probability is 3/8. Under the decision promise, this rules out NO, whose acceptance probability can be at most 1/3. The solver certified YES with interval [3/8,7/8]. Independent exact evaluation gave 3/4. An enumeration of individual strings would need at least 1,366 even to cross the one-third mass threshold at this cut.

![Two bit conditions group the populated strings by their output guarantees](cancellation_geometry_v75_sectors.svg)

**Why a single parity cannot do this here.** The function f is balanced: flipping v flips its output. It is nonlinear because it contains the product of u and w. If a balanced Boolean function is constant on either half of a single nonzero parity partition, balance forces the opposite value on the other half. The whole function would then be that parity or its complement. This contradicts nonlinearity. The argument covers checks on any subset of all 20 wires. Both halves of every one-check partition therefore have exact output range [0,1]. Their masses alone cannot give a decision by the tested worst-case sector method. The diagnostic independently verified all seven nonzero local masks and the exact prefix occupancy. The conclusion does not concern single checks in another basis, at a different cut, or other uses of correlations.

## What replicated

| Prespecified score | One check alone | Up to two checks alone | Previous full solver | Full solver with parity stage |
|---|---:|---:|---:|---:|
| All promised inputs on first panel | 2/17 | 4/17 | 17/17 | 17/17 |
| Fractional promised inputs on fresh replication | 0/16 | 3/16 | 16/16 | 16/16 |

All timed calls used a four-second deadline and all returned intervals contained the independent reference probability. Neither full solver made a wrong promised decision. The parity stage added five decisions relative to the one-check ablation across the two scored sets and no additional decisions relative to the previous full solver.

The first panel contained 54 unfiltered direct circuits on 10, 16 and 20 wires. Of the 17 promised inputs, 15 had probability exactly zero or one. The standalone parity route answered three YES and one NO. Two decisions used a single multiwire parity and two required the second stage of the bounded search. On 11 of its 13 abstentions, the measured Z observable was unchanged up to sign throughout the interior search window. The protocol excludes these cases from the new route to avoid counting a restatement of the final measurement as a parity discovery. The remaining two had candidates but the certificates were inconclusive. The previous full solver identified 36/37 gap inputs, and the integrated solver identified 33/37. Three of the latter calls made a one-sided promise decision on a gap input; one remained unresolved. One-sided intervals are usable when the promise holds.

Because only two first-panel inputs had fractional promised probabilities, we froze a new generator and stopping rule before looking at its seeds. With the **solver unchanged**, the replication ran 121 circuits to obtain the first 16 fractional promised draws. The generator used a small initial superposition, random Hadamards and reversible gates, and sampled the measurement from recently targeted wires. The previous full solver and the integrated solver both answered all nine NO and seven YES decisions. The standalone two-check route certified three cases (probabilities 11/16, 3/4 and 1/4); all three were at 10 wires. It solved 3/7 at 10 wires, 0/4 at 14 and 0/5 at 18. Two of the successful check pairs included a parity involving multiple wires. Finite-sample coverage and width scaling remain separate questions.

For completeness the replication also included two deterministic promised inputs and 103 gap inputs. The previous solver identified all 103 gap inputs. The integrated solver identified 102 and made one one-sided promise decision on a gap input. The rules and all visited draws are linked below. On the six previous direct controls, a separate development replay of the final parity code certified two YES decisions. These do not enter either fresh score.

## How the certificate works

At up to three candidate cuts in the middle half of the gate list, pull the output Z measurement backwards as an exact signed Pauli expansion. The candidate checks are binary masks drawn from that expansion. For two independent masks a and b the four prefix sector masses are computed from only three expectations, those of Z_a, Z_b and Z_(a XOR b), using the four-term Walsh formula. Each expectation is evaluated by the existing bounded Pauli prefix routine. No basis strings are enumerated by the candidate.

For each sector, use the project's signed Pauli quotient to compress the suffix observable to that sector. Terms carrying a state out of the sector vanish under compression. Merge equivalent terms and bound the norm of the remaining nonidentity part by the sum of its absolute coefficients. The resulting output-probability interval holds for every unit vector in the sector, including coherent superpositions. If the suffix observable commutes with all checks, the mass-weighted sum of sector intervals is valid. Otherwise use the earlier projection-angle bound separately for each sector. The solver intersects valid intervals and stops as soon as the opposite promised value is excluded. Budgets are 96 suffix terms, four candidate masks per cut, 24 cached prefix moments, and 384 live Pauli terms per prefix evaluation. Earlier methods provide the fallback. Test code compared the compressed intervals with independently computed eigenvalues in 600 small sectors and checked full-circuit probabilities from a separate implementation on 100 random circuits.

The two-check obstruction and the fresh coverage are different findings. The former explains why two conditions can outperform one on a particular cut. The latter shows modest coverage with no new end-to-end wins on either scored panel. The selected group in the 20-wire example is compact; obtaining reliable prefix moments on arbitrary circuits remains a complexity bottleneck.

First freeze (source revision `df9952c33e`) · Replication freeze (source revision `4f23e1c1e6`) · [First protocol](cancellation_geometry_v75_protocol.md) · [Replication protocol](cancellation_geometry_v75_replication.md)

[Solver](cancellation_geometry_v75.py) · [First-panel rows](cancellation_geometry_v75_confirmation.jsonl) · [All replication draws](cancellation_geometry_v75_replication.jsonl) · [Diagnostic rows](cancellation_geometry_v75_diagnosis.jsonl)

Run from the research directory with NumPy and SciPy installed. The benchmark supplies the wall-clock limit.

```sh
OPENBLAS_NUM_THREADS=1 python cancellation_geometry_v75_checks.py --selftest
OPENBLAS_NUM_THREADS=1 python cancellation_geometry_v75_checks.py
OPENBLAS_NUM_THREADS=1 python cancellation_geometry_v75_replication.py
OPENBLAS_NUM_THREADS=1 python cancellation_geometry_v75_diagnose.py
```
