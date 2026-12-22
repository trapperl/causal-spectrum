# Interior projection certificates for hidden rotations

The dependency-based solver recovered the hidden boundary on all eight fresh 18-wire challenge circuits, even after independent gates had been shuffled. It answered all 13 promised inputs on that panel in their original order and all eight extra shuffled encodings within four seconds each. Earlier routes accounted for the ordinary control decision. On the first panel, the interior technique alone could not certify any of six promised direct controls.

## The certificate

A cut divides the circuit into a prefix A and suffix B. For a basis state z at the cut, let m be the probability that A on the input produces z. Let q be the probability that B on the pure basis input z produces output 1. These two quantities can constrain the actual output even when neither the prefix nor the suffix produces a deterministic result.

For m + q > 1 the following expression lower-bounds acceptance.

$$
L(m,q)=\left(\sqrt{mq}-\sqrt{(1-m)(1-q)}\right)^2.
$$

Set L to zero when m + q is at most one. The certified interval is [L(m,q), 1 − L(m,1−q)]. To see the lower bound, pull the output-1 projector back through B and call it P. For q > 0 the normalized vector Pz/√q lies in the output-1 subspace. It has overlap √q with z and orthogonal component of norm √(1−q). The prefix state has overlap magnitude √m with z. The reverse triangle inequality bounds its overlap with Pz/√q from below, accounting for the most destructive allowed interference. The q = 0 case follows directly. The implementation rounds the cross-term outward with integer square roots. Bounds on output 0 follow by applying the same argument to the complementary projector.

The certificate is valid for any cut and any chosen basis string. The implemented search takes z to be the input string. It proposes at most three cuts whose incident gates, traced separately on each wire, resemble the beginning of the circuit in reverse. Disjoint reorderings preserve the per-wire order but can move the available cuts in the serialized circuit. The readout solver tries the earlier exact observable plans first, then this search, then the previous fallback. Prefix-amplitude contraction can still cost exponential time. Propagating a single basis vector through the suffix is capped at 256 live strings and 100,000 units of work.

## Experiment

The [frozen protocol](cancellation_geometry_v73_protocol.md) and code freeze (source revision `530c33f285`) predate the holdout run. Inputs supplied to either solver were only gates, measurement wire and initial bit string. Every solver invocation received four seconds on the same host. All probabilities were cross-checked against an exact integer statevector outside the clock, with an additional implementation check at 10 wires. Every certificate interval was checked for containment of the exact result, on both promised and gap inputs. A trivial [0,1] timeout interval conveys no information.

The two previous development misses were also recovered directly by the new cut search, in about 1.6 and 1.4 seconds. Neither is included in the holdout. Local development checks also compared the bound against exact probabilities at random interior cuts in 160 small circuits and verified the per-wire prefix matching algorithm against a direct implementation on random words.

## Frozen round-73 scores

| Original draws | Promised | Round 72 | New serial-cut solver | Interior stage alone |
|---|---:|---:|---:|---:|
| Ordinary direct readout | 3 | 3 | 3 | 0 |
| Direct readout with sparse Hadamards | 3 | 3 | 3 | 0 |
| Perturbed reversal with no planted rotations | 8 | 8 | 7 | 7 |
| Buried rotations preserving the routed bit | 8 | 6 | 8 | 8 |
| Buried rotations capable of changing the bit | 8 | 4 | 8 | 8 |
| **Total** | **30** | **24** | **29** | **23** |

There were 40 independent draws, including ten in the promise gap. Both integrated solvers classified all ten gap cases. The new solver answered all 17 promised YES cases and 12 of 13 promised NO cases. The old solver answered 15 YES and 9 NO. Neither returned an incorrect decision. Six new decisions and one lost decision produced the net gain of five. The lost case was a plain 18-wire reversal. Its older endpoint route took 3.58 seconds; the new search exhausted the shared four-second deadline.

One 18-wire mixed example had prefix mass approximately 0.7677 and suffix acceptance q = 1/8 for that basis string. The bound gave p ≤ 0.579, enough to exclude the promised YES region beginning at 2/3. The reference probability was about 0.209. The new solver returned NO in 1.81 seconds. Round 72 timed out. This is a decision from an interior cut even though the suffix can mix the measured bit.

Each of the 16 buried draws was also represented by a shuffled order of disjoint gates, giving the same unitary and exactly the same probability in every pair. On these 16 additional encodings round 72 scored 10/16 and round 73 scored 12/16. The interior stage alone dropped from 16/16 in the supplied order to 6/16 in the shuffled order. The full round-73 solver succeeded on both representations for 12 of 16 pairs and on the original only for four pairs. Over all 56 gate lists no timed solver returned a wrong promised label. These repeated encodings are not independent draws.

## Why the direct controls matter

The integrated solvers solved all six promised direct controls through earlier routes. For the new interior method, two controls generated no candidate cut. A separate exact diagnostic enumerated the prefix probabilities at every proposed cut on the other four. At each such cut the largest basis probability was at most 1/3. Since L(m,q) ≤ m, changing the choice of a single basis string at those cuts cannot certify either promised label with this bound. Even with the probabilities available for free, two or three strings were insufficient. At the most favorable tested cut on each circuit, the minimum numbers of strings needed merely to exceed one-third of the prefix mass were 6, 6, 86 and 6. One less favorable cut required 171. Passing this mass test alone does not establish that those strings support the same readout. These are limits at selected cuts in specific instances; changing basis or using a different certificate can change them.

[Raw round-73 results](cancellation_geometry_v73_confirmation.jsonl) · [Direct-control diagnostic](cancellation_geometry_v73_controls.jsonl) · [Diagnostic code](cancellation_geometry_v73_diagnose.py) · [Serial-cut solver](cancellation_geometry_v73.py)

## Searching over gate dependencies

A printed circuit lists gates sequentially, but gates on disjoint wires can swap places. A prefix can instead be any set of gates that contains every predecessor of every gate it includes. Such a set defines a permissible place to split the computation. This allows cuts between the two stages even when their independent gates are interleaved in the printed sequence.

For each gate we compute its change in the per-wire return score. On a predecessor-closed set the changes telescope, so the total weight equals the score at that cut. We find the highest-weight closed set with a source-sink minimum cut. Positive weights connect from the source, negative weights connect to the sink, and each gate connects to its predecessors with a capacity larger than the sum of positive weights. Violating a dependency costs more than excluding every gate. The reachable part of the residual graph selects the smallest maximizing set. A deterministic topological order inside the two parts gives the same prefix and suffix for equivalent independent-gate shuffles. This invariance applies to the selected cut and its certificate. Other routes in the integrated solver and actual wall time can still depend on gate order.

This optimization chooses a cut in polynomial time for the specified score. Computing the overlap at that cut is still the expensive step. Exhaustive enumeration on 120 small random gate lists checked the objective against every allowed cut, verified equal plans after reordering and checked the resulting intervals against the reference. The independent [follow-up protocol](cancellation_geometry_v74_protocol.md) and freeze commit (source revision `f159bd7fac`) fix all 20 new draws, eight extra encodings and the four-second scoring rule in advance.

### Second frozen panel at 18 data wires

| Inputs | Promised | Serial-cut solver | Dependency-cut solver | Dependency certificate alone |
|---|---:|---:|---:|---:|
| Ordinary direct and sparse-H, original inputs | 1 | 1 | 1 | 0 |
| Plain reversals, original inputs | 4 | 4 | 4 | 1 |
| Buried rotations, original inputs | 8 | 8 | 8 | 8 |
| The same buried rotations, shuffled | 8 | 5 | 8 | 8 |

The 20 fresh draws contained 13 promised inputs (10 YES and 3 NO) and seven gap inputs. Both integrated solvers correctly classified all 20 in the original order. Of the eight equivalent shuffled encodings, the serial solver timed out on three and the dependency solver correctly answered all eight. The dependency solver made every decision in this panel under the shared deadline. The sample provides only one promised ordinary direct control, so its perfect panel score provides little evidence about unstructured inputs.

The chosen prefix and suffix were identical across the two encodings for every buried draw. A post-test comparison to the withheld construction boundary confirmed that both recovered parts matched the generating parts in all eight draws, up to reordering disjoint gates. Four suffixes could change the measured bit. The solver had no access to construction boundaries, group labels or reference probabilities during decision. These circuits intentionally contain a perturbed reversal, which is exactly the kind of repeated structure the score searches for.

![Interior certificate coverage by encoding on the two independently frozen panels](cancellation_geometry_v74_order.svg)

The next experiment suggested by the direct controls is to certify a whole subspace of strings, for example all strings satisfying one or two parity checks. A rigorous test must bound both the prefix mass in that subspace and the worst-case readout of a normalized state in it, so that interference within the group is accounted for. A first comparison should use fresh direct circuits with no planted return and a shared time budget.

[Dependency-cut solver](cancellation_geometry_v74.py) · [Follow-up raw results](cancellation_geometry_v74_confirmation.jsonl) · [Withheld boundary comparisons](cancellation_geometry_v74_boundaries.jsonl)

### Reproduction

Use Python, NumPy and SciPy. The benchmark harness supplies the wall-clock deadline; the command-line solver applies the structural work limits. The two diagnostic commands use the checked-in round-73 rows or the round-74 generator.

```sh
OPENBLAS_NUM_THREADS=1 python cancellation_geometry_v73_checks.py --selftest
OPENBLAS_NUM_THREADS=1 python cancellation_geometry_v73_checks.py
OPENBLAS_NUM_THREADS=1 python cancellation_geometry_v74_checks.py --selftest
OPENBLAS_NUM_THREADS=1 python cancellation_geometry_v74_checks.py
OPENBLAS_NUM_THREADS=1 python cancellation_geometry_v73_diagnose.py
OPENBLAS_NUM_THREADS=1 python cancellation_geometry_v73_diagnose.py --boundaries
```
