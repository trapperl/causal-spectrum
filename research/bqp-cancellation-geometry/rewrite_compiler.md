# Compiling across a Hadamard without resetting the wires

[First compiler](function_compiler.md) · [Combined entry point](rewrite_compiler.py) · [Checks](rewrite_compiler_checks.py) · [Run log](rewrite_compiler_checks.log)

**Follow-up.** [Predicting expensive diagrams](predictive_compiler.md) gives a rank warning from the gates and an exact alternative that works even when every variable order is expensive for one wire.

**Result.** The first compiler answered 84 of 500 small private-mask circuits. The combined compiler recovers all 416 others exactly. Of those, 60 are YES, 58 are NO and 298 are inside the promise gap. All 500 probabilities match direct simulation. The new pass removes the requirement to undo classical calculations before a Hadamard. It uses a different representation from the nested transfer matrices.

The more informative test is a growing family of nonlinear circuits. The compiler chooses an order for commuting gates from their next uses. On this family the original order costs exponentially many diagram nodes and the chosen order costs polynomially many. This is a family-specific guarantee. There is no general polynomial bound on the diagrams.

## 1. What the compiler declares

Run from this directory with standard Python.

```python
from rewrite_compiler import solve

# Compute a control, mix the affected wire and read it out.
gates = [('H', 0), ('CX', 0, 1), ('H', 1)]
result = solve(gates, output=1)
print(result['label'], result.get('probability'), result.get('reason'))
```

The combined entry point first tries the nested compiler. An unsupported structure or limit there triggers the new path compiler. Its separate entry point is `compile_paths(gates, output)`. The default limit is 100,000 Boolean diagram nodes per attempt. A limit or recursion-depth failure of the second pass returns UNRESOLVED through `solve`. An exact probability strictly between $1/3$ and $2/3$ returns GAP.

The earlier pass required all classical permutations to be restored at each H. This stopped 414 of the original 500 examples. The remaining two refusals had unmatched outer supports. Here a wire can carry any Boolean function $f$ of the path bits already declared. An H gate on that wire introduces a new variable $y$, records the phase bit $f y$, and replaces the wire function with $y$. This follows directly from

$$
\langle y|H|f\rangle=2^{-1/2}(-1)^{f y}.
$$

For example, if the previous gates left the value $a\oplus bc$, the phase is $(a\oplus bc)y$. Dropping the old value would lose this phase. X, CX and CCX update wire functions by XOR with one, a control, or the product of two controls. Reduced ordered Boolean decision diagrams represent these functions with sharing.

Before declaration the compiler sorts each consecutive run of H gates by the position of the next use of each wire. It never crosses a different kind of gate. Hadamards on distinct wires commute and repetitions on one wire retain their order. The compiler allocates variables in this new order, with both copies of a wire consecutive. This changes the size of the function representation while preserving the circuit.

## 2. The signed sum

For ordinary circuits use two paths through the backward cone of the output. Start every wire at zero. Require the two final wire values to agree on each wire. Include the output bit of the first path in the total phase. Summing amplitudes over the two paths with these equalities gives the expectation of the output Z observable.

When the [single-accumulator mask rule](projection_influence.md) applies, each mask is integrated out first. Run two copies of the data circuit, placing pass constraints on the first path at the tests and leaving the second path unrestricted. This computes the overlap between the filtered and unfiltered states. Common data gates after the final test cancel. A known output complement contributes a constant phase bit. The generic route handles other circuits, including multiple accumulators. Use `masks=False` to force it.

Let $h$ be the number of H gates on one path after preprocessing. The initial declaration has $2h$ Boolean variables, checks $g_j$ which must equal zero and phase functions with XOR $F$. The sign is

$$
s=1-2p=2^{-h}\sum_{x\in\{0,1\}^{2h}}
(-1)^{F(x)}\prod_j [g_j(x)=0].
$$

The program keeps the individual checks and phase functions separate during reduction. Repeated checks collapse and identical phase terms cancel in pairs. This differs from the earlier [phase polynomial](bqp_experiment_v5.py) representation which rewrites classical flips as conjugated diagonal phases and expands monomials.

## 3. Two exact elimination rules

**Forced value.** For a candidate bit $x$ in a check $g$, let $g_0,g_1$ be its restrictions. Test whether $(1-g_0)(1-g_1)$ is identically zero. If so there is at most one passing branch. Substitute $x=g_0$ into all functions, including $g$ itself. When both branches reject, the retained check still rejects. No factor of two is added.

The compiler skips a candidate if any path to the zero terminal of that check avoids the candidate. Such a path allows both values of the bit. Intersecting the sets of variables on all passing branches avoids constructing unnecessary pairs of restricted diagrams.

**Interference.** If no check uses $x$, let $F_0,F_1$ be the restricted total phases. Then

$$
(-1)^{F_0}+(-1)^{F_1}=2(-1)^{F_0}[F_0\oplus F_1=0].
$$

Keep the phase terms restricted to zero, add their combined XOR difference as a check and record one factor of two. When the difference vanishes identically, only the factor of two remains from summing this bit. The new check can force another bit on the next pass.

Each step removes one variable. Stop on a contradiction or when neither rule applies. Form two Boolean roots for valid assignments with positive and negative signs. Compact the shared diagram by removing unreachable nodes. Count satisfying assignments bottom-up, multiplying by powers of two for skipped levels. If $k$ bits were summed by the second rule, the result is $2^{k-h}(N_+-N_-)$. A constant root can represent many assignments. An empty final table does not imply zero work during compilation.

## 4. A sufficient polynomial bound

Let $G$ be the gate count, $v=2h$ and $B$ the number of diagram nodes allocated throughout the path pass, including discarded intermediates. The number of checks and phase terms is $O(G+v+1)$. There are at most $v$ eliminations. Each round scans polynomially many check-variable pairs. A restriction visits at most $B$ nodes and binary Boolean operations use memoized node pairs. Support sets and passing-path intersections cost polynomial work in $B,v$. All final counts have $O(v+1)$ bits. Thus the total time and storage are polynomial in $G+v+B$, including discovery and failed candidates. The code limits nodes, not total bytes or elapsed time.

**Affine data.** On H, X and CX data circuits, including recognized single-accumulator readouts with private masks and no other CCX gates, the path pass has polynomial cost with sufficiently scaled limits. Every wire and every initial check is affine over the binary field. Each phase term is a product of at most two affine functions. A nonconstant affine check forces any bit it contains given the others. Substituting that affine value preserves these forms. A phase difference in one bit is affine, so the interference rule creates only affine checks. Apart from contradictions the rules eliminate every bit. An affine function needs only a running parity in any variable order. A product of two needs at most two running parities. The intermediate operations of a single substitution combine a constant number of these functions, and the accumulated phase difference is affine. Thus each operation creates at most polynomially many nodes and there are polynomially many operations. The proof concerns the mathematical algorithm with adequate recursion depth and node space.

## 5. A nonlinear family where ordering changes the cost

Use $r\ge1$ pairs $(a_i,b_i)$ and two guards $c,d$. Apply H to all $2r+2$ inputs and implement the phase

$$
(-1)^{f},\qquad f=cd\left(\bigoplus_{i=1}^r a_i b_i\right).
$$

The native generator computes the pair parity and guard conjunction in scratch, flips a minus ancilla conditional on both results, then uncomputes scratch. Apply H to the inputs again and require every resulting bit to pass a private-mask zero test. The sign is the probability of the all-zero data result. The guards disable the phase with probability $3/4$. Each independent pair has mean sign $1/2$ when enabled. The exact signs with and without a final output complement are therefore

$$
s=\pm\left(\frac34+\frac{2^{-r}}4\right)^2.
$$

Both versions satisfy the promise. For example, without the complement the probability of output one is $(1-s)/2$, not the sign itself.

**Supplied order.** Put all the first Hadamards on $a_i$ before all those on $b_i$. The declaration explicitly constructs the pair parity as a Boolean function. After fixing all $a_i$, its remaining function of $b$ is the linear form $a\cdot b$. All $2^r$ forms are distinct. Thus the ordered diagram for that one function already requires exponentially many distinct residuals. This lower bound applies to the specified representation and order.

**Chosen order.** The first subsequent uses of $a_i,b_i$ are together in the same CCX. The sort puts the two members of each pair next to one another, before the guards. Reading a pair at a time needs only its first bit and the running parity per path. Equality of the two minus-ancilla outputs also has constant diagram width because there are only two paths and two guards per path.

For clarity, the zero tests and final equalities fix all $4r+4$ final data path bits. The minus-ancilla equality forces one more bit. The remaining minus bit sums freely, leaving the XOR of the two copies of $f$. Within each path, summing the first bit of a pair adds the check $c d b_i=0$ and removes that pair from the phase. This is the compiler's choice because each unused pair bit enters one phase term and precedes the guards. For each path the final checks need remember only whether any remaining $b_i$ is one until reaching the guards. Their conjunction has constant width in this order. The partial parity functions, restrictions and substitutions in this reduction also use a constant number of running bits per path. This proves polynomial total work for the family with scaled limits, including the intermediate diagrams. The compiler has no recognition rule specific to this phase.

## 6. Verification and limits

Run `python rewrite_compiler_checks.py` in this directory. The 500-case generator resumes the original random sequence after the 150 nested cases. New answers were checked against the native state simulator and against the same path identity with both ordering and elimination disabled.

| Check | Observed result |
| --- | --- |
| 150 nested cases and both archived circuits | Retained the original compiler route |
| 500 original small circuits | All exact, including 416 recovered. Of those, 405 ended with constant roots. |
| 800 additional native circuits and 200 with two possible accumulators | All matched direct simulation |
| 8 pairs, supplied order | Exceeded 100,000 nodes |
| 8 pairs, chosen order | 1,255 nodes allocated, 38 retained |
| 64 pairs, chosen order | 522 path bits, 35,135 nodes allocated, 262 retained for the uncomplemented input |

Both signs were checked by the formula for 1, 2, 4, 8, 16, 32 and 64 pairs. The smallest two sizes were also checked against native simulation. Larger sizes use the formula as their independent reference. The small random tests measure correctness on those inputs. A general polynomial bound would need to control all intermediate diagrams even when the next-use order is poor. The earlier transfer-matrix error bound applies only to the nested route. The path compiler uses exact integer counts throughout.
