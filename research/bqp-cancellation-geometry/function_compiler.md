# Declare the functions before evaluating the circuit

[Previous limit on scalar queries](recursive_shortening.md) · [Compiler](function_compiler.py) · [Checks](function_compiler_checks.py) · [Run log](function_compiler_checks.log)

**Follow-up.** [Rewriting across Hadamards](rewrite_compiler.md) recovers the 416 declined cases in this experiment and proves a polynomial bound on a growing family of nonlinear circuits.

**Experiment.** Give the compiler the native gates and the output wire. Let it declare which distinctions each part of the program needs from the previous part. Only then evaluate the functions. On the [conditional links](influence_space.md) this discovers two cases per internal boundary, even for the pair whose short scalar answers are almost indistinguishable. No link lengths, activity labels or transfer coefficients are passed to the compiler.

Two numbers suffice for an affine map when the inactive case has known value one. More generally the compiler builds a small linear map. Every accepted map has absolute row sums at most one. This controls error through arbitrarily many levels. Finding small maps for unrestricted circuits remains open here.

## 1. Input and output

Run in this directory with standard Python.

```python
from function_compiler import solve
from joint_turns_checks import hidden_turns

gates, output = hidden_turns(True)
result = solve(gates, output)
if result['label'] == 'UNRESOLVED':
    print(result['reason'])
else:
    print(result['label'], result['probability'])
    print(result['program'].matrices)
```

The result is YES. Let $R=151263/262144$ and $T=-92753859375/137438953472$. The matrices from the two layers are

$$
\begin{pmatrix}0&R\end{pmatrix}
\begin{pmatrix}1\\T\end{pmatrix}.
$$

Their product is the sign $s=RT$. The probability of output one is $(1-s)/2$. Changing the middle to an always-disabled turn gives sign $R$ and label NO. The code computes exact fractions and reports GAP if $1/3<p<2/3$. A failed recognition or size check gives UNRESOLVED.

## 2. Declaration pass

Start from the all-zero input and the [single-accumulator private-mask readout](projection_influence.md). A private fair mask controlling a flip with data bit $b$ averages the parity sign to one when $b=0$ and zero otherwise. Pulling that diagonal test back through the data prefix $V$ produces an orthogonal projection $V^*\Pi_{b=0}V$. The output sign before any final complement is the overlap of the ordered projection product with the initial vector. Input gates are H, X, CX and CCX.

**Recover each test.** Cancel adjacent inverse data gates in the prefix. If every prefix begins by preparing the same minus ancilla and its later uses are only as an X target, a controlled flip on that ancilla is a diagonal sign on the controls. Evaluate classical gate segments as Boolean functions with reduced ordered decision diagrams. Data wires that see H in any remaining prefix are symbolic inputs. Other wires start clean. At each H the compiler requires the intervening classical permutation to have restored these symbolic inputs and the clean wires. The final permutation can be pulled through the bit test by substituting its Boolean output and then cancelling its inverse. The resulting test is a sequence of H and diagonal signs, a Boolean rejection predicate, and the inverse sequence. This derivation shows why scratch stays clean on the retained subspace. The front end declines general permutations across H and multiple accumulators.

**Find layers.** After the simplifications in section 4, group consecutive tests by equal wire support, including their frames. Pair the first run with the last, the second with the penultimate and so on. Paired supports must agree. Each layer introduces fresh local wires. Previously seen wires may come only from the immediately preceding layer. They must be read-only in the reduced frame, so H on any of them causes rejection. A single central run is allowed. The paired runs can have different lengths and different gates.

**Declare inputs.** For each basis label of the previous register, restrict all current rejection and phase predicates to that label. The tuple of remaining Boolean functions is its signature. Equal signatures give identical local programs on both arms. Group by exact diagram identity and assign a class number. Different signatures can still lead to the same answer. This partition is sufficient and can be conservative. The full list of classes and the local programs are determined before any local quantum state is evaluated.

## 3. Why the functions compose

For incoming class $c$, let $u_c$ be the forward run applied to the fresh local zero state. Let $v_c$ be the adjoint of the return run applied to that same zero state. The central run uses the identity return. Let $g(x)$ denote the class passed to the next layer by the local basis value $x$. Define

$$
M_{cb}=\sum_{x:g(x)=b}\overline{v_c(x)}u_c(x).
$$

Let $z_b$ be the overlap of everything inside the layer when it receives class $b$. Because the inner program reads $x$ only diagonally, its action is block diagonal in $x$. It also cannot see any older register directly. Inserting the local basis on both sides therefore gives

$$
s_c=\sum_x\overline{v_c(x)}u_c(x)z_{g(x)}=(Mz)_c.
$$

The innermost empty program has value one. Induction from the inside out proves the entire product. The code uses integer Hadamard butterflies and restores powers of two exactly. Each conjugated projection contains an even number of H gates.

**The affine special case.** If the inactive continuation has value one and the active continuation has value $z$, a row $(a,b)$ represents $a+bz$. With mirrored arms the coefficients are the two sector masses. Composing with $c+dz$ gives $(a+bc)+bdz$. More general arms can give signed entries. In particular, the compiler must verify the inactive behavior before replacing an unknown continuation by one.

**Error control.** Since both arms are products of contractions,

$$
\sum_b|M_{cb}|\le\sum_x|v_c(x)u_c(x)|\le\|v_c\|_2\|u_c\|_2\le1.
$$

An error bounded by $\epsilon$ in every incoming continuation stays bounded by $\epsilon$ after the layer. If each evaluation adds a local absolute error at most $\eta_i$ per output coordinate, the final error is at most $\epsilon+\sum_i\eta_i$. This statement uses the exact matrices with additive evaluation errors. For approximate coefficients the local error must include their effect on the actual vector supplied to the step. The implementation uses exact arithmetic.

## 4. When different functions have the same effect

A preliminary pass can avoid declaring classes entirely. Suppose a test uses some wires that occur nowhere else in the remaining product. All H gates in its reduced frame must be on these private wires and each wire may receive at most one H in the frame before rejection. All other frame operations are diagonal signs.

For each fixed shared input the newly mixed bits are uniform. The phases can depend on the shared input and on previous mixed bits, but each H opens a previously untouched bit, so no two paths recombine before the diagonal test. The overlap on the private zero input is the pass fraction. Because shared wires stay diagonal, a pass fraction constant over shared labels lets us replace this entire test by that scalar in the overlap.

The compiler checks constancy on the Boolean diagram. At a fresh mixed bit average the two child results, at a fixed fresh bit take the zero child, and at a shared bit require equal child results. Failure to prove constancy retains the test. This sufficient rule can miss cancellations. Each success can expose duplicate neighboring projections, which collapse by $P^2=P$. Repeat until stable.

**A family that defeats raw class counting.** Use $n$ parent bits $x$ and $n$ fresh child bits $y$. The outer test $P$ rejects zero after H on every parent bit. In the middle, mix every child bit with H and reject $y=x$. End with $P$ again. Each parent value gives a distinct child rejection function, hence $2^n$ raw signatures. Yet each rejects exactly one of the $2^n$ equiprobable labels. The middle contributes $1-2^{-n}$ independently of the parent. Collapsing the two outer tests gives another factor $1-2^{-n}$. Thus

$$
s=(1-2^{-n})^2.
$$

The code uses no equality-specific rule. With interleaved parent and child wire ordering the decision diagram for comparison has only a constant number of states per bit pair. The test builder uses a chain of prefix conjunctions, giving quadratic total diagram storage in this example. An unfavorable variable order can be expensive. Use `fold=False` to inspect the original behavior.

## 5. Cost and boundaries

For $G$ native gates, $m$ tests, largest remaining local register $w$, at most $C$ classes per boundary and $B$ Boolean diagram nodes, compilation and evaluation use polynomial work in $G,m,2^w,C,B$. Storing all frames can take $O(mG)$ space. Each Boolean combination is memoized on pairs of nodes. Restricting a tuple of predicates visits at most the diagram size for each parent label. Each simplification round removes a test or stops. Each local arm uses a vector of length $2^w$ or less and local predicate tables of the same maximum length. Integer scales have bit size polynomial in the total expanded program length. Evaluation after compilation uses at most $O(m C^2)$ scalar arithmetic operations, plus the factored constants. The default limits are 12 local bits, 64 classes and 100,000 diagram nodes.

For the [hidden pair](recursive_shortening.md), link $i$ introduces $2\log_2 K$ bits with $8d\le K<16d$ and the turn uses four bits. Each frame uses at most two neighboring registers. Even a full truth table on those wires is polynomial in $d$. The zero predicates, guards and phase signs of the generated circuits depend on only these wires. The construction restores scratch before each H. With limits scaled accordingly, the compiler therefore takes polynomial work on this family. At active internal links the declared matrix is $\operatorname{diag}(1,R)$, where $R$ is the single-link squared transfer. The exact result is $R^d$ or $R^dT$. This recovers the long signal from gate structure directly.

A large local register, many classes, an oversized Boolean diagram, or failure to find the nested structure can stop this compiler. The bound for noisy scalar queries remains intact. This method uses the gates and can depend on their implementation.

## 6. Reproduction

Run `python function_compiler_checks.py`. The [log](function_compiler_checks.log) records the results.

| Input | Result | Independent check |
| --- | --- | --- |
| 150 randomly wired nested circuits | All exact, with and without scalar folding | Full native state simulation |
| 500 unstructured single-accumulator random circuits | 84 exact, 414 declined at the permutation check, 2 at support matching | Full native simulation for all 84 answers |
| Archived 22-test pair | Both exact, opposite winners | Direct projected overlap |
| Conditional links at depths 1, 2, 4, 8 | Both versions exact at each depth | Rational transfer recurrence and matrix entries |
| Equality comparisons through 64 bits | Two scalar factors, including at 64 bits | Closed formula and full simulation at 2 and 3 bits |

The largest enabled link example used 470,719 native gates and 1,628 masked tests. It reduced to nine matrices with at most two rows and two columns. The largest simulated local vector had 4,096 entries. The native inputs contain no annotations identifying the blocks. These experiments measure coverage for the specified generators only.
