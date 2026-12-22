# Compile the requested answer

[Previous block compiler](block_compiler.md) · [Compiler](reuse_compiler.py) · [Checks](reuse_compiler_checks.py) · [Recorded run](reuse_compiler_checks.log)

Next · [A cancellation budget from the gates](cancellation_budget.md)

A circuit is the source program. The compiler accepts the gates and the output wire. The caller can request either the exact probability or a proof of which side wins. This choice matters. Some programs force exponential growth for the exact representation developed here even though the decision takes a short scan of the source.

The main positive result is a polynomial-time test that **certifies an upper bound on the number of calls before building the program**. The test finds reuse inside a single inseparable cubic group. It applies to arbitrary degree-three input phases in any specified order. A large bound is inconclusive.

## 1. Two compilation targets

Run from this directory with Python 3.10 or later and the standard library.

```python
from reuse_compiler import compile_circuit, decide, solve
from reuse_compiler_checks import path

gates, out = path(64)
program = compile_circuit(gates, out)
print(program.probe_bound, max(program.bounds))  # 5383, 4
print(program.probability())                    # execute the compiled calls
print(decide(gates, out))                       # NO, interval [0, 1/4]
print(solve(gates, out, fallback=False)['stats'])
```

* `compile_circuit` builds the complete call graph for the exact target before running it. A compilation limit raises `Unsupported`. The returned program can be executed without the gates.
* `solve` runs the exact target. By default it can fall back to the [block solver](block_compiler.md) with a separate budget. A failed first attempt stays visible in `reuse_stats`. A final resource stop gives UNRESOLVED.
* `decide` tries a proof directly on the gates first. A successful shortcut returns a certified interval and a witness. Otherwise the exact solver runs. YES means $p\ge 2/3$, NO means $p\le 1/3$, and an exact answer between them is GAP.

The exact front end uses the [quadratic declaration](predictive_compiler.md) in source order and the [joint phase](joint_compiler.md). Each check gets a fresh multiplier. For $h$ path Hadamards, $k$ surviving checks and a Boolean polynomial $P$ of degree at most three, the output probability is

$$
p=\frac{1-2^{-(h+k)}Z(P)}2,\qquad Z(P)=\sum_x(-1)^{P(x)}.
$$

An inconsistent declaration gives $p=1/2$. A compiled function means the **signed sum over all its remaining bits**, including unused ones. Its result is valid only under that contract. A sample, a particular output assignment or the state of an individual wire would require different information.

## 2. Reuse under changes of variable

Take two remaining computations on the same bits. If $G(y)=F(y+v)+c$ over the binary field, then $Z(G)=(-1)^c Z(F)$. The substitution permutes the assignments. For instance $abc+bc$ calls the same sum as $abc$ by flipping $a$. An additional constant one reverses the sign. If $F(y+v)=F(y)+1$, pairing assignments proves zero.

The compiler recognizes this entire equivalence relation in polynomial time, without trying every flip pattern. Write $D_vF(y)=F(y+v)+F(y)$. The following operations use binary Gaussian elimination with a witness vector attached to each pivot.

1. At a fixed depth all calls have the same cubic part $C$. Translation preserves this part. The quadratic change $v\mapsto[D_v C]_2$ is linear since each changed quadratic coefficient comes from replacing one factor of a triple. Reduce the quadratic coefficient vector modulo this image, then actually shift the whole polynomial by the recorded witness. This retains the induced lower terms. Keep a basis for the kernel $K$.
2. With the normalized quadratic part $Q$ fixed, the remaining translations belong to $K$. For $a\in K$, $D_a(C+Q)$ is affine. Its linear part is linear in $a$ on $K$ because composing two translations only adds a constant to an affine difference. Reduce the linear coefficients by this second image and apply the recorded shift. The second system is reusable for every call with that $Q$.
3. The kernel of the second map preserves all nonconstant coefficients. On this kernel the constant change is linear. A basis vector changing the constant proves zero. Otherwise strip the constant and record its sign on the call.

**Completeness for translations.** Translated inputs have the same first remainder. Their shifted versions differ by an element of $K$ and a possible constant. Consequently their second remainders agree as well. Conversely each step uses a witnessed translation and a sign, so equal surviving keys imply equivalence. The zero test can also collapse unrelated cancelling functions. Equal numerical sums alone need not give equal keys.

**Execution.** Each function either calls the two restrictions of its representative at the next bit, or uses the exact quadratic evaluator after the last cubic term disappears. Each call is a signed reference to the next layer, with a distinguished zero. A translation may swap the two children and shift their remaining coordinates. Summing both children makes this harmless. Induction from the quadratic leaves proves the root value. The implementation keeps only one copy of each representative in a layer. Every hit, miss and zero proof consumes a probe.

## 3. Predict program size before compiling

Fix a variable order. At a cut let $X$ be the prefix space and $Y$ the suffix space. Let $\pi_X$ denote projection onto $X$. Form

$$
K_Y=\{v\in X\oplus Y : D_vP\text{ depends only on the prefix}\},
\qquad d_Y=\dim X-\dim\pi_X K_Y.
$$

**Theorem.** At that depth the number of distinct nonzero function handles, ignoring their signs, is at most $2^{d_Y}$. All the $d_Y$ can be computed in polynomial time from the input polynomial.

**Proof.** Write $v=(a,b)\in K_Y$. For each prefix $x$ there is a constant $c(x)$ such that

$$
P(x+a,y+b)=P(x,y)+c(x)\quad\text{for every }y.
$$

Prefixes in one coset of $\pi_X K_Y$ therefore share a key up to sign. Every reached representative is a translated restriction of the original input, by induction on depth. Thus counting cosets bounds the reached functions even if normalization swapped earlier branches.

To compute $K_Y$, require $D_v(D_eP)=0$ identically for every suffix coordinate $e$. The differences commute. Vanishing of the coordinate differences is exactly independence from the suffix. Each $f=D_eP$ is quadratic or lower. Its translation periods are computed by first requiring the polar matrix of $f$ to annihilate $v$, then requiring $f(v)+f(0)=0$. The latter is linear on that kernel. Start with the full direction space at the empty suffix and intersect with one period space at a time while moving backwards. Project the surviving basis to the prefix and take its rank. This proves the claim.

Let $s$ be the first depth at which every cubic monomial has lost a variable, and let $d_j$ be the bound exponent at depth $j$. The root costs one lookup. Each internal function requests two children. Thus the compiler needs at most

$$
B=1+2\sum_{j=0}^{s-1} 2^{d_j}
$$

probes. If every internal $d_j=O(\log N)$ for input size $N$, construction and evaluation are polynomial with sufficiently scaled limits. Binary elimination, restriction, normalization and comparison of coefficient tables take polynomial work per probe. Each cubic has polynomially many coefficients. Signed counts need at most one more magnitude bit than the number of remaining variables. Even a linear scan of the existing functions per lookup keeps the polynomial conclusion when $B$ is polynomial.

**Planning cost.** The first order releases each multiplier after the last bit in its check. The alternatives are the reverse of this order, allocation order and its reverse. At most four distinct polynomial-time scans are made. The first certified fit is used. If no bound fits, the compiler tries the smallest estimate with an explicit probe stop. The default limits are 10,000 probes and 2,048 declared variables. The estimate covers the reuse pass. The fallback has its own ledger. Probe counts exclude the polynomial cost of planning and are not timings.

A useful invariance follows. Any invertible triangular change of variables preserving the order sends suffix directions to suffix directions, and induces an invertible change on the prefix quotient. It transports $K_Y$ and preserves $d_Y$. For a sparse formula in hidden triangular coordinates it suffices to count earlier variables appearing in terms that still touch the suffix. Any other earlier coordinate can be flipped without affecting a suffix term. The compiler needs no triangular change of basis as an input.

## 4. Reuse inside a single inseparable group

For any connected simple graph on at least two vertices, consider the phase

$$
P=\sum_{ij\in E} t_{ij} z_i z_j.
$$

Its cubic tensor $T$ has zero radical. Contracting against a multiplier and one endpoint detects the direction on the other endpoint. Contracting against two distinct endpoints then detects their multiplier.

**One group.** Suppose a linear map $A$ moves freely between the three tensor slots as in the [block decomposition](block_compiler.md). For each edge the contraction by its multiplier is just the alternating pairing on its two endpoints. Multiplying this pairing matrix by $A$ must give an alternating matrix. It has only those two rows, so symmetry and zero diagonal force the endpoint rows of $A$ to be the same scalar times the corresponding identity rows. Connectivity makes that scalar common to all vertices. Subtract the scalar identity. The remaining map $R$ has image in the multiplier space. For every multiplier $t$, $T(Rt,y,z)=T(t,Ry,z)=0$ because two multiplier arguments never interact. Hence $Rt=0$ by zero radical and $R^2=0$. In characteristic two $A^2$ is just the scalar identity. A projector $A^2=A$ is therefore trivial. No nontrivial direct split exists.

**Small programs.** Process vertices in order and release each edge multiplier as soon as both endpoints have appeared. Suppose at most $b$ processed vertices have an unprocessed neighbor after each completed vertex step. While releasing the next batch, at most those $b$ vertices and the new vertex can affect the future. A released multiplier has no future use. Section 3 gives at most $2^{b+1}$ functions per layer, including after a triangular mixing. Logarithmic $b$ is sufficient even inside this one inseparable group.

**Native test.** The path example has $n=2m\ge4$ data bits. Prepare each $x_i$ by H just before use. Set $z_i=x_i$ in the first half and $z_{m+i}=x_{m+i}+x_i$ in the second half by CNOT. For each adjacent pair, compute $z_i z_{i+1}$, optionally AND it with a common fair guard $g$, toggle the output by the resulting bit times a fresh fair mask, and uncompute scratch. An optional final X exchanges the answer labels.

Without the guard, the check multipliers give the path phase above. With the guard, the product aliases $a_i$ give

$$
P=\sum_{i<n}\left[t_i(a_i+z_i z_{i+1})+g u_i a_i\right].
$$

The endpoint equalities identify the two copies of each fresh data bit and of each product. Each product has a distinct leading pair $x_i x_{i+1}$, and the guard checks have distinct pairs $g a_i$. In the source order each alias is created at its link. The release order therefore processes the new vertex, its alias and the two checks before the next vertex. At most the guard, two adjacent vertices and the current alias can connect to future terms. The certified width is at most 16 functions per layer. The run reached four.

At the halfway cut there are at least $2^m$ literal residuals even ignoring constants. The suffix contains a path on $x_{m+j}+x_j$ for $1\le j\le m$. On each internal suffix edge the coefficients of the multiplier times each of the two suffix endpoints reveal the other endpoint's earlier bit. Together they recover the entire first half. This lower bound concerns literal keys in the specified order without cancellation pruning. The translation compiler can absorb those offsets.

**Independent oracle.** The number of binary strings with no neighboring ones is $A_0=1$, $A_1=2$, $A_n=A_{n-1}+A_{n-2}$, by the leading zero or leading one followed by zero. The data transformation is bijective. An active failed test makes the output fair. The uncomplemented probabilities are $(1-A_n/2^n)/2$ without the guard and $(1-A_n/2^n)/4$ with it.

## 5. Compile only the decision when possible

The decision pass uses the existing [private-mask extraction](projection_influence.md). It requires every remaining H to act on a fresh wire. The resulting input bits are independent fair coins. The remaining reversible gates preserve distinct basis labels, so these probabilities can be analyzed classically. Private masks are independent of all data operations.

For each fair coin and each of its values, propagate known zero, known one or unknown through the gates. A definitely false control leaves the target unchanged. All controls definitely true toggle it. Other uncertain operations can conservatively lose information. Require every rejection predicate to be definitely zero under that one assignment. Failed trials cost at most a scan each, so all trials take quadratic gate work after extraction, up to ordinary indexing costs.

If the proof succeeds, at least half of the input mass has output zero before a final complement. On the other half, for each data assignment the output is either zero or the parity of a nonempty set of independent fair masks. Consequently $p\in[0,1/4]$ before a complement and $p\in[3/4,1]$ after one. No promise is needed for this interval. The argument is independent of how complicated the other branch is. If recognition fails, no bound is inferred.

## 6. Why a better order alone cannot always suffice

Here is a limitation of the exact translation compiler with its zero proofs and quadratic leaves. It applies to **every fixed order** on the declared bits. It leaves open other reductions, adaptive representations and decision algorithms.

Use $n$ data bits and $n$ homogeneous square-free quadratic tests $Q_i(x)$, each under the same fair guard and a private mask as above. Each test is computed into clean scratch by CCX gates and uncomputed afterwards. Write $M_i$ for the alternating polar matrix of $Q_i$. Choose matrices satisfying both conditions for $r=\lfloor n/8\rfloor$.

* For every nonzero $t$, the matrix $\sum_i t_i M_i$ has rank greater than $r$.
* For every nonzero $x$, the matrix with rows $(M_i x)^T$ has rank greater than $r$.

Such lists exist for every sufficiently large $n$. Choose independent uniform alternating matrices. For fixed nonzero $t$ the first matrix is uniform among $2^{n(n-1)/2}$ choices. For fixed nonzero $x$ the second has independent uniform rows in $x^\perp$, by taking a basis starting with $x$ and inspecting the first column of an alternating form. There are $2^{n(n-1)}$ possibilities. At most $2^{2nr}$ binary square matrices have rank at most $r$, by factoring each through $r$ coordinates. The union bound over fewer than $2^n$ choices of each vector therefore tends to zero. This is an existence argument. The circuit descriptions themselves use $O(n^3)$ gates.

After the fresh inputs on both paths are identified, the alias equations are $a_i+Q_i(x)=0$ and the mask checks are $ga_i=0$. The first rank condition makes the quadratics independent. The second prevents an unused data direction. The alias checks and the guard checks use disjoint quadratic columns. Row reduction within those sets only changes multiplier bases. Thus in suitable multiplier notation the declared phase is

$$
P=\sum_i t_i Q_i(x)+a^T(Lt+g u)
$$

with $L$ invertible. Here the $Q_i$ may have undergone an invertible recombination. Both rank conditions survive that change. The implementation keeps the distinct $g a_i$ checks, up to order. An overall constant is immaterial.

Call $x,t$ the data and test bits. Consider any order, stopping when $d=\lfloor r/2\rfloor$ of these $2n$ bits have appeared. Any number of $a,u,g$ bits may also have appeared. At this or any earlier cut, a displacement $v$ with a nonzero data or test component cannot have $D_vP$ constant on the remaining bits, even after fixing an arbitrary prefix.

* If $v_t\ne0$, the quadratic difference on remaining data has polar matrix $\sum_i(v_t)_i M_i$ restricted to those coordinates. Deleting at most $d$ rows and columns drops rank by at most $2d\le r$.
* If $v_x\ne0$, the mixed difference on remaining test and data coordinates contains the second matrix for $v_x$ with at most $d$ total rows and columns removed. It too has positive rank.

The guard term cannot cancel either submatrix. Cubic terms still remain, since at least one test bit remains and its quadratic matrix on the remaining data has positive rank. Two prefixes differing on any exposed data or test bit cannot share a translation key. Otherwise their difference extended by a suffix shift would contradict the submatrix argument.

**Survival of zero pruning.** For each of the $2^d$ prefix choices on data and test bits, complete $x,t$ arbitrarily and take $g=1$, $a=0$, $u=Lt$. Follow that assignment through the cut. At each ancestor a sign-reversing suffix translation would have to leave $x,t$ unchanged by the same rank argument. Now fix all $x,t$ to their completed values and sum only the remaining guard and auxiliary bits. At $g=1$ the exponent outside the fixed data term is a sum of products of free $a_i$ and shifted free $u_i$, with any fixed factors zero after shifting. Its signed sum is positive. If $g$ is still free, the $g=0$ slice is a linear sum over free $a_i$ with no constant, hence nonnegative. The combined sum is nonzero up to the common data sign. A sign-reversing translation on these variables is impossible. Normalizing ancestors merely permutes descendants and changes overall signs.

Thus at least $2^d$ distinct functions survive in one layer for **any** fixed ordering. This is exponential in $n$ and superpolynomial in the circuit description size. The guard pass nevertheless proves the correct interval for both labels by setting $g=0$. This separates two compilation targets for these particular rules. It gives no lower bound against all exact algorithms or all classical decision algorithms.

## 7. Reproduction and limits

Run `python reuse_compiler_checks.py` with assertions enabled. The [log](reuse_compiler_checks.log) records all attempts, including unsuccessful compilation.

* For 256 small polynomials the checks compare counts with enumeration, independently enumerate projected periods at every cut, and verify 16,320 translations with their signs or cancellation witnesses.
* At 512 probes per input, all 1,650 probabilities matched direct simulation. Of these, 170 had inconsistent checks, 1,453 were certified to fit, 20 more fit without a certificate, and seven used the previous solver. The independent decision shortcut certified 41 intervals. Both archived 22-test labels were retained.
* For the 12-bit guarded path, the literal program reached 256 functions in a layer. The translation pass peaked at four. At 64 bits and 475 gates it compiled 987 functions across all layers in 1,967 probes against a bound of 5,383. Small paths through six data bits were also simulated directly. The larger checks use the recurrence. The earlier default solver hit its dimension limit at 32 bits.
* The dense tests independently enumerated all data assignments and checked both matrix rank minima through 12 data bits. At 10 and 12 bits the 1,024-probe exact attempt stopped. The decision shortcut certified both output labels. These finite runs illustrate the two targets. The asymptotic lower bound follows from the argument in section 6.

The open problem is whether a polynomial-time choice of **decision-preserving** simplifications always suffices on promised circuits. General Hadamard interference can invalidate the fresh-coin argument. Polynomial compilation time for arbitrary exact programs, or a resolution of P versus BQP, does not follow from these results.
