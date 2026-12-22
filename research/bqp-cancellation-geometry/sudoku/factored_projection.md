# Eliminating a bit while the expression stays factored

[Previous cost bound](total_work.md) · [Lower-bound argument](factored_lower_bound.md) · [Implementation](factored_projection.py) · [Checks](factored_projection_checks.py)

**Result.** A bit can be eliminated exactly from the product without expanding the parity series. The procedure below decides the original problem and recovers a witness. Its work is polynomial in the input size and the total number of intermediate factors. The [companion proof draft](factored_lower_bound.md) gives a superpolynomial lower bound on that number for this procedure, in every variable order. Its application of a recent external theorem needs independent review. The frozen solver is unchanged.

## 1. What operation actually needs to be fast?

Write a Boolean affine form as a parity of variables with an optional constant. On the original [residual equations](total_work.md#1-the-input-and-the-algorithm), form the indicator

$$
F(u)=\prod_j (1-A_j(u)B_j(u)).
$$

Evaluation at a chosen assignment is already cheap. We need to decide whether **any** assignment gives one. The compact product can be identically zero on the Boolean cube even if none of its factors is identically zero. For example $x(1-x)$ vanishes at both Boolean values. Treating this as an ordinary formal polynomial gives the wrong zero test.

Keep a conjunction of factors $C=\bigvee_i [L_i=1]$ with affine $L_i$. A starting product check $AB=0$ is the two-term clause $(1+A)\lor(1+B)$ with addition in the binary field. Exact-one on three positions is the conjunction of $x+y+z=1$ and $xy=0$. Every factor forbids one affine subspace, namely where all its forms are zero. Row reduction of these equations gives a canonical key, so identical factors are shared. An inconsistent forbidden subspace makes the factor always true. A clause with no terms is false.

## 2. Exact projection without a parity expansion

Eliminate $x$ and write the remaining variables as $y$. Leave every factor independent of $x$ alone. In each affected clause choose one term involving $x$. Replace every other term involving $x$ by its XOR with that term. The simultaneous zero set is unchanged. Thus each affected factor reads

$$
G_i(y)\lor [x=a_i(y)]
$$

where $G_i$ is a disjunction of affine tests. If $G_i$ is false, the factor demands a particular bit. If true it is silent. The exact result is

$$
\exists x\;\bigwedge_i (G_i\lor[x=a_i])
\quad\Longleftrightarrow\quad
\bigwedge_{i<j} (G_i\lor G_j\lor [a_i=a_j]).
$$

**Proof.** Every common choice of $x$ meets every pair of active demands. Conversely, pairwise agreement means all active demands name one value. Use that value, or zero when there is no demand. This also proves the witness reconstruction rule in reverse order. Each new equality is just one affine test. This projection preserves existence and can change counts.

The implementation uses no series expansion and never builds the full truth table. After the last bit, the remaining constant decides existence. Earlier, an empty clause rejects and an empty conjunction accepts. A returned witness fills the unconstrained bits with zeros before reversing the stored requests.

## 3. Total work, including unsuccessful joins

Let $N$ include the input length and the declared number $n$ of variables. At step $i$, let $s_i$ count the distinct current factors and $a_i$ the number involving the bit eliminated. Put

$$
J_i=\binom{a_i}{2},\qquad
W=1+\sum_i (s_i+J_i).
$$

We charge every attempted pair, even those producing tautologies or duplicates. Each reduced clause has at most $n$ independent rows on $n+1$ bits. Each raw output has at most $2n+1$ rows. Dense elimination costs $O(N^3)$ elementary indexed bit operations per candidate. There are at most $2^{O(N^2)}$ distinct normalized clauses since each has an $O(N^2)$-bit description. Consequently a sort of the candidates at a step needs at most $O(N^2)$ comparisons per item on average, each comparing $O(N^2)$ bits. Polynomial overhead also suffices for indices, initial normalization, a fixed or supplied order, and witness reconstruction. A conservative bound in a random-access model charging for the bits of indices is

$$
T\le O(N^7 W).
$$

This bound describes the algorithm with deterministic sorting and dense bit arrays. It is not a timing claim for the Python interpreter. The code returns $(s_i,J_i)$ per step. For this explicit traversal, $W$ polynomial is necessary as well as sufficient up to polynomial overhead. An order search, if added, has its own cost.

## 4. Can every intermediate list stay small?

Every new factor follows from two old ones, because an assignment satisfying the parents must make their demands agree whenever both guards are false. Replacing a factor by its canonical form is a one-premise equivalence. Discarding factors costs no logical inference. Therefore an impossible input produces a refutation by affine clauses with $O(N+W)$ lines, with full reuse of earlier lines. This argument does not charge the exponentially many assignments represented by one affine clause.

The [companion derivation](factored_lower_bound.md) gives positive exact-one inputs of length $O(m^3\log m)$ on which any such refutation has at least $\exp(\Omega(m))$ lines. If the derivation holds, a polynomial bound on $W$ is impossible, including after optimizing the order. It even follows that some step needs superpolynomially many distinct factors, since $W\le 1+n(s_{\max}+s_{\max}^2)$.

**Boundary of the result.** Ordinary sharing of previously derived clauses is included. Arbitrary nested Boolean circuits, new nonlinear definitions, direct multi-factor inferences lacking short affine-clause derivations, and proofs using other arithmetic are outside this bound. A compact expression with two calls to the same subroutine on different assignments may still involve two evaluations. A cost proof for shared circuits must count distinct evaluated inputs or prove how to combine them without those calls.

### Reproduction

Run from the parent research directory with assertions enabled.

~~~sh
python -B -m sudoku.factored_projection_checks
~~~

Checks passed for 3,978 pairs of affine clauses with a chosen bit to project, 6,144 combinations of three-bit positive exact-one systems and elimination orders, and 500 seeded systems. The tests compare with exhaustive truth values and validate returned witnesses. The same run checks the local algebra described in the companion note. The lower bound is an asymptotic argument, beyond these tests.
