# What if the simple structure exists but is hidden?

[Structural theorem and hardness gap](solution_structure.md) · [Known-solution versus uniqueness promises](uniqueness.md) · [Project audit](../joint_proof_audit.md)

13 December 2026. Mathematical proof draft, with no new solver or benchmark. The first result gives a deterministic equivalence under a promise. The second extends the upper bound to a larger class. The final section tests the extension on unrestricted inputs.

## 1. Three contracts

Take the Boolean candidate indicators and all the positive exactly-one groups of an explicit generalized Sudoku. Use the [three-symbol restriction](strip_theorem.md) if desired. A digit is **supported** if at least one valid completed grid uses it at that cell. A clue-compatible candidate may be unsupported.

| Information or guarantee | What can be proved |
|---|---|
| Lists of at most two candidates per cell are supplied and contain every solution | Completion is in P by 2-SAT. Forbid equal digits at conflicting cells and require one choice in each cell. |
| Determine whether at most two digits per cell occur over all completions | coNP-complete even with a supplied grid that solves the puzzle, by [Theorem 3](solution_structure.md). |
| Decide completion given only the puzzle, promised that at most two digits per cell occur over all completions | Deterministically equivalent to the **zero-versus-one promise problem** for SAT, as shown below. |

The empty solution set satisfies the last promise. The number of syntactic candidates at a cell is unrestricted unless the input class itself imposes a limit. The coNP-completeness of recognition does not give a deterministic hardness theorem for the promise problem.

Write Unique-SAT for the promise problem with NO if a formula has zero satisfying assignments and YES if it has exactly one. Inputs with two or more satisfying assignments are outside its promise. We do not use the total language asking whether an unrestricted formula has exactly one assignment. A deterministic promise solver has a polynomial clock and must be correct on promised inputs. The deterministic reductions below only ask promised questions on promised inputs.

## 2. A canonical certificate that can stand for exponentially many solutions

Let $I$ have $N$ bits. Given a proposed support mask $U\subseteq[N]$, set every bit outside it to zero. Reject masks leaving more than two positions in a group, or giving no solutions. For each remaining group one position gives a forced bit and two give a complement equation. Propagate all constants, including supplied pins. An odd cycle or a conflicting pin rejects. Each unpinned component of the complement graph contributes exactly one free bit. Count isolated unpinned coordinates too.

Let $S_U$ denote the resulting solutions. Compute the union of their supports by keeping both values of every bit in a free component and the dictated values elsewhere. Require this union to equal $U$. This last condition makes the mask canonical. Let $d(U)$ be the number of free components, so $|S_U|=2^{d(U)}$. All these checks are deterministic polynomial computations. The only guessed bits are the $N$ bits of $U$.

Two elementary facts will be used repeatedly.

* For any solution $x$, its set of one bits gives an admissible mask after canonicalization. In particular at least one mask exists exactly when $I$ has a solution.
* For distinct canonical masks $U\subsetneq V$, we have $S_U\subsetneq S_V$ and $d(U)<d(V)$. A bit in $V\setminus U$ occurs in some member of $S_V$ and no member of $S_U$.

Where a SAT formula is used to check a deterministic predicate, unroll the computation into a circuit and use a variable with a full gate equivalence for each wire, fixing the output to true. Thus every accepted input has exactly one satisfying extension. Multiple possible computation transcripts or arbitrary auxiliary values would invalidate the uniqueness arguments.

### Theorem 1. Hidden two-value promise

Suppose $S$ is nonempty and each cell has at most two supported digits. By [the structural theorem](solution_structure.md), the same holds in all exact-one groups. The full support $U_*$ is therefore an admissible canonical mask. Every other canonical mask is a proper subset of it. In particular $U_*$ is the **unique mask of greatest dimension**.

For $j=N,N-1,\ldots,0$, ask Unique-SAT about the formula whose only free certificate is a canonical mask $U$ with $d(U)=j$. Stop at the first YES.

* On an impossible input all formulas have zero solutions.
* Otherwise every question above $d(U_*)$ has zero solutions and the question at $d(U_*)$ has exactly one. The procedure stops before asking about any smaller dimension.

Thus every query is promised. Recover the unique mask at the successful level by fixing its bits one by one, asking whether the partial prefix followed by zero has an extension. Each restricted formula still has at most one solution. This even recovers all supported candidates, the independent flips, the exact count and a grid. The count can be exponential but its binary length is at most $N+1$.

Conversely, start with an arbitrary Unique-SAT input. Use the [one-to-one verifier encoding](../joint_counting_proof.md) followed by the strip with exterior clues intact. Each input string gives one gate history, each gate has one tuple flag, sum-tree values are determined and the strip has one extension of a valid bit assignment. There are zero or one completed grids. Both cases satisfy the hidden two-value promise. A decision on that strip distinguishes them.

This proves equivalence by deterministic polynomial-time Turing reductions, with just one call in the reverse direction. The lower direction holds already on the project's three-symbol class. The upper direction works for arbitrary generalized Sudoku and directly for positive Boolean exact-one systems with the grouping promise.

### Why this is different from the earlier uniqueness theorem

The [earlier result](uniqueness.md) assumes an operation that is safe on **every** solvable puzzle and must progress on uniquely solvable puzzles. It can be tested on multiple-solution inputs because its soundness there is guaranteed. The procedure here can behave arbitrarily outside its promise. Using such behavior as a certificate would be invalid. This distinction is why the earlier deterministic P = NP equivalence and today's Unique-SAT equivalence coexist.

## 3. An extension beyond a single binary description

**Theorem 2.** Suppose the input is impossible or has at most $K$ canonical masks tied for the largest dimension, for a known polynomial bound $K$. Deciding existence and finding a completion reduce deterministically to Unique-SAT with queries that respect its promise. Neither the dimension nor the masks are given.

For each dimension $j$ in descending order try $t=K,\ldots,1$ in descending order. Ask for a **strictly lexicographically sorted** list of exactly $t$ different canonical masks of dimension $j$. This is one polynomial-size predicate on $tN$ certificate bits. The verifier does not guess a grid for each mask. A mask stands for its entire family via section 2.

At the highest attainable dimension let the number of masks be $p$. All higher dimensions give zero certificates. At this dimension $t>p$ gives zero certificates and $t=p$ gives exactly **one** certificate, the sorted list of all $p$ masks. Stop there. Smaller $t$ could give many certificates, but those queries never occur. Recover the entire list by prefix tests. An empty instance gives zero certificates throughout. This argument works even when there are exponentially many smaller masks.

**Stronger output under an additional bound.** If the total number of inclusion-maximal canonical masks is at most $K$, all of them can be recovered. After the first list, exclude every mask contained in any mask already reported. This filter is polynomial. If a mask survives, every admissible canonical superset also survives. Thus the highest-dimensional surviving masks are inclusion-maximal in the original system, and at most $K$ can tie. Repeat the sorted-list proof until no mask survives. At most $K$ successful rounds are needed. Every solution belongs to some maximal mask by finiteness. The output is an exact cover, possibly overlapping. Summing the counts of overlapping pieces would double-count.

**Concrete corollary for the strips.** Let $k$ be the number of groups with three globally supported positions. Every other group has at most two. There are at most $3^k$ inclusion-maximal canonical masks. Indeed, each such mask omits at least one position in each of those $k$ groups. Choose an omission in each group and impose them on the full solution set. All remaining groups now have support at most two. The resulting family contains the original mask's family and is itself represented by a canonical mask, so maximality gives equality. The $3^k$ choices bound the number of different maximal masks.

If $k\le c\log_2(N+1)$ for a fixed constant $c$, the number is polynomial. We need neither the identities of those groups nor their true support. Take $K$ to be a polynomial upper bound on $3^k$ and apply the preceding proof. Empty instances are covered. This gives the same deterministic promise complexity as Unique-SAT even here, because the reverse reduction uses $k=0$.

## 4. Attempt to remove the promise

There are two separate failures to account for.

**First, the tie bound is false in general.** For $r$ independent exactly-one triples, a maximum-dimensional mask keeps exactly two options in each. Every one of the $3^r$ choices is canonical and has dimension $r$. Each represents $2^r$ solutions. The sorted-list certificate for all maximizers would have exponential length. This is an obstruction to that certificate, even though this product is easy to solve directly.

**Second, the assumption that Unique-SAT is in deterministic polynomial time has not been proved.** The [Valiant–Vazirani theorem](https://doi.org/10.1016/0304-3975(86)90135-0) gives a randomized reduction from SAT to the promise problem. In particular a deterministic polynomial-time Unique-SAT algorithm would imply NP = RP. That theorem does not supply a deterministic reduction from SAT. The familiar link from a decision oracle to a one-sided search algorithm uses final verification to reject any false witness returned on an off-promise trial.

### What random weights actually give

For a nonempty instance take the family of all maximum-dimensional canonical supports. Give each bit a weight sampled independently and uniformly from $1,\ldots,2N$. Minimize the sum over bits in the support among that family. With probability at least $1/2$ the minimizing support is unique.

For a fixed coordinate $i$, hold all other weights fixed. Compare the best weight excluding $i$ with the best weight including $i$ before adding its own weight. A tie between the two classes is possible at at most one value of the remaining weight. If either class is empty there is no tie. Distinct tied minima differ in at least one coordinate. The union bound gives probability at most $N/(2N)$ of any such tie. This is the [Mulmuley–Vazirani–Vazirani isolation argument](https://ics.uci.edu/~vazirani/MVV.pdf).

Use descending dimension and ascending total weight, which ranges from zero to $2N^2$. On a successful isolation the first nonempty test is unique. On other trials a conjectured time-bounded promise solver could be wrong. Check any returned mask directly and verify a completed grid before accepting. The resulting guarantee is randomized and conditional on access to that solver. It is not a proof of P = NP.

### Why a fixed short list of tests does not derandomize arbitrary witnesses

Here is a precise limitation, stated on the original witness bits. Fix $m$ and any $t$ subsets of the $2^m$ strings, independent of which strings satisfy a verifier. Suppose we want some test set to contain between one and $K$ accepting strings whenever the verifier accepts anything. If $tK<2^m$, this cannot hold.

Start with all strings. Whenever a test contains between one and $K$ remaining strings, remove those strings. The selected test is empty forever after, so at most $tK$ strings are removed. The residual set is nonempty and every test now meets it in zero or more than $K$ strings. When $t,K$ are polynomial in $m$, this residual set even has a polynomial-size membership circuit, by comparing against the list of removed strings. This is an existence argument, with no claim that the list is uniformly easy to find.

For fixed polynomially many integer weight functions with polynomially many possible scores, take all score levels as tests. The same argument defeats a guarantee of few tied winners for **arbitrary witness sets** based only on such an input-independent list. It says nothing against functions chosen after examining the circuit, or against transformations whose new witness coordinates encode additional structure. In particular this is not a lower bound on every way of isolating canonical supports.

## 5. Exact conclusion for the universal proof

The structural promise does yield a real reduction even with many completions. The proof uses canonical maximum descriptions so that exponentially many grids do not require exponentially long witness lists. It does not decide the underlying Unique-SAT promise. For unrestricted inputs it also loses its polynomial bound on the list of maximum descriptions. Random isolation removes the latter difficulty with a probability guarantee only.

An algorithm for ordinary SAT need not discover all supported values, construct a lossless cover or isolate these descriptions. The structural obstructions disprove specific implications in this proof attempt. They do not prove P unequal to NP. None of these steps concerns a quantum gap estimate.
