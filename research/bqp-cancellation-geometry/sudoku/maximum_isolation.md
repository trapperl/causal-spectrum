# Can we isolate a maximum description without listing the ties?

13 December 2026 · [Definitions and prior isolation attempt](hidden_support.md) · [Proof for arbitrary inputs](isolation_reduction.md) · [Research checkpoint](proof_status.md#current-checkpoint)

**Short answer.** Yes for assigning a unique score with polynomial bit length. Yes with small, polynomially bounded integers under a local exchange condition, including an example with exponentially many ties in a connected system. The latter proof does not extend to arbitrary instances. Returning a winner, or producing a test that accepts exactly one maximum and rejects every other mask, would settle P = NP. The distinction depends on what the output must allow us to do.

## 1. Name the output before proving a running time

Use the original $N$ Boolean coordinates of a positive exact-one system or a Sudoku in placement indicators. A mask $U$ sets every bit outside $U$ to zero. It is admissible if it leaves at most two positions per group and at least one solution. It is canonical if every bit in $U$ is one in some remaining solution. Write $S_U$ for those solutions. After propagating constants, every remaining equation says two bits are complements. Each free connected component supplies a binary choice, so $|S_U|=2^{d(U)}$ for a dimension $d(U)$ that can be computed in polynomial time. See the [mask verifier](hidden_support.md). Repeated positions can first be fixed to zero. We maximize **dimension**, not number of supported bits. Inclusion-maximal alone is insufficient.

Write $\mathcal M$ for the canonical masks of greatest dimension. The following questions presume the system has a solution. The hardness proof even supplies a completion.

| Requested output | Conclusion |
|---|---|
| A polynomial-bit score guaranteed to have a unique minimum on $\mathcal M$ | Always possible, section 2 |
| One polynomial-range linear score guaranteed to have a unique minimum on $\mathcal M$ | Proved under the hypothesis of section 3. The general input-dependent case remains unresolved here. |
| A polynomial-time test that leaves just one member of $\mathcal M$ but may also accept lower-dimensional masks | Equivalent to deterministic pruning to one satisfying input of an arbitrary satisfiable Boolean circuit, [companion proof](isolation_reduction.md) |
| A polynomial-time test accepting exactly one member of $\mathcal M$ and no other masks, or the winning mask itself | Each is equivalent to P = NP, [companion proof](isolation_reduction.md) |

A score can be evaluated on any proposed mask. A score by itself gives no test that its value is globally minimal.

## 2. Universal isolation with a large numerical range

Index the bits from $0$ to $N-1$. Use

$$
w_i=2^i,\qquad W(U)=\sum_{i\in U}w_i.
$$

For different masks, the largest differing bit outweighs the sum of all smaller weights. Hence every score is different. To give dimension priority and get one unique optimum among **all** admissible canonical masks, minimize

$$
C(U)=2^N\big(N-d(U)\big)+W(U).
$$

A one-unit change in dimension dominates the entire range of $W$. Writing the weights costs $O(N^2)$ bits, and computing $C$ on one mask takes polynomial time. No mask family has to be listed.

**Why the prior proof still stops.** At a prescribed dimension, the prior Unique-SAT argument can scan a polynomial list of score values. There are $2^N$ possible binary codes here. Testing a threshold by asking if any feasible code lies below it can admit many witnesses. For example a single exact-one triple has three maximum masks of codes 3, 5 and 6. The test at most 5 has two witnesses. It violates the zero-or-one promise. Binary search with an ordinary SAT oracle would work. That would assume the very decision power under investigation.

## 3. Small weights from exchanges

For a canonical mask give each coordinate one of three statuses according to $S_U$. It is always zero, always one, or free to take both values. Given two distinct maximum masks $U,V$, remove coordinates fixed to the **same** value in both families, substituting these values in every group. In the graph of remaining coordinates join two if they occur together in a group. This is an analysis of a pair of unknown masks. The weight construction below never requests this pair.

**Exchange lemma.** If $D$ is a component of this graph, interchange the two masks' restrictions on $D$. Both resulting masks are canonical and maximum.

**Proof.** After substitution, every group involves at most one component. In either family the remaining solutions factor exactly over components. Indeed each family is specified solely by the original equations, the common fixed values and the coordinate bans of its own mask. Every tuple of allowed component solutions therefore gives a full solution. The interchange cannot release a common fixed one. In any group containing it, every competing position is banned in both masks. An isolated bit can only be fixed to one by a pin. Common zeros remain banned. Swapping a component preserves feasibility and the two-position limit. Each supported bit can still be realized using its old local witness and arbitrary feasible choices elsewhere, so the two masks are canonical. The product of the two families' sizes is unchanged. Neither can exceed the common maximum size. Hence both must still attain it. $\square$

Here and below the difference vector uses ordinary integer subtraction. Suppose we can list, in polynomial time from the input alone, a set $\mathcal D$ of $M$ nonzero vectors with entries in $\{-1,0,1\}$. Assume that for every distinct $U,V\in\mathcal M$ some component with different support supplies a listed vector, up to sign, of the form

$$
\delta=(\mathbf 1_U-\mathbf 1_V)|_D
$$

extended by zeros outside $D$. Extra vectors are harmless. It is enough to list possible **changes**, even if the full set of pairs is exponential.

**Theorem.** Under this hypothesis one can deterministically construct weights $1\le w_i\le M+1$ with a unique minimum on $\mathcal M$, in polynomial time. After generating the list, the remaining work is polynomial in $N+M$.

Group each vector by its last nonzero coordinate. Assign weights in increasing coordinate order. At step $i$, each vector in group $i$ forbids exactly one integer,

$$
w_i=-\frac{\sum_{j<i}\delta_j w_j}{\delta_i}.
$$

Choose the smallest positive integer through $M+1$ that is not forbidden. There are at most $M$ forbidden integers. Future choices cannot affect any vector already handled. Thus $w\cdot\delta\ne0$ on the list.

If $U,V$ tied for minimum, swap a listed component. The scores of the two resulting maxima change by $-w\cdot\delta$ and $+w\cdot\delta$. One strictly improves, a contradiction. The total mask score is at most $N(M+1)$. This is a polynomial range even for exponentially many maximizing masks. $\square$

**An explicit version with no list supplied.** Fix a constant $k$. List every nonzero signed vector with at most $k$ nonzeros. There are at most

$$
\sum_{j=1}^k 2^j\binom Nj
$$

such vectors. This works whenever every pair of distinct maxima has some exchange component on which at most $k$ supported bits differ and at least one differs. Components themselves may be much larger. The algorithm does not need to recognize this promise. Its proof of correctness depends on the promise.

For a bounded-degree input graph, another sufficient condition is that an exchange component with a difference has $O(\log N)$ vertices. Generate connected sets up to that size by walks starting at every vertex. A walk around a spanning tree visits a set of size $s$ in $2(s-1)$ steps. At degree at most a fixed $\Delta$, at most $N\Delta^{2(s-1)}$ such walks are needed at that length. Try all $3^s$ signed patterns on each visited set, discarding zero. This too is polynomial for a fixed logarithmic bound.

## 4. Two applications, including the example that broke the previous proof

**Independent triples.** For $r$ disjoint exact-one triples a maximum mask retains two positions in every triple. The $3^r$ ties caused the previous explicit list certificate to fail. Simply use weights 1, 2 and 3 within each triple. Keeping the first two positions in every group is the unique minimum, and we can actually write down this winner in linear time. Its uniqueness follows from separate minimization in each triple.

**A connected system.** Take a bit $s$, and for each $i=1,\ldots,r$ impose

$$
E(a_i,b_i,c_i),\qquad E(s,a_i,z_i).
$$

Add two more groups $E(s,p_j,q_j)$ for $j=1,2$. Here $E$ means exactly one, and only displayed repeated names are shared.

* With $s=0$ a maximum description keeps two winners per first triple, with $z_i=1-a_i$, and both choices in each extra group. This gives $2^{r+2}$ solutions per description.
* With $s=1$ we have $a_i=z_i=0$, leaving at most $2^r$ solutions.
* If $s$ varies, each extra group can support at most one of $p_j,q_j$ alongside $s$. Once $s$ is fixed in such a family those extra groups have no remaining choice. Each first triple contributes at most two options and determines $z_i$ with $s$. Thus at most $2^{r+1}$ solutions occur.

Consequently every maximum has $s=0$. To attain $2^{r+2}$ it must use the two free extra groups and all combinations of its two permitted winners per triple. There are exactly $3^r$ maximizing masks. On any pair of them, removing the common fixed $s$ leaves components of size at most four. Section 3 therefore gives polynomial-range isolation on this connected input family. For this particular example direct minimization of the three local masks also recovers a winner.

## 5. A counterproof for one fixed small-range score

Can the same polynomial-range score on $N$ labeled mask bits work for every exact-one system, without inspecting the equations? No. In fact a score that works for all systems of the following size must have at least $2^{m-1}$ different values. The argument covers nonlinear scores too.

Use $N=6m+2$ coordinates. Fix $Z=0,T=1$ via $E(Z,Z,T)$. For each $i$ impose

$$
E(x_i,\bar x_i,Z),\qquad
E(x_i,a_i,b_i),\qquad E(\bar x_i,c_i,d_i).
$$

For each word $x$, let $U_x$ be the support of the family obtained by fixing that word and allowing every remaining choice. Each index has exactly one free pair. Thus $U_x$ is canonical of dimension $m$. Different words yield different supports because exactly one of the two input literals is included for each index.

For any two distinct **even-parity** words $x,y$, we can select equations on these same coordinates so the maximum masks are exactly $U_x,U_y$. Pin the agreement coordinates to their common values using $E(v,Z,Z)$ on the appropriate literal. On the differing indices link consecutive bits by equality or complementation as prescribed by $x$, via $E(v,\bar u,Z)$ or $E(v,u,Z)$. Both words satisfy the links, and fixing one differing bit determines all others. These equations add no coordinates. The two fixed-word families are unchanged. There are always $m-h$ pins and $h-1$ links, where $h$ is the number of differing indices.

If a mask admits both words, at each differing index both $x_i$ and $\bar x_i$ vary. Each of their two associated groups therefore leaves at most one alternative alongside the input literal. Once a word is fixed there is no free pair at those indices. At Hamming distance $h\ge2$ such a mixed mask covers at most $2^{m-h+1}<2^m$ solutions. Within a single word, only the full family attains $2^m$ and its canonical mask is unique. This proves the two-maxima claim.

A single fixed score must therefore distinguish every pair in $\{U_x:x\text{ has even parity}\}$. There are $2^{m-1}$ such words. The same labeling, number of coordinates and group count can be used in every comparison. This lower bound is for a single equation-independent score on the Boolean coordinates. It does not rule out choosing a score after inspecting the equations, producing several scores, or exploiting extra coordinates in a different representation.

## 6. What has and has not been isolated

Small exchanges provide an actual positive theorem with polynomially many score levels. Exponentially many maximizers alone never disproved deterministic isolation. Conversely, the last example shows why a fixed short-range formula on the bits cannot suffice. Taking $y$ to be the bitwise complement of $x$ for even $m$ also defeats any constant change-size bound. Only two maximum masks exist, so a swap that changes a maximum must exchange their entire difference.

The [companion reduction](isolation_reduction.md) addresses algorithms allowed to inspect all the equations. It proves the exact cost of returning a winner or a fully selective test, and specifies the distinct open question about constructing small weights. The proofs are mathematical drafts, without a claim of novelty or a formal machine verification.

**Context.** The large-weight observation and the distinction from bounded weights are classical. See [Agrawal, Gurjar and Thierauf on isolation](https://eccc.weizmann.ac.il/report/2020/098/). The [previous note](hidden_support.md) gives the probabilistic isolation proof. The exchange argument here uses the project’s canonical supports and counts of independent components.
