# A common comparison theorem for the two projects

[Audit verdict](joint_proof_audit.md) · [Sources](joint_audit_sources.md)

This is a mathematical synthesis of the project's encodings and standard counting arguments. It is not a new solver or a claim of priority.

## 1. A verifier can be represented without changing its count

Let $V(x,w)$ be a fixed deterministic polynomial-time verifier on exactly $m=m(|x|)$ witness bits. Use a canonical padding convention if strings have different lengths. Write $s(x)=|\{w:V(x,w)=1\}|$. A polynomial-time construction gives an explicit three-symbol Sudoku strip with exactly $s(x)$ completions.

**Circuit.** Unroll the time-bounded verifier into a Boolean circuit with input $x$ fixed and $w$ free. Store a full configuration at each tick and compute the next deterministically, holding the final configuration after halt. A polynomial number of polynomial-size configurations and transitions suffices. Each input string has exactly one history. Equivalently start with a Boolean circuit and use its gate values. Reduce gates to bounded fan-in.

**Positive exact-one triples.** Let $E(a,b,c)$ mean the ordinary integer sum is one on Boolean variables. Use $E(F,F,T)$ and $E(z,\bar z,F)$ for constants and complements. Include a complement equation even for unused witness bits, so every assignment is counted. Pin fixed inputs and the accepting output by $E(z,F,F)$ for one or $E(\bar z,F,F)$ for zero.

For every gate use a flag for each allowed input/output tuple. Require exactly one flag and equate each wire bit to the sum of flags whose tuple gives one at that position. Implement a sum with a binary tree. For parent $u=a+b$ use $E(a,b,\bar u)$, with a complement equation for $u$. Use $T$ as root for normalization. For an equality to a singleton use a zero second child. Force zero for an empty sum. The normalization makes every partial sum Boolean. A valid gate assignment determines one tuple and all auxiliary values and conversely. Repeated inputs agree because they refer to the same variable. Thus the construction has exactly one extension per accepting witness, including when there are no accepting witnesses.

**Sudoku.** Use [the strip theorem, section 1](sudoku/strip_theorem.md) with the outside clues intact. Each source bit is readable on a source edge. Two-color paths and twin splitters are determined by the incoming signal. The two clause vertices have exactly the three rows in the archived table, one per winning position. The completion of the rest of the Latin template is chosen once in polynomial time by matchings, then fixed as clues. It is not a further witness choice. The square-box embedding gives one completed grid per source assignment. For shore size $q$ it writes $q^4$ cells, polynomial in the original input. This reasoning uses only the one-to-one part of that proof. The optional removal of outside bands and projections preserving only existence would not suffice.

Consequently the exact count problem on this subclass represents every #P count. It is itself in #P by a canonical fixed-length encoding of each grid and a polynomial verifier. The construction also allows prescribed easy counts. To count $t$ strings use a long enough binary register and accept exactly integers less than $t$.

## 2. Put the two decisions in the same coordinates

For each pair of boards let $A,B$ be their counts and use the test $A>B$.

**Existence.** For the verifier above, make a first circuit that accepts a two-bit tag in three possible ways with a valid witness, and the fourth tag with just the all-zero witness. The count is $3s+1$. A second circuit accepts exactly two strings. If $s=0$ the counts are 1 and 2. If $s\ge1$ the first is at least 4 and the second 2. This proves the relative-margin reduction even with two nonempty boards. For ordinary existence alone a single count $s$ suffices.

**Quantum.** Use $C$ over H, X, CX and CCX on zero input with measured output $o$ and probability $p$ of one. The real gate alphabet is universal with the usual extra wires and bounded-error slack. By the [observable compilation](cancellation_geometry_v67_proof.md),

$$
1-2p=\langle 0|C^\dagger Z_o C|0\rangle
=2^{-h/2}\sum_{u\in\{0,1\}^v}(-1)^{F(u)} .
$$

Conjugating a target flip by H gives a diagonal gate with sign monomial of degree at most three. A Hadamard between bits $a,b$ contributes $(-1)^{ab}/\sqrt2$. Fix the two endpoints and sum over free bits. The mirrored observable has even Hadamard count $h$. Polynomial-time construction of the cubic $F$ does not evaluate its sum. Keep every free bit in the declared domain, including those absent from simplified monomials.

Compile the predicate $F=1$ into the first strip and $F=0$ into the second. These have counts

$$
A+B=2^v,\qquad A-B=2^{h/2}(2p-1).
$$

Hence $p\ge2/3$ implies $A>B$ and $p\le1/3$ implies $A<B$. Keeping the originating gate list and normalization with the pair specifies the promise. No test for whether a bare pair arose this way is needed.

For estimates with $|\widehat A-A|\le\epsilon A$ and $|\widehat B-B|\le\epsilon B$, the error on their difference is bounded by $\epsilon(A+B)$. That guarantee alone resolves the sign when $\epsilon<|A-B|/(A+B)$. With a smaller margin, the allowed errors can produce a tie or reversal. Correlated error estimates or direct evaluation of the sign may do better. The archived [memory family](memory_test.md) has a reduced core on $4n-4$ bits with divisor $2^{3n-2}$. The ratio is $2^{-(n-2)}|2p-1|$, exponentially small in the number of leaves. Our count encoding has polynomial size in that parameter. A universal inverse-polynomial lower bound on this ratio therefore fails for those outputs.

The construction uses different promises on the same comparison. For complete precision define a single task with inputs of two source types, a verifier instance or a promised circuit. Construct the pair as above with the source available. **A uniform polynomial-time algorithm for this task is equivalent to both P = NP and deterministic polynomial-time solution of the project's quantum circuit promise problem.** Forward, apply the reductions. Backward, use the source type and its decider. The reverse argument is deliberately elementary. It shows that making one task out of two does not in itself simplify the decision. The promise solver implies P = BQP on languages by uniform circuit generation and the inclusion of deterministic classical computation. We make no converse assumption about an arbitrary language equality settling all promise problems.

## 3. Relative comparison

**Theorem.** There is a deterministic polynomial-time comparator for all strip pairs with positive total and larger count at least twice the smaller if and only if P = NP.

Section 2 proves the forward direction. Here is a direct proof of the reverse using a hashing argument. It avoids assuming that P = NP provides exact counting.

Let $S$ be the set of encodings of completions, each of length $n\ge1$. Pad to the same length with required zeros for the two boards. If P = NP, emptiness is decidable in polynomial time. Handle zero cases first. For a nonempty set use

$$
k=8(n+1),\qquad N=nk,\qquad t=N+1,\qquad U=S^k\subseteq\{0,1\}^{N}.
$$

For each $m=0,\dots,N+1$ ask whether there exist $t$ binary linear maps from $N$ bits to $m$ bits such that **each element of $U$ is isolated by at least one map**. Isolation means no different element in $U$ has that same image under the map. Different elements can use different maps.

* This is decidable in polynomial time under P = NP. Given the matrices, failure has an NP witness consisting of $x\in U$ and one distinct-from-$x$ collision partner in $U$ for each matrix. Under P = NP we can decide failure and hence success in P. Guessing matrices and testing success is then in NP and therefore in P. The matrices, witnesses and number of queries have polynomial length.
* If $|U|\le2^{m-1}$ such a list exists. For fixed distinct strings the collision probability of a uniformly random binary matrix is $2^{-m}$. For a fixed element the union bound gives collision probability at most $1/2$ per matrix. For $t$ independent matrices the probability that any element is missed is at most $2^N2^{-t}<1$. This proves existence only. The preceding decision procedure is deterministic under the assumption.
* If such a list exists, then $|U|\le t2^m$. Each isolated element can be assigned a distinct pair of matrix index and image.

Let $m_S$ be the smallest successful width, which exists by $N+1$. Then

$$
\log_2 |U|-\log_2 t\ \le\ m_S\ \le\ \log_2 |U|+2 .
$$

For $|S_1|\ge2|S_2|>0$ this implies

$$
m_{S_1}-m_{S_2}\ \ge\ k-\log_2 t-2>0 .
$$

The last inequality follows from $4(8n(n+1)+1)<2^{8(n+1)}$ for $n\ge1$, directly at one and by growth thereafter. Compare the integer widths. The reverse inequality follows by exchanging the boards. No logarithms need to be computed. This proves the theorem.

The same argument works for a specified inverse-polynomial relative gap by increasing the tensor power polynomially until the log separation exceeds $\log_2(nk+1)+2$. For example, if $|S_1|\ge(1+1/d)|S_2|$ with a known positive integer $d$ polynomial in input length, take $k=8d(n+d+1)$. Then $(1+1/d)^d\ge2$ and $2^{8(n+d+1)}>4(nk+1)$. This reasoning supplies no polynomial choice for the exponentially small ratios in section 2.

## 4. What strengthening the comparison would cost

**No relative promise.** Suppose we can compare any two strip counts. For an $m$-bit verifier compare the strip for $s$ with one for a chosen threshold $t$ from section 1. Binary search on $0,\ldots,2^m$ gives $s$ exactly in $O(m+1)$ calls. Conversely exact counts suffice. Thus removing the promise altogether asks for the power to compute every #P function in polynomial time. The audit gives no proof that either desired equality requires such a result.

**A change of representation.** An arbitrary relative-margin strip comparison can be viewed as a classical randomized computation with postselection. Choose a board fairly and guess a common-length string uniformly, accepting it for conditioning only if it is a valid padded completion of the selected board. The conditional probability of the first board is $A/(A+B)$. Conversely a classical random-bit computation conditioned on a positive-probability event produces two counts, the numbers of retained strings yielding its two possible answers. Section 1 encodes both. The same factor-two promise is precisely the $2/3$ versus $1/3$ gap after conditioning. Conditioning on a rare event is a mathematical model, not an efficient rejection sampler.

So a general polynomial, answer-preserving translation of promised quantum circuit value into **arbitrary relative-margin** pairs would itself put that promise problem in classical polynomial-time computation with postselection, and conversely with the same promise convention. This is an additional unproved simulation claim. It does not follow by changing the normalization on an existing pair. The known oracle separation of BQP from the polynomial hierarchy gives a limit on black-box arguments here. Indeed, without any collapse assumption the isolation test in section 3 has an existential block of matrix bits followed by a universal block excluding collisions. A polynomial-time machine with this second-level oracle can compare the widths. This remains a fixed level of the polynomial hierarchy relative to the verifier oracle. That separation precludes a translation valid relative to all oracles with oracle-verifiable counted predicates. It does not preclude exploiting the explicit gates here.

## Background

* [Cook, The P versus NP problem](https://www.claymath.org/wp-content/uploads/2022/06/pvsnp.pdf) gives the verifier and completeness background.
* [Aharonov on the gate set](https://arxiv.org/abs/quant-ph/0301040) and [Montanaro on low-degree polynomials](https://arxiv.org/abs/1607.08473) give the quantum background.
* [Approximate counting lecture notes](https://www.cs.cmu.edu/~odonnell/complexity/docs/lecture6-abridged.pdf) give context for the hashing proof. Section 3 spells out the deterministic implication needed here.
* [Aaronson and Arkhipov on classical postselection](https://toc.cs.uchicago.edu/articles/v009a004/v009a004.pdf) and [Raz and Tal on oracle separation](https://par.nsf.gov/servlets/purl/10121211) give context for section 4.
