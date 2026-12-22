# What would deterministic isolation prove?

13 December 2026 · [Scoring and exchange theorem](maximum_isolation.md) · [Earlier proof](hidden_support.md) · [Sudoku reduction](strip_theorem.md)

**Theorem.** Each of the following uniform deterministic polynomial-time algorithms exists if and only if P = NP.

1. On every solvable instance, return one canonical description of greatest dimension.
2. On every solvable instance, produce a polynomial-time test accepting one such description and rejecting all other descriptions, including those of smaller dimension.

This holds for positive exact-one triples and for the project's three-symbol generalized Sudoku strips. It holds even if a completion is supplied and **every maximum description contains that very completion**. There is no need to find any other completion to perform the decision reduction. The test in part 2 receives no optimal dimension. Section 5 treats weaker meanings of isolation separately.

We use the [existing verifier](hidden_support.md#2-a-canonical-certificate-that-can-stand-for-exponentially-many-solutions). A mask $U$ bans bits outside $U$, leaves at most two positions in each group, and permits at least one solution. Canonical means that $U$ is exactly the union of the supports of these solutions. Their number is $2^{d(U)}$, obtained by propagating forced values and counting the unpinned components of the complement graph. The verifier computes $d(U)$ in polynomial time. Maximum always means greatest dimension.

## 1. A graph whose independent sets measure the dimension exactly

Let $G$ be any finite simple graph. Use a bit $x_v$ at each vertex, with one private bit $z_{uv}$ for each edge. Write $E$ for exactly one. Impose

$$
E(x_u,x_v,z_{uv})\qquad(uv\in E(G)).
$$

The solutions are independent sets, with $z_{uv}=1-x_u-x_v$. A completion $g$ is known immediately. Set all vertex bits to zero and all private bits to one. Isolated vertices may be kept as free bits. The hardness construction below has no isolates.

**Lemma.** Writing $\alpha(G)$ for the largest size of an independent set, we have

$$
\max_U d(U) = \max_{U:\ g\in S_U} d(U) = \alpha(G).
$$

**Lower bound.** For any independent set $A$, allow all subsets of $A$ as assignments of the selected vertices. The support $U_A$ contains every private bit and exactly the vertex bits of $A$. Each edge sees at most one allowed endpoint. The family has exactly $2^{|A|}$ members, contains $g$ and has canonical support. In fact these are all the admissible canonical masks containing $g$. Such a mask must retain every private bit, so it cannot retain both endpoints of an edge.

**Upper bound.** In an arbitrary admissible family, every free component contains a variable vertex bit. Here a variable vertex bit means one that takes both values. A varying private bit requires a varying endpoint in its own group, and the two lie in the same component. Pick one varying vertex per free component. Two picked vertices cannot share an edge. If they did, both endpoint positions would be supported, forcing the private bit to zero and making the endpoints complements within a single component. The picked vertices form an independent set of size $d(U)$. This proves both equalities. $\square$

**No extra ties under a simple condition.** Suppose no two maximum independent sets of $G$ differ by removing one vertex and inserting one vertex. Then the maximum canonical masks are *exactly* the $U_A$ for maximum independent sets $A$.

Indeed, in a maximum mask, a component with two varying vertex bits would allow two different choices of its representative while all other representatives stayed fixed. Both choices would be maximum independent sets, violating the condition. Thus each free component contains exactly one varying vertex bit. No vertex bit can be fixed to one, since it would be nonadjacent to every varying vertex and could be added to the representatives, exceeding $\alpha(G)$. All remaining vertex bits are zero. Each varying vertex can now be chosen independently, and the edges determine all private bits. The mask is $U_A$. $\square$

### A positive algorithm beyond independent triples

When $G$ is bipartite we can **return a winner** in polynomial time. This gives a class with no imposed bound on the number of tied masks or on the size of connected components.

Start with an empty matching between the left side $L$ and right side $R$. From unmatched left vertices traverse unmatched edges left to right and matched edges right to left. When an unmatched right vertex is reached, flip the alternating path to grow the matching by one and repeat. There are at most $|V|$ increases, each found by a graph search with fixed ordering.

At termination let $Z$ be the reached vertices. The set $(L\setminus Z)\cup(R\cap Z)$ covers every edge. Every neighbor of a reached left vertex is reached, including its matched neighbor if present. Both ends of a matched edge are reached together or neither is reached. No unmatched vertex lies in this cover. Hence its size equals the matching size, a lower bound on every vertex cover. Its complement is a maximum independent set $A$. Output $U_A$ by the lemma. If a score is desired, Hamming distance from this mask gives a unique zero with range $0,\ldots,N$.

For instance a disjoint union of $r$ edges gives exactly the $3^r$ tied descriptions of the earlier proof. The algorithm works just as well on connected bipartite graphs. The reduction to Sudoku below carries the returned description over when the construction map is available.

## 2. Encoding all satisfying assignments among the maxima

We construct a graph from any Boolean circuit $F(w)$ using only polynomial work. Include a block for each input bit, one for each gate of fan-in at most two, and a final block requiring the output to be one. A block offers all allowed local assignments to its wires. Input blocks offer both values, gate blocks offer their truth-table rows, and the last block offers only output one. Include even unused inputs. Call the number of blocks $K$. We may insert a buffer gate to ensure $K\ge2$.

Start with one vertex per option. Connect distinct options in the same block, and connect options assigning opposite values to any shared wire. An independent set takes at most one per block. It reaches size $K$ precisely by choosing a consistent accepting computation. Given $w$ the gate values are determined, so the size-$K$ sets are in bijection with the satisfying inputs.

Now make two changes.

* Replace every option by **two nonadjacent copies** with identical neighbors. Replace each old edge by all four cross edges. A maximum set within this part contains both copies of any option it uses, since the other copy could always be added.
* Add a set $B$ of $2K-1$ mutually nonadjacent vertices. Connect every vertex of $B$ to every option copy.

Every nonempty independent set stays on one side. If $F$ is unsatisfiable the option side has size at most $2K-2$, so $B$ is the unique maximum. If $F$ is satisfiable the maximum size is $2K$, and all maximum sets consist of both copies of the options of an accepting computation. Distinct such sets cannot differ by a single vertex replacement because each changed option loses both copies.

Apply section 1. The no-extra-ties condition holds in both cases. The outcome is exact.

| Circuit | Greatest dimension | All maximizing masks |
|---|---:|---|
| No satisfying input | $2K-1$ | Just $U_B$ |
| At least one satisfying input | $2K$ | One $U_{A(w)}$ per satisfying input $w$ |

Here $A(w)$ contains both copies of the options selected by evaluating $F$ at $w$. We can compute $U_B$, the common completion $g$, and $U_{A(w)}$ for any proposed satisfying $w$ in polynomial time. No search over inputs is used in building the instance. Even the smaller fallback family contains $2^{2K-1}$ completions.

**Why duplicate the options?** On a single edge, besides the two masks allowing the private bit and one endpoint, a third maximum mask trades the two endpoints. Without the condition in section 1, counting only independent sets would miss this possibility. The duplication and the strict one-unit gap eliminate it.

## 3. Why the Sudoku translation preserves the optimization

A bijection on solutions alone would be insufficient. We use two additional facts about [the strip construction, sections 1 and 2](strip_theorem.md).

* Each Boolean variable is readable on a source edge. Each clause has a three-color cell whose color identifies the winning position in the clause.
* After the forced clues are substituted, every placement is a source bit, its complement or a constant on solutions. The nonbinary equations after the wire identifications are copies of the source triples. This follows from the two-color paths and splitter identities, and the identities $F_1=x,F_2=y,F_0=z$ at the clause cell for $E(x,y,z)$.

Given any admissible grid family, take the union of its decoded Boolean supports. It retains at most two positions in each source triple by the clause cell. Its Boolean mask is canonical because each retained position has a witness, and the corresponding Boolean family contains every decoded grid. Thus grid dimension cannot exceed the source optimum.

Conversely, take any admissible canonical Boolean family. The union of the placements in its encoded grids retains at most two positions per group by the second fact. It allows no further grid because its source edges forbid each banned Boolean bit from being one. It is canonical and has exactly the original number of solutions. One can compute this union from the possible values of each Boolean bit using the placement identities. Equivalently, encode one baseline solution and one flip of each independent component from that baseline. Those polynomially many grids exhibit every possible placement.

The two optima coincide. At a grid maximum the containment in the first direction must be equality by cardinality and the solution bijection. Canonicalization therefore yields a bijection on maximum masks too. This argument uses the full strip with all clues outside the holes retained. The construction has polynomial size, and the encoding of $g$ is a supplied completion common to every maximum family.

## 4. Proof of the theorem

Suppose we can return a maximum mask. Build the instance and check whether the returned dimension is $2K$. This decides circuit satisfiability. Even if the algorithm requires the correct dimension as an extra input, run it with $2K$ under its polynomial time bound, and accept only a verified mask of that dimension. On an unsatisfiable circuit no such mask exists, regardless of off-promise behavior.

Suppose instead that we obtain the test in part 2 of the theorem. Evaluate it **once**, on the known fallback mask $U_B$ or its grid image. It must accept when $F$ is unsatisfiable, since that mask is then the sole maximum. It must reject when $F$ is satisfiable, since the mask then has smaller dimension. Negating the answer decides circuit satisfiability. This argument also works for a test retaining any nonempty subset of maxima and rejecting every smaller mask.

Conversely if P = NP, the question whether a canonical mask exists with a prescribed prefix and dimension at least $j$ is decidable in polynomial time. A candidate mask is an NP certificate. Find the largest feasible $j$ by scanning down from $N$. Extend the empty prefix one bit at a time, taking zero whenever a feasible extension exists, otherwise taking one. At most $2N+1$ decision calls suffice. Output this mask or a circuit testing equality to it. $\square$

**Corollaries.** The dimension threshold problem is NP-complete. Testing whether a supplied canonical mask is maximum is coNP-complete, since a better mask is a polynomial certificate against it. The reductions already use a known solution and only two adjacent possibilities for the optimal dimension. These lower bounds are about optimizing or recognizing descriptions. On the constructed boards, ordinary completion is immediate.

## 5. Two weaker questions that the theorem does not settle

### A filter permitted to keep smaller masks

Suppose a uniform polynomial-time procedure produces a predicate $P_I$ accepting exactly one maximum mask whenever one exists, with no guarantee at lower dimensions. Equivalently for this discussion it could receive the correct dimension and work only at that dimension. Procedures are polynomially clocked on all inputs.

This is equivalent to deterministic polynomial-time **witness isolation for circuits**. Given a circuit $F$, the desired new circuit accepts a subset of the original satisfying inputs and accepts exactly one if there are any.

* From the mask procedure, first require $F(w)=1$, then test $P_I(U_{A(w)})$ using section 2. Only one satisfying input can pass when there are any. If the procedure wants a dimension, supply $2K$. An unsatisfiable circuit already rejects all inputs by the first check.
* Conversely for each $j=0,\ldots,N$ form a circuit on the mask bits alone verifying canonicity and $d(U)=j$. Apply the circuit procedure separately at each level. On a proposed valid mask use the resulting test for its computed dimension. This keeps exactly one at each occupied level, including the greatest. No guess of the optimum is needed.

The distinction matters. The test can accept $U_B$ in both cases. The simple fallback decision proof no longer works. [Dell, Kabanets, van Melkebeek and Watanabe](https://pages.cs.wisc.edu/~dieter/Papers/isolation-full.pdf) show that even nonuniform deterministic circuit witness isolation implies $\mathrm{NP}\subseteq\mathrm{P/poly}$. This implication by itself does not establish uniform P = NP.

### A unique minimum at an unknown score

Allow an input-dependent polynomial-time integer score in a known range $0,\ldots,\operatorname{poly}(|I|)$, with a unique minimum among maxima. For **general** scores, constructing one is equivalent to constructing a polynomial-range score with a unique minimum among satisfying inputs of any satisfiable circuit.

Use the same two transformations. Pull back the score along $w\mapsto U_{A(w)}$ on satisfying inputs. In reverse, construct a score separately for each dimension verifier and use the one indexed by $d(U)$. Both transformations preserve a polynomial bound. This does not prove an equivalence for linear weights. A linear score on masks can become nonlinear in $w$ when it reads the computation's gate values.

One still needs the minimizing score to turn it into a filter by equality. Given a deterministic polynomial-time zero-versus-one SAT promise solver, one could scan dimensions downward and, within each dimension, scores upward. All tests before the first nonempty test have zero witnesses. The first nonempty test has one. Prefix tests recover it. The verifier uses full gate equivalences so that a mask has just one computation encoding. This is why polynomial numerical range matters to the [previous proof](hidden_support.md). On instances without solutions all tests are empty, provided the score generator is clocked on all inputs with a default bounded score on failure. No such general score construction or promise solver is proved here.

**Scope.** This is a mathematical draft. The fallback argument is related to the minimal-witness argument in [Dell et al., Theorem 3.1](https://pages.cs.wisc.edu/~dieter/Papers/isolation-full.pdf). The graph and strip arguments explain why optimizing the specific descriptions in this project already has that difficulty. No separation of complexity classes or result on quantum simulation follows.
