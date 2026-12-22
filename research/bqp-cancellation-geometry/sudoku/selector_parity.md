# How much can be shared across selector choices?

[A width lower bound for every selector order](selector_width.md) · [Construction](selector_width.py) · [Checks](selector_width_checks.py)

[Rank selection](rank_selection.md) · [Code](selector_parity.py) · [Checks](selector_parity_checks.py) · [Proof status](proof_status.md)

**Research draft for independent review.** The main result is an exponential lower bound for writing down how to obtain a linear contradiction on every selection, even with full use of the constants. The bound concerns sums of products of selector literals. A shared linear computation has a different cost. We can fit and verify its outputs in polynomial time given its transitions. Section 3 gives an exact rank criterion for that cost. The [follow-up](selector_width.md) shows that polynomial width is impossible in general.

## 1. One coefficient by elimination

Use the [previous reduction](rank_selection.md) on binary affine failures. On its core there are $c$ checks on $h$ bits. Check $i$ passes when at least one of $f_{ij}(x)=a_{ij}\cdot x+b_{ij}$, $j=0,1$, vanishes. Write $M(y)x=b(y)$ for the equations chosen by $y\in\{0,1\}^c$. All sums and ranks below are binary unless counting sizes or probabilities.

Let $F(y)$ indicate **exactly one** solution to those equations. This eliminates the determinant completion variables by existence, without taking their parity. The rank selection theorem gives

$$
\text{SAT}\ \Longleftrightarrow\ F\ne 0\text{ somewhere}.
$$

Indeed some consistent selection reaches rank $h$ whenever the core is satisfiable. Conversely any solution on the core lifts. An affine system has zero or a power of two solutions. Thus

$$
F(y)=\bigoplus_{x\in\mathbb F_2^h}\prod_i(1+f_{i,y_i}(x)).
$$

**Product probe.** In each selector position pin left, pin right or sum over both. To get the XOR of $F$ on the resulting box, impose respectively

$$
f_{i0}=0,\qquad f_{i1}=0,\qquad f_{i0}+f_{i1}=1.
$$

Return one exactly when this new system has a unique solution. To prove the rule, exchange the finite sums and distribute the product. At a free position the two indicators add to $f_{i0}+f_{i1}$. Count parity again. This covers all nonzero local binary weight pairs. A zero pair kills the sum. The empty system on zero bits gives one.

A hit gives a satisfying word immediately. For each free position take the factor vanishing there. This particular selection may have smaller rank. If full rank is wanted, successively pin a free bit to the unique half with odd parity. Even parity alone cannot certify impossibility.

In the unique multilinear representation $F(y)=\sum_S d_S\prod_{i\in S}y_i$, $d_S$ is the parity on the box free on $S$ and pinned left elsewhere. A monomial indexed by $T\subseteq S$ contributes $2^{|S|-|T|}$ copies, odd only for $T=S$. Other terms vanish. Each requested coefficient is therefore polynomial-time computable. This argument gives no polynomial bound on how many to request.

## 2. A lower bound using all the input data

Every selection of an impossible input has a linear contradiction. Stack the selected augmented rows $r_{ij}=(a_{ij},b_{ij})$ in $R(y)$ and put $e=(0,\dots,0,1)$. A **contradiction rule** chooses a binary vector $w(y)$ satisfying

$$
w(y)^\top R(y)=e\quad\text{for every }y. \tag{1}
$$

Such a function exists exactly on impossible inputs, by elimination for each $y$. Its values can already be computed one at a time. The proof obligation is simultaneous validity.

**Theorem.** For every sufficiently large $n$ there are impossible inputs of $4n$ checks on $n$ bits for which, even after core reduction, every rule (1) has degree at least $\lfloor n/16\rfloor$ in some output. Any expression for the outputs by XORs of products of literals $y_i,1+y_i$ uses $2^{\Omega(n)}$ distinct products. A product can feed any number of outputs. Constants, order, and all products may be chosen after inspecting the entire input. This is an expansion bound. It leaves open the cost of sharing intermediate computations.

### Local independence survives reduction

Put $g=\lfloor n/16\rfloor$. Draw all linear masks and constants independently and uniformly. The expected number of solutions is $2^n(3/4)^{4n}=(81/128)^n$. The probability that any set of at most $g$ checks has a dependence among its paired masks is at most

$$
2^{-n}\sum_{j=1}^g {4n\choose j}3^j
\le 2^{-n}g(12\mathrm e n/g)^g=o(1).
$$

Each used pair contributes one of three nonempty combinations. A fixed nonempty sum is uniform. The last bound uses the increasing function $(12\mathrm e n/t)^t$ up to $g$, and $\log_2(192\mathrm e)/16<1$. A union bound proves existence. Retain an impossible core. Restriction to its pivot columns is injective on the retained mask span, so every set of at most $g$ retained pairs still has all its $2j$ masks independent. There must be more than $g$ retained checks, since otherwise all selected equations would be simultaneously solvable. No random procedure is assumed in the lower bound.

### Degree

In the following argument we only require linear independence of the **augmented** rows in any set of at most $g$ pairs. Suppose (1) has maximum multilinear degree $d<g$. Let $u_{i,S}$ denote the coefficient of monomial $S$ in $w_i$. Recall $r_i(y)=r_{i0}+y_i(r_{i0}+r_{i1})$.

For $|T|=d+1$, the coefficient of $T$ in (1) gives

$$
\sum_{i\in T}u_{i,T\setminus\{i\}}(r_{i0}+r_{i1})=0.
$$

Independence forces every displayed coefficient to vanish. Thus every degree-$d$ term in $w_i$ contains $i$. For $d=0$ this already contradicts (1). For $d>0$, compare coefficients at $|T|=d$. Terms with $i\notin T$ vanish by the preceding conclusion. Using $y_i^2=y_i$ gives

$$
\sum_{i\in T}\left[u_{i,T}r_{i1}+u_{i,T\setminus\{i\}}(r_{i0}+r_{i1})\right]=0.
$$

Independence now kills every remaining top term, a contradiction.

### Number of products

First simplify repeated or inconsistent literals within each product. Fix a uniformly random set of $p=\lfloor g/2\rfloor$ selector bits to independent uniform values. Project $\mathbb F_2^{h+1}$ onto the quotient by the span of the $p$ selected rows. The target $e$ remains nonzero by independence of the pinned linear masks. Any $g-p$ remaining pairs stay independent in this quotient by the same local independence. The pinned contributions disappear. The degree proof works for every nonzero constant target. Hence the restricted outputs on the remaining checks must still have maximum degree at least $g-p$.

A product of length $L\ge g-p$ survives with probability at most

$$
(1-L/(2c))^p\le \exp[-p(g-p)/(2c)].
$$

Indeed its survival probability is the mean of the products of $p$ distinct weights sampled without replacement, with $L$ weights equal to $1/2$ and the rest one. This is at most the $p$-th power of their mean. To see the inequality, average a largest and a smallest weight repeatedly. This preserves their sum and increases or preserves their product, so the elementary symmetric sum cannot decrease. The weights converge to equality.

Some such long product must survive every restriction or the degree would be too small. A union bound gives at least $\exp[p(g-p)/(2c)]$ products, exponential since $c\le4n$. This also bounds decision trees querying individual selector bits and returning constant contradiction vectors at leaves, by expanding their paths. It gives no lower bound for arbitrary circuits, arbitrary signed-flat certificates or the P versus NP problem.

## 3. A specific test for sharing

Choose a selector order. Start with a binary row state $s_0$ of width $W$. At step $i$ multiply it by one of two supplied $W\times W$ matrices according to $y_i$. At the end use a linear output map to produce the entire vector $w(y)$. Equivalently this is a read-once ordered algebraic branching program with vector output. A product of many literals can have high degree, and even $\prod_i(1+y_i)$ has exponentially many multilinear monomials despite width one. The expansion theorem alone cannot price this model.

**Fitting theorem.** Given the start and transitions, one can find a linear output map satisfying (1), or certify that none works for those transitions, in deterministic polynomial time in $c,h,W$.

For each column $j$ of $R$ separately keep a lifted state consisting of a constant one, the current state $s$, and $c$ copies of $s$ scaled by $R_{ij}(y)$ for processed positions $i$, with zeroes for future positions. For each of the two bit values the transition is linear. Update all processed copies by the same matrix and form the new copy by multiplying the updated state by the chosen row bit. Keep only a basis of the reachable span after each step. The union of both images of the previous basis spans exactly the next reachable span. Dimension never exceeds $1+(c+1)W$.

Write $o_i$ for the unknown output mask of $w_i$. On every final basis vector, impose that the sum of the scalar products of copy $i$ with $o_i$ equals the constant coordinate times $e_j$. These are linear constraints on the **same** output masks for all columns. Linearity makes them equivalent to (1) on every selector string. Solve jointly. The function `fit_contradiction` implements this test. Failure only rules out the supplied machine.

**Exact width criterion.** For a proposed rule and a cut after $t$ bits, make the matrix

$$
H_t[u,(v,i)]=w_i(uv)
$$

with prefixes $u$ as rows and suffix-output pairs $(v,i)$ as columns. In a fixed order the minimum width computing this rule is $\max_t\operatorname{rank}_{\mathbb F_2}H_t$. The forward inequality follows by factoring through the state after $u$. Conversely take a basis of the residual vector functions at each cut. Restricting the next bit to either value sends their span linearly into the next span. These maps give the transitions, padded with zeros as needed, and at the end evaluate the remaining output vectors. This is an existence proof with potentially exponential tables.

**A way to test a cut without choosing a rule first.** For each prefix $u$ let $A_u$ be the affine space of rows $q=(q(v,i))_{v,i}$ satisfying $\sum_i q(v,i)r_i(uv)=e$ for each suffix $v$. The minimum rank at this one cut, over all valid rules, is the least dimension of a linear subspace meeting every $A_u$. Indeed the rows of any valid matrix span such a subspace. In reverse choose one point of intersection for each prefix. This gives a valid rule because the prefix rows have no other constraints. A lower bound here applies even if the rule is designed specifically for this cut. Small ranks achieved separately at different cuts need not come from the same rule.

**Original research question.** The [follow-up proof draft](selector_width.md) rules out the universal bound with a different family. The question for the locally independent examples remains open. Use the locally independent impossible systems of Section 2 as a stress test. Can one force a large cut rank for **every** rule in **every** order? A lower bound for a particular elimination rule or a single order would leave alternatives open. Conversely, a polynomial upper bound needs one rule and order per impossible input. To get a decision algorithm one must also generate a sufficient set of transitions in polynomial total time on every input. Verification is already paid for. Existence alone gives certificates. The target differs from [pairwise projection](factored_audit.md) because the internal states need not be affine clauses. No bound on the full greedy history, P = NP, or P = BQP follows.

## 4. Two shortcuts that need care

### Lists chosen from linear masks alone

There are $k$ independent blocks of two bits $x,z$. A check forbidding point $(a,b)$ has factors $1+x+a,1+z+b$. In each block the impossible version forbids all four points. A satisfiable version has a survivor $t$ and forbids the other three points in any order, then repeats the first. All ordered linear masks are fixed. Every block remains in the core because only all four checks realize its full deficit two. Deficits add across blocks.

At the survivor each of the three probe modes rejects exactly one of the three nonzero differences $(a,b)+t$, respectively $(0,1),(1,0),(1,1)$. For any three prescribed modes at most two of six permutations avoid all three rejections. With distinct modes these are the two derangements. With two equal modes the corresponding forbidden difference must occupy the third position, and with all equal none works. The fourth check cannot increase the number. Every probe solution must be the survivor. Therefore a fixed probe hits at most a $3^{-k}$ fraction of the independent choices of permutations, even for fixed survivors. At least $3^k$ probes are needed for a hitting list chosen from the masks alone.

The same bound holds on the all-zero transcript for a deterministic algorithm receiving only the masks and probe bits. An unhit satisfiable instance gives the same transcript as the impossible one. The result does not bind an algorithm that reads constants or intermediate elimination data. Indeed these blocks are easy when the constants are visible.

### Linking disjoint pairs of selector bits

Allow pins and equalities or complement relations between disjoint pairs of selector positions. Asking whether any allowed selector has $F=1$ already encodes arbitrary 3-SAT. The number of such selectors equals the satisfying count in the following construction, so a parity query returns that count modulo two. This does not equate parity with existence.

Use disjoint homogeneous blocks with variables $z_1,\ldots,z_k,t$, $k\ge3$. Subscripts wrap around. Each block has $k$ cycle checks and two checks $(t,t+z_1),(t,t+z_2)$ pinned left. The pins contribute exactly the $t$ direction. The underlying input always has the all-zero solution.

* A clause block uses $k=3$ and options $(z_i,z_i+z_{i+1})$. The cycle determinant is $1+\prod_i y_i$ by the two possible permutations. This forbids exactly the all-one selector triple for full rank.
* A variable block uses $k$ equal to the larger of three and its number of occurrences, with options $(z_i,z_{i+1})$. Full rank requires all left or all right. A mixed cycle has an adjacent right then left, repeating a row.

Tie each clause slot to its own variable slot, complementing for positive literals and using equality for negative ones. Then the clause selector is one exactly on a false literal. Unused slots follow the same variable by the rank condition. Unused variables have two choices. Full rank across blocks now gives precisely one accepted selector per satisfying assignment.

Each whole block has deficit one and no proper subset has positive deficit. A nonempty proper subset of $j$ cycle edges touches at least $j+1$ vertices, all in its row span, and any control adds the $t$ direction. Controls alone span at least their count. The full cycle and at most one control also have sufficient rank. Thus all checks survive core reduction before pins are applied. The hardness concerns the linked question even when the underlying instance is trivial.

## 5. Reproduction

From `research/bqp-cancellation-geometry` run `python -B -m sudoku.selector_parity_checks` and `python -B -m sudoku.rank_selection_checks`. The first checks 11,732 boxes on 90 systems, reconstructs the Boolean coefficient tables, checks all 81 one-block mode lists, compares six linked counts, and checks 60 small fits against every output map. On a five-check four-bit example it finds minimum degree five by fitting all monomials at each degree. The finite checks validate calculations and code. They cannot establish an asymptotic bound.
