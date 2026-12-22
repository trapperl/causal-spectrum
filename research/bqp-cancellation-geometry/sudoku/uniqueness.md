# Does a unique Sudoku always have a short deduction?

[Side quest](README.md) · [Board generator](unique_family.py) · [Construction checks](unique_checks.py) · [Check log](unique_checks.log) · [Modulo-three solver](thirds.py) · [Solver log](thirds.log)

## Results and scope

This note concerns ordinary Sudoku with variable box side $b$, board side $b^2$, and no extra rules. It is a proof draft, with no claim of priority. The experiment uses a compact specification of a very large board.

* **All sound deductions.** A deterministic polynomial-time procedure that only makes moves common to *every* completion, and always fills at least one blank on every unfinished uniquely completable grid, exists if and only if P = NP. The distinction between soundness and a promise matters.
* **Our particular rules.** For each fixed degree limit, there are uniquely solvable Sudoku boards on which binary polynomial deductions through that degree cannot force a specified digit. The [previous algebraic pass](sudoku.py) fits degree four, including both levels of trials. This result is about the proof operations, regardless of their execution order or time budget.
* **A way around this obstruction.** On the constructed boards, linear equations modulo three and single choices suffice. The [actual run](thirds.log) resolved all 614,651 blanks of one member. That solver took the positions of the blanks and missing symbol sets as input. It did not receive the hidden switch, diagram of the construction, or an assignment of digits to blanks.

The previous seven examples and fifty generated games are still solved. No restriction on all algorithms follows from the negative result about one proof system.

## 1. Why one always-sound move suffices

An always-sound move on a solvable grid assigns a previously blank cell a digit shared by all completions. A procedure may abstain. Suppose it runs in polynomial time and never abstains on an unfinished unique grid. Repeated application either fills the puzzle or stops. It makes at most $b^4$ moves.

Consider the **another solution** decision problem. The input is a grid and a valid completion. Is there a second completion? This is NP-complete for generalized Sudoku by Yato and Seta's ASP-completeness result for Number Place. See [the original paper](https://globals.ieice.org/en_transactions/fundamentals/10.1587/e86-a_5_1052/_p) and [Yato's thesis](https://www.cs.umd.edu/users/gasarch/BLOGPAPERS/msasp.pdf), Theorems 2.7 and 3.6.

Ignore the supplied completion when running the procedure. If the puzzle is unique the procedure finishes. If there are two completions, both survive every move, so the procedure cannot finish. Its stopping behavior decides an NP-complete problem in polynomial time. Conversely, if P = NP we can test the existence of a completion with each proposed digit in each blank cell. Return a digit with exactly one feasible value, or abstain if none exists. This gives the claimed equivalence.

This argument cannot be used for a solver allowed to guess or act arbitrarily on multiple-solution inputs. It also does not imply that a particular algorithm must work if P = NP.

## 2. The binary proof system used here

For each possible placement introduce a Boolean indicator $X$. Include the clues, $\sum_{i\in G}X_i=1$ over the two-element field for each cell, row-digit, column-digit or box-digit group, and $X_iX_j=0$ within each group for distinct placements. These equations exactly encode the puzzle on Boolean assignments. Reduce squares by $X_i^2=X_i$.

A degree-$d$ derivation uses linear combinations of equations and multiplication of an equation of degree at most $d-1$ by a variable, always multilinearizing. The variables are the original candidates. There is no operation for adjoining arbitrary new nonlinear definitions. We bound degree per line, not the number of lines or how many variables occur in a line.

**Simulation of the earlier solver.**

1. Single choices use degree two. From $X=1$ and $XY=0$, multiplying $X+1=0$ by $Y$ gives $Y=0$ after addition. A group with no candidates gives $1=0$.
2. Gaussian row operations on the linear equations cost no additional degree. Free coordinates in the code can be taken to be unpivoted original variables. Replacing a factor $X$ by a proved affine expression $L$ in a quadratic equation uses $(X+L)Y=0$. Replacing both factors, combining products and iterating newly found affine relations all stay within degree two. Temporary names for product columns do not become independent proof variables.
3. A proof under $X=1$ lifts to an unconditional proof with each line multiplied by $X$. The assumption becomes zero. An original axiom can be multiplied directly, and each addition or multiplication step lifts with at most one extra degree. Thus a contradiction under the assumption gives $X=0$, and a conditional deletion $Y=0$ gives $XY=0$.
4. The inner single-choice tests therefore use degree at most three including their learned pairs. Outside the tests those results are linear or quadratic equations. Using them again does not multiply their entire old derivations. Lifting the outer assumption costs one more degree. Repeating after a deletion still fits degree four.

This accounting covers the deductions in [trial](sudoku.py) with products and learned pairs enabled. The separate recursive search and the playable game's fallback are outside the bound. On a uniquely completable grid a solved candidate mask would in particular have eliminated every wrong candidate.

## 3. A switch with only one possible setting

Choose $d\ge2$ and $m>3d$. Use the $m$ by $m$ torus graph with directed edges going one step right and one step down, wrapping around. An edge has a value in $\mathbb Z/3$. At a vertex $v$ let $D_v$ be the sum on outgoing edges minus the sum on incoming edges. Prescribe $D_v=b_v$, where the origin has charge one and all other vertices have charge zero.

Summing all vertex equations would say $0=1$ modulo three. Introduce a Boolean switch $G$ so that the inconsistent system only has to be satisfied when $G=1$. Build these positive exactly-one groups.

* At each vertex introduce a dummy $D'_v$ and a flag group $(D'_v,G)$.
* Introduce one bit $T_{v,a}$ for each of the 27 legal assignments $a$ to the four incident edges. Make a group containing the dummy and all those bits.
* For each edge $e$ and value $c$ introduce a single bit $N_{e,c}$ shared between the endpoints. At **each** endpoint $v$, make one group consisting of $N_{e,c}$ and every $T_{v,a}$ with $a_e=c$.

If active, one tuple is chosen per vertex, and both endpoints of every edge agree on its value. This is impossible by the sum. If inactive, all dummies and all $N$ bits are one and all tuple bits are zero. This is the unique assignment. The next steps must preserve uniqueness **and** keep each individual Sudoku candidate dependent on at most one vertex neighborhood in the hypothetical active case. A counting reduction alone would not prove the degree claim.

## 4. From exactly-one groups to a Sudoku

### 4.1 A graph with prescribed color sets

Use a simple bipartite graph. A vertex of degree $k$ has a palette of $k$ colors and must use each color once. We give the construction explicitly so that its locality can be checked. A paired node consists of two vertices with the same palette, one on each shore. They are distinct. Equality of the two copies' signals will be forced by wiring.

**Paths.** Every internal vertex of a path carrying a binary signal has the same two-color palette. Consecutive edge colors must alternate. A length-three path preserves the end color and a length-two path flips it. To connect paired nodes use two mirrored paths, crossing shores for length three and staying on the same shore for length two. Pick the length that maps true and false to the desired endpoint coding. A tether is one length-three path between the two copies of the same node, restricting the ends to a given pair and making them equal. Each path uses fresh internal vertices.

**Sources.** Each Boolean variable has a paired source with palette $\{0,1\}$. Its twins share a direct edge of color equal to the bit. The two remaining outgoing edge colors are therefore equal, with true coded by zero. This also identifies a single edge on which the switch can be read.

**Fan-out and conversion.** For an input coded true $t$, false $f$, take a third color $z$ and a node with palette $\{t,f,z\}$. Restrict the two output ports to $\{t,z\}$ and $\{f,z\}$. True input forces outputs $(z,f)$ and false input forces $(t,z)$. Thus there is exactly one extension, and either output carries the bit. Tethering the unused output gives a converter changing one color of a pair. At most two conversions change any pair to any other. With repeated splitting we can supply all occurrences. The wiring is directed from sources to occurrences for this argument, although the constraints themselves are undirected.

**A group of size $q$.** For its paired node use palette $\{0,1,\ldots,q\}$. Port $j$ accepts zero on true and $j$ on false. One final edge, in each copy, goes to a paired slack node with palette $\{1,\ldots,q\}$ on the opposite shore. This excludes zero there, so exactly one port must be true. If that port is $k$, the slack edge must be $k$. The slack twins are also joined by $q-1$ tethers with palettes $\{j,j+1\}$ for $1\le j<q$. They have exactly one possible coloring. Starting at the low and high ends of the palette forces $j$ for $j<k$ and $j+1$ for $j\ge k$. There is no hidden permutation of unused colors.

Each satisfying assignment therefore gives exactly one coloring. Every coloring gives such an assignment. Fresh interior vertices avoid parallel edges. The implementation is [compile_graph](unique_family.py).

### 4.2 Embed graph edges as blank Latin cells

The known inactive coloring is used **only to construct the puzzle**. Take a power of two $Q$ greater than all color indices and a power of two $P$ at least $Q$ times the number of vertices on one shore. Set $B=4P$. Begin with the Latin square $L(r,c)=r\mathbin{\mathrm{xor}} c$ of order $B$. Assign left vertex $i$ row $r=P+iQ$ and right vertex $j$ column $c=2P+j$.

For each graph edge with inactive color $t$, use the rectangle on rows $r,c\mathbin{\mathrm{xor}}t$ and columns $c,r\mathbin{\mathrm{xor}}t$. Its entries alternate between $r\mathbin{\mathrm{xor}} c$ and $t$. Interchange these symbols within the rectangle, placing $t$ at $(r,c)$.

The rectangles are cell-disjoint. Their four corner types lie in four different pairs of row and column blocks of size $P$. The original corner determines the edge. Either mixed corner determines an endpoint and the color, which identifies the incident edge. At the opposite corner the low bits of $r\mathbin{\mathrm{xor}}t$ recover $t$ since $r$ is divisible by $Q$. Then both endpoints can be recovered. Hence the swaps preserve the Latin property simultaneously. Erase just the original corners. The missing symbols in a designated row or column now equal its vertex palette, so Latin completions are exactly the desired graph colorings.

### 4.3 Embed the Latin square into ordinary Sudoku

Use the Latin strip construction from [Yato's thesis, Lemma 3.5](https://www.cs.umd.edu/users/gasarch/BLOGPAPERS/msasp.pdf). Use zero-based symbols in this paragraph. For a Sudoku of side $B^2$ and boxes of side $B$, begin with

$$
S(i,j)=\big(B(i\bmod B)+\lfloor i/B\rfloor+j\big)\bmod B^2.
$$

Every row, column and box contains all symbols. In positions $i<B,\ j=Bk$ replace the entries by $B L(i,k)$, preserving the Latin blanks. The original values in these positions were the multiples of $B$. Each affected row requires those multiples there, each affected column imposes the Latin column rule and each affected box repeats that column rule. All other cells are clues. Thus the Sudoku also has exactly one completion. The code adds one to symbols to reserve zero for blanks.

### 4.4 Local meaning of every placement in active mode

For an **arbitrary** assignment of edge values in $\mathbb Z/3$, set $G=1$, the dummies to zero, each legal tuple bit to the indicator of that tuple, and $N_{e,c}$ to the indicator that the edge value differs from $c$. Every group at a vertex is satisfied whenever its one charge equation holds. No simultaneous solution has been assumed.

Propagate the bits through all sources, paths, splitters and converters. At each group choose the slack and tether colors for its true index if exactly one is true, otherwise use the coloring for index one on the slack side. Each group and its slack apparatus depends on at most one star, meaning the four edges incident at one vertex. All other wires depend on at most a single bit, itself a function of a star, a single edge, or a constant.

For each Sudoku blank use the indicated edge color, and at each clue use the given digit. Map a candidate to the zero-one indicator for that digit. Every candidate is a function of at most one star. Every Sudoku axiom is either an identity under this map or a function of one star vanishing whenever that star's charge equation holds. Indeed cell groups use one edge. Nontrivial row, column and box groups concern one graph vertex, and the only possible palette failures are inside a group assigned to one local charge. In particular no unit compares two unrelated invalid stars. The candidate for the **active** switch color maps to constant one, even though the true solution has it zero.

## 5. Why binary polynomial deductions cannot eliminate the active color

We give the degree argument explicitly. It uses the character and monomial-equivalence idea behind the different-characteristic Tseitin lower bounds of [Buss, Grigoriev, Impagliazzo and Pitassi](https://mathweb.ucsd.edu/~sbuss/ResearchWeb/lineargaps/journalfinal.pdf). The torus argument below is for the local map just defined.

**Fourier labels.** Extend binary scalars to the four-element field with $\omega^2+\omega+1=0$. Then $\omega$ has order three. For edge labels $f\in(\mathbb Z/3)^E$ use characters $\chi_f(x)=\omega^{f\cdot x}$. These form a basis of all field-valued functions on the edge assignments. In one coordinate the sum of a nonconstant character is zero, whereas the constant sums to $3=1$ in the field. Taking products gives orthogonality with inverse characters. Also $\chi_f\chi_g=\chi_{f+g}$.

Call a label covered by $U$ if every edge with a nonzero label touches a vertex of $U$. A function depending on one star expands in labels covered by its vertex. Therefore, after the placement map of section 4.4, every polynomial of degree at most $d$ expands in labels each covered by at most $d$ vertices. The vertices can differ between terms. A single-edge character may be assigned to either endpoint. Boolean multilinearization does not change these functions.

**A consistent phase for short differences.** For a vertex potential $p$ over $\mathbb Z/3$ put $(\delta p)_{uv}=p_u-p_v$ on each directed edge. Then $(\delta p)\cdot x=p\cdot D(x)$. Group the short labels into classes modulo all such gradients. For two labels in the same class write $f-g=\delta p$. The connected graph makes $p$ unique up to a constant. That constant matters because the total charge is one.

Take covers for $f,g$ and let $U$ be their union. Every row and every column of the torus disjoint from $U$ has zero gradient along it. There is at least one such row and one such column, since $|U|\le2d<m$. The union of all those rows and columns is connected. Normalize $p$ to be zero there. This is independent of covers, since a clean row for one choice meets a clean column for any other choice.

For three same-class labels the three covers together have size at most $3d<m$. A row avoiding all three exists. All three normalized potentials vanish on that row, so the potential for $f-h$ is exactly the sum of those for $f-g$ and $g-h$. We have consistent ratios.

**A linear test.** Give one independent formal basis vector to each class and send one chosen representative's character to that vector. Extend linearly with the rule

$$
R(\chi_f)=\omega^{p\cdot b} R(\chi_g)
\qquad\text{when } f-g=\delta p
$$

using the normalized potential. Here $b$ denotes the vector of vertex charges. The preceding argument makes $R$ well defined. In particular $R(1)\ne0$. This is a mathematical witness, with no requirement that the entire map be stored or computed efficiently.

**Local equations pass the test.** If a star function $H$ vanishes where $D_v=b_v$, then pointwise

$$
H=J\big(\omega^{D_v-b_v}-1\big)
$$

for another function $J$ on the same star. Divide off the zero set and put $J=0$ on it. In each character of $J$, multiplication by $\omega^{D_v}$ adds $\delta e_v$ to the label, where $e_v$ is one at $v$ and zero elsewhere. The potential $e_v$ is already normalized using the star cover. The ratio is $\omega^{b_v}$, so $R(H)=0$. This handles every mapped Sudoku axiom.

**Multiplication is safe within the degree bound.** Suppose a line of degree at most $d-1$ maps to a function with $R=0$. Expand a candidate multiplying it into single-star characters. For any one multiplier label $h$, all old labels $f$ translate to $f+h$, still covered by at most $d$ vertices. Translation preserves equivalence of labels. Within each class the differences are unchanged and so are their normalized potentials. To see the latter, add the multiplier vertex to both covers. Any clean row or column of the enlarged union was already clean for the smaller one. Thus every within-class cancellation persists. By linearity it persists for the full candidate multiplier. Additions are immediate.

By induction all lines of a degree-$d$ proof have zero image under $R$ after substitution. The equation setting the active candidate to zero would have image $R(1)\ne0$. It is therefore impossible in that system. The unique solution really does require this deletion. Taking $d=4$ and $m=13$ covers both levels of our solver. Taking arbitrary fixed $d$ rules out a universal repair by raising that degree to another constant.

If an always-sound bounded-degree method could place even one digit on every remaining unique board, repeat it, adding the proved digits as clues. Concatenating the derivations would still have the same degree bound, contradicting the obstruction. Some unique residual board must therefore have no next placement in this proof system. This does not say that the initial constructed grid has no easy moves.

## 6. Why changing the arithmetic works here

Use the ordinary group equations $\sum X=1$ now modulo three, with candidates for given digits fixed and their competitors removed. These equations are necessary for every Sudoku completion. They need not describe only valid grids. The argument only uses consequences common to all their solutions.

For two options they give complementary values. On each binary wire the relations therefore propagate exactly as before, *even for field values outside the Boolean set*. At a splitter the palette equation for each of the two input colors determines the corresponding output by complementation. At a group the equation for color zero is the sum of its true-port indicators equal to one. Thus all the original positive group equations hold linearly. The solver does not have to know the wiring to derive their linear consequences.

Write $g$ for the active indicator. At every vertex the tuple bits sum to $g$ by subtracting the two dummy equations. At either end of an edge the tuple bits selecting any fixed edge value $c$ sum to $1-N_{e,c}$. Consequently the weighted sum of signed incident values at vertex $v$ is $b_v g$, since each legal tuple has that charge **modulo three**. Sum over the vertices. The edge sums cancel in pairs and $\sum b_v=1$, so $g=0$.

The remaining choices are forced. The source propagates to every dummy group, forcing the dummies true. This forces all tuple bits false. The paths and splitters determine a bit in either direction, and each edge-value group now forces its complement bit true. Each group then has a single slack color, after which the tether colors follow from the ends of the chain. These implications use single choices and exclusion of competitors. Thus full linear elimination modulo three followed by single choices is a polynomial solution on this family in the usual explicit-board model. It gives no universal completeness claim.

Conversely, modulo three by itself has a symmetric limitation. Replace edge values and charges by bits modulo two and use the same construction with legal binary tuples. The same short-label proof over the field of three elements uses the character $(-1)^x$ instead of $\omega^x$. Orthogonality holds because two is invertible. This observation concerns a single field at a time. It does not prove a lower bound for a compiler combining both.

## 7. Reproduction and limits

Run from the parent research directory with Python 3.12 and assertions enabled.

~~~sh
python -m sudoku.unique_checks
python -m sudoku.thirds
~~~

The [checks](unique_checks.log) enumerate every coloring of seven small wiring systems without assuming twin equality, verify a complete 256-by-256 padding example, check local character identities and potential normalization, and construct the compact $m=13$ instance. The large grid has side $2^{50}$ and 614,651 blanks. This size is a consequence of generous padding, not a minimum. No file with $2^{100}$ cells was created and no recursive uniqueness search on that grid was attempted. Uniqueness and the binary obstruction follow from the proofs.

The [solver run](thirds.log) uses the 614,651 hole positions and missing palette sets. The generator computes each missing set as the complement of the clues via the Latin construction, by collecting the original colors removed from that row or column. This avoids scanning the padding. The solver receives these unordered sets, not the per-cell coloring. In a conventional explicit input the same sets can be obtained by scanning the givens. Only the test harness knows where to check the switch afterward.

For efficient elimination [thirds.py](thirds.py) uses the signed variable $s=1-2X$. A group of length $k$ has sum $k-2$ in these variables. Every two-choice equation identifies opposite signs. The program first contracts these relations and then performs sparse elimination modulo three. It reads off the fixed pivots it can certify directly and propagates into larger groups. With 1,270,538 candidate indicators, one fixed sign component assigned 10,645 cells, including the flag. Single choices then finished all 614,651. All reported cells were compared with the constructed coloring.

This is a deliberately constructed separation of deduction rules. It is not a claim of practical speed on a dense board of this size. The broader question is how to discover sufficient relations in general, including the cost of choosing and combining different arithmetic systems.
