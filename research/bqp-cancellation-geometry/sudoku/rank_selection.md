# Selecting independent affine equations without losing satisfiability

[Sharing linear contradictions across selector choices](selector_parity.md) · [Implementation](selector_parity.py) · [Checks](selector_parity_checks.py)

[Implementation](rank_selection.py) · [Checks](rank_selection_checks.py) · [Earlier exact compiler](universal_terms.md) · [Proof status](proof_status.md)

**Research draft for independent review.** This approach works directly with the input equations. It makes no assumption about the existence, discovery or convergence of a sequence of signed approximations. There is a polynomial-time rank calculation, a lossless reduction to a smaller system, and a theorem allowing the maximum rank to be imposed on a witness. The remaining simultaneous choice problem is unresolved. An explicit infinite family rules out replacing binary nonvanishing by formal polynomial nonvanishing.

## 1. The selection theorem

Write the two affine factors of failure $i$ as $a_{ij}\cdot x+b_{ij}$ for $j=0,1$ over $\mathbb F_2$. To pass, at least one equation $a_{ij}\cdot x=b_{ij}$ must hold. A selection takes one equation per check. Its rank is the rank of its **linear** rows alone. Its consistency also uses the right sides. All constants and repeated factors are allowed.

Let $r$ be the largest number of linearly independent rows one can select from distinct checks. It is also the maximum rank of a full selection, since a partial selection can be completed arbitrarily. It depends only on the linear rows. The underlying independent-representative problem is a standard application of [Rado's theorem and matroid intersection, Schrijver, Chapter 41](https://page.math.tu-berlin.de/~felsner/Lehre/SemMatS/Literatur/Schrijver-41%3AMatIntersection.pdf). The proof below includes the required algorithm. The extra issue for this project is preserving affine consistency.

**Theorem.** If a consistent selection exists, a consistent selection of rank $r$ exists. Given any satisfying word, one can construct such a selection and a possibly different satisfying word deterministically in polynomial time. In particular, every satisfiable input contains an affine flat of at least $2^{n-r}$ satisfying words.

This does not say that every maximum-rank selection works, or that a maximum-dimensional solution flat is easy to find. The guarantee concerns the **smallest possible dimension $n-r$ of the flat obtained by fixing a full selection**. It neither supplies the initial word nor assumes its efficient discovery.

### Exchange calculation ignoring right sides

Maintain an independent partial choice indexed by a set $B$ of check names, with chosen rows $v_j$ for $j\in B$. Start a breadth-first search from all unused names. At a visited name $i$ inspect both possible rows.

* A row outside the span of the $v_j$ gives an exit.
* A row in that span gives an arc to each $j$ with nonzero coefficient in its unique basis expansion.

Record the row on each arc and exit. If there is an exit, take a shortest path $i_0,\ldots,i_l$ ending with that exit. Replace the choices on the path by its recorded rows, including the exit at $i_l$. The path starts at an unused name and every later name belongs to $B$. The new partial selection has one additional independent row. In fact the row at $i_j$ for $j<l$ has coefficient one on $v_{i_{j+1}}$ and zero on all later path indices. A nonzero later coefficient would give a shortcut. After the off-path rows are retained these are triangular pivots, and the last row is outside the old span. A path of length zero simply adds the exit row.

If there is no exit, let $C$ be the reachable names. Every option in $C$ is in the span of the chosen rows from $B\cap C$. This space has dimension $h=|B\cap C|$. Every name outside $C$ is already matched, so any independent partial choice has size at most

$$
h+m-|C|=|B|.
$$

This is an optimality proof and a computable upper bound. Starting with the empty choice there are at most $\min(n,m)$ augmentations. The searches use only binary elimination and graphs of polynomial size. In particular, writing $d=m-r$, one obtains

$$
d=\max_{J\subseteq[m]}\bigl(|J|-\operatorname{rank}\{a_{ij}:i\in J,\ j=0,1\}\bigr).
$$

Every $J$ gives a lower bound on the number of omitted names, and the final $C$ gives equality.

### Preserving the right sides

Start with one equation true at the supplied word from each check. Take a basis $B$ of these chosen linear rows. The remaining names $U$ each have an old chosen equation dependent on $B$. Let $T\subseteq B$ collect the basis names used in these particular dependencies. Put $H=\operatorname{span}\{v_j:j\in T\}$.

Run the exchange search using **both** options at every name. If no exit exists the current selection has rank $r$. Otherwise take a shortest path as above. Replacing the entire path could change the forced values of dependent equations. Instead take only the suffix starting at the **last** path name $i_p$ in $U\cup T$. This name exists because the path starts in $U$.

Keep all old equations from $U\cup T$ except that of $i_p$. They still span $H$ in their linear parts. If $i_p\in U$, all the basis rows in $T$ remain. If $i_p\in T$, at least one retained name in $U$ had coefficient one on that row, so that row can be recovered from the others. The retained equations remain consistent since they all held at the old word.

All path names after $i_p$ lie in $B\setminus T$. Keep the old basis equations in $B\setminus T$ off that suffix. Modulo $H$ and these retained off-path rows, the new suffix rows have the same triangular pivots as before and one final independent exit. Therefore the old retained system gains independent equations and no additional dependencies. Any right sides on those new independent rows extend the consistent retained system. The resulting **full** choice has rank exactly one higher, and elimination gives a new word. Iterate at most $r$ times. This proves the theorem. The solution flat of the final selection has dimension $n-r$ and every point in it passes every check.

## 2. A polynomial reduction before any search

Apply the first exchange calculation without a witness. At termination keep just the reachable checks $C$. Every option in these checks belongs to their $h$-dimensional row space $H$. The chosen equations outside $C$ have independent rows modulo $H$. Thus **every** solution of the retained checks can be extended, preserving all evaluations of $H$, by imposing the chosen outside equations. Conversely an original solution satisfies the retained checks.

Use $h$ independent variable columns of a row basis of $H$ as coordinates. Restrict all retained rows to these columns, setting other bits to zero. This realizes every evaluation of $H$, since the restricted basis is invertible. For lifting, fix the $H$ evaluations of a reduced witness and solve the outside equations. The core has $c=|C|=h+d$ checks and maximum independent selection size $h$. When $r=m$, $C$ is empty and this procedure finds a satisfying assignment directly.

The same coordinate map pulls back impossibility certificates. Express each equation in reduced coordinates in the restricted row basis and take the same combination of original rows. This is a linear substitution preserving every retained factor. An exact disjoint proof in the reduced variables pulls back to an exact disjoint proof on the original cube. [The implementation](rank_selection.py) calls the existing compiler on the core and lifts its answer. In terms of the [earlier construction bound](universal_terms.md#2-constructive-upper-bound-for-every-input), this gives time $O(1.5977^h\,\mathrm{poly}(n,m))$. The preprocessing and lift are polynomial. The core may have $h=n$, so the worst-case bound remains exponential. For a nonzero approximation error the preimage multiplicity would have to be counted. The implementation only transfers exact certificates.

A consequence for a minimal impossible system is $m\ge1+\operatorname{rank}\{a_{ij}\}$. The terminating core must be the whole input by minimality. Its rank is below $m$ since the full independent case is satisfiable. Here minimal means that deleting any one check restores satisfiability.

## 3. A simultaneous determinant test, and the exact obstruction

For the core choose one bit $y_i$ per check. Interpolate its two rows and right sides as $(1+y_i)(a_{i0},b_{i0})+y_i(a_{i1},b_{i1})$. Write the selected $c\times h$ matrix as $M(y)$ and its right side as $b(y)$. Introduce a $c\times d$ completion matrix $Z$ of independent binary entries, and put

$$
B=[M(y)\mid Z],\qquad
P(y,Z)=\det B\prod_{j=h+1}^{c}(1+\det B_{j\gets b(y)}).
$$

Here $B_{j\gets b(y)}$ replaces column $j$ by the right side. All arithmetic is over $\mathbb F_2$ and determinants of empty matrices equal one.

**Exact test.** The input is satisfiable if and only if $P$ takes value one at some binary point. If it does, $B$ is invertible and Cramer's rule forces the final $d$ coordinates of $B^{-1}b$ to zero. The first $h$ coordinates solve the selected equations. In reverse the theorem supplies a consistent full-rank selection on the core. Complete its columns to a basis using standard unit columns. Its solution with $d$ zeros appended gives the required determinant values.

This is a polynomial-size description using $d+1$ determinants. At each fixed choice $y$, elimination suffices to check both rank and consistency without searching over $Z$. The function `selector_search` is an exponential reference implementation of this exact operation. The function `evaluate` tests an individual determinant point. No list of choices is needed to write the expressions.

**What has to be tested.** Each determinant separately has degree at most one in each selector variable. The product repeats the same variables across determinants. It must be tested modulo the relations $v^2=v$ for every binary variable $v$. After multilinear reduction the polynomial is nonzero exactly when it has some nonzero binary value, by induction on the variables using the two restrictions at zero and one. Expanding this reduced polynomial can require an exponential table. An ordinary formal nonzero test on the unreduced product would be sufficient only if it could never give a false positive.

### An infinite false-positive family with just one excess row

Take $a,b\ge2$ and $n=a+b-1$. Use a bit $x$, a list $u$ of $a-1$ independent bits followed by one XOR their sum, and a similar list $v$ on $b-1$ other bits. Take the failures

$$
(1+x)u_i\quad(1\le i\le a),\qquad x v_j\quad(1\le j\le b).
$$

At $x=0$ the first list has odd weight, and at $x=1$ the second does. The instance is impossible. Each check has a private point obtained by choosing a unit vector in its active list, so the entire instance survives the core reduction. The overall linear rank is $n$ and a selection of rank $n$ exists by taking all free list bits and one control row. Thus $c=n+1$ and $d=1$.

The first determinant is a nonzero formal polynomial because a full-rank selection has a completion. The second factor $1+\det[M(y)\mid b(y)]$ is also formally nonzero. Select the control factor in every row. The augmented matrix then has rank at most two, below $c$, so that factor takes value one. The polynomial ring over a field has no zero divisors, hence their unreduced product is nonzero. Yet it vanishes on the **entire binary cube**. This invalidates treating the individual determinant tests independently or substituting unrestricted extension-field points.

Change the last bit of $v$ to just the XOR of its other bits. Now $x=1$ and the all-zero second list give a solution. All linear masks, ranks of their subsets and the exchange graph ignoring constants are unchanged. These data alone cannot decide the remaining compatibility problem.

## 4. What this changes for the proof

One can impose full rank on the selection without guessing a favorable solution first. This is an existence statement with a constructive conversion from a given witness. Maximizing rank alone can still return inconsistent equations. The deterministic polynomial preprocessing can discard every check outside the identified core and then reconstruct either kind of answer from an exact core solver.

The natural shortcut of checking formal nonvanishing is closed by Section 3. A deterministic polynomial algorithm to test simultaneous binary nonvanishing on this structured family would decide the original problem. The converse decision hardness follows from the [existing reduction from 3-SAT](rank_bridge.md#3-a-universal-test-with-a-known-solution), since both the core and determinant description are computable in polynomial time. Thus simply restating the task as Boolean identity testing supplies no independent reason to expect polynomial time. The reduction gives a specific obstruction to address and a reusable exact preprocessor. It does not prove P = NP, NP = coNP or a lower bound for all approaches.

## 5. Reproduction

From `research/bqp-cancellation-geometry` run `python -B -m sudoku.rank_selection_checks`. The checks compare against every assignment and every selection on small instances. They test augmentation starting at every satisfying word, the exact core and extension property, determinant completions by unit columns, witness and certificate lifting, and both versions of the one-excess-row family. The general arguments require independent review.
