# Which turns can occur together?

[Previous geometric bound](projection_influence.md) · [Solver](joint_turns.py) · [Exact checks](joint_turns_checks.py) · [Test log](joint_turns_checks.log)

**Four projections.** For a single accumulator with four private-mask tests, retain only tests 1 and 3 in one calculation and only tests 2 and 4 in another. Keep the data gates unchanged. The average of the two resulting output probabilities determines the original promised winner. The two smaller probabilities can each be inside the promise gap. Their values need only constant additive accuracy. This holds even with unrestricted data gates.

**Longer paths.** A projection path has a shared squared-length budget. A small system of linear equations and one ball constraint bound the final answer from single and pair overlaps. A 22-test construction shows that even complete knowledge of all individual projected inputs can leave the winner undetermined. Computing the overlaps from unrestricted gates is also an open cost in this approach.

## 1. Readout and decision rule

Use the private-mask readout in [the previous note](projection_influence.md). Each test XORs the product of a fresh fair bit and a data bit into a zero-initialized accumulator. The mask has no other use. Pull the data gates into a common frame, so each test becomes an orthogonal projection $P_i=V_i^\dagger(I+Z_{b_i})V_i/2$. The data input is a unit vector $v$. Real inner products suffice, or take real parts throughout. The formulas also apply to mixed data by purification. Remove an unconditional output complement and restore it at the end.

With four tests aimed at one accumulator the sign of the probability $p$ is

$$
\mu=1-2p=\langle v,P_4P_3P_2P_1v\rangle.
$$

Define the score

$$
T=\frac{\langle P_1v,P_3v\rangle+\langle P_2v,P_4v\rangle}{2}.
$$

In circuit language let $p_{13}$ and $p_{24}$ use only the indicated masked flips, with all data gates retained. Then $T=1-2\bar p$, where $\bar p=(p_{13}+p_{24})/2$.

**Theorem.** For any four orthogonal projections in any dimension,

$$
-\frac13+\frac{49}{230}\left(T+\frac1{128}\right)
\ \le\ \mu\ \le\
\frac13+\frac{16}{19}\left(T-\frac1{12}\right).
$$

Consequently the following separation holds.

| Original promise | Necessary score | Necessary average of the two smaller probabilities |
| --- | ---: | ---: |
| NO, $p\le1/3$ | $T\ge1/12$ | $\bar p\le11/24$ |
| YES, $p\ge2/3$ | $T\le-1/128$ | $\bar p\ge129/256$ |

The threshold $23/48$ on $\bar p$ works even with absolute error strictly less than $1/48$ on each smaller probability. Only the original input uses the promise. Applying a promised decision algorithm directly to the two smaller circuits is unjustified.

For the previous four-test example the two overlaps are $-5/64$ and $-7/128$. Their average is $-17/256$. The interval already proves YES under the promise. A separate ten-overlap calculation in Section 3 gives $p=687/1024$ exactly. Neither calculation reconstructs the full data state.

### Exact proof of the two inequalities

Write

$$
a=P_1v,\quad b=P_2v,\quad c=P_3v,\quad d=P_4v,\quad
x=P_2a,\quad y=P_3d.
$$

Then $\mu=x\cdot y$. Let $[f]$ be the average of $f$ and its reversal, swapping $a,d$ and $b,c$ and $x,y$, leaving $v$ fixed. We have $T=[a\cdot c]$. Define five quadratic expressions

$$
R=\big([a\cdot(a-v)],\ [b\cdot(b-v)],\ [x\cdot(x-a)],\
[x\cdot(v-b)],\ [b\cdot(x-a)]\big).
$$

Every entry vanishes. For example, $x,b$ lie in the range of $P_2$ while $x-a,v-b$ lie in its kernel. The reversed statement uses $P_3$.

For each row in the following table form the scalar quadratic expression

$$
s m T + k\left(\frac{\|v\|^2}{3}-s\mu\right)
-m\delta\|v\|^2+w\cdot R.
$$

| $s$ | $m$ | $k$ | $\delta$ | $w$ |
| ---: | ---: | ---: | ---: | --- |
| 1 | 16 | 19 | $1/12$ | $(20,10,38,19,-4)$ |
| −1 | 49 | 230 | $1/128$ | $(231,65,461,51,-193)$ |

Both expressions are positive semidefinite even for seven unconstrained vectors. To check, take one real coordinate at a time and write the symmetric matrix in order $a,b,c,d,x,y,v$, splitting cross coefficients equally across its two off-diagonal entries. Symmetric elimination without pivoting yields the diagonal pivots

$$
\left(10,\frac{49}{10},\frac{165}{49},\frac{205}{33},
\frac{1239}{1640},\frac{471}{3304},0\right)
$$

and

$$
\left(\frac{231}{2},\frac{22811}{1848},\frac{663325}{22811},
\frac{3676794}{663325},\frac{5910884339}{58828704},
\frac{363489677}{23643537356},\frac{18221887}{6068697216}\right).
$$

Every pivot is positive except the final zero of the first form. Completing the squares proves nonnegativity. Sum over coordinates, set $R=0$ and $\|v\|=1$, and rearrange to obtain the theorem. The function `verify_forms` constructs these matrices and checks the pivots with exact fractions. Numerical optimization helped find the weights. The proof only uses the displayed rational identities.

### Multiple targets and larger blocks

A consecutive block of commuting tests directed to one accumulator is itself a projection, the product of the tests. Four such blocks obey the same theorem. For several accumulators, the previous overlap formula averages over assignments of whole accumulators to the two arms. In each term take the tests on one arm chronologically and those on the other in reverse order. Apply the inequalities to that order. They are affine, so they hold for the average score and average sign. No individual arm assignment needs a promise.

Swapping both arms reverses the order and preserves the real score. Fix the first block's target on one side. There are at most eight orders and at most six distinct unordered block pairs. The solver detects commuting blocks using the preceding gate analysis and splits them at target changes. With exactly four individual tests no commutation assumption is needed. For a split readout the averaged score over these orders replaces the simple chronological score.

## 2. Where the work remains

For each pair of blocks the program sweeps back through the data gates using a capped real Pauli expansion. At a selected test it left-multiplies by $(I+Z_b)/2$. At a data gate it conjugates by the gate. At a wire's first forward use it takes the zero-input matrix element. The final scalar is the ordered overlap. This multiplication order matters because the product need not be Hermitian. The calculation uses real words $X^x Z^z$, including their signs, and does not assume distinct projections commute.

The number of questions and the cost of each question are separate. A four-block decision needs at most six such sweeps. Each gate has constant expansion per retained word. The implementation stops a sweep on exceeding the term cap, 1,024 by default. Dropping a failed certificate leaves the other rigorous bounds intact. The boundary example peaked at 909 terms. With cap eight it abstained.

**Cost obstruction.** In the [source-controlled version of the four-test circuit](projection_influence.md), a source bit of probability $q$ enables every rejection flag. The source value zero leaves every projected input unchanged in that sector. On the one sector the original two overlaps apply. The source sectors remain orthogonal, so

$$
T=(1-q)+q(-17/256)=1-(273/256)q.
$$

Thus recovering even this one score to additive error $1/24$ would recover $q$ to error at most $256/(273\cdot24)<1/6$. That suffices to decide an arbitrary promised source. The four-test reduction removes the need to track full histories, but it does not prove the two remaining numerical questions are affordable.

## 3. A common constraint on the entire path

Let $x_0=v$, $x_i=P_i x_{i-1}$ and $w_i=P_i v$ for $i=1,\ldots,m$. Define $d_i=x_{i-1}-x_i$ and $d_{m+1}=x_m$. Orthogonality gives

$$
\sum_i d_i=v,\qquad \sum_i\|d_i\|^2=1.
$$

In addition,

$$
\langle d_i,w_i\rangle=0,\qquad
\left\langle\sum_{j>i}d_j,v-w_i\right\rangle=0
\quad(1\le i\le m).
$$

The first holds because $d_i$ is in the kernel of $P_i$. For the second, the sum is $x_i$ and $v-w_i$ is in the kernel. These equations couple different times. They rule out many combinations of independently extreme turns.

**Computable relaxation.** Set $N=m+1$ and $e_i=d_i-v/N$. The vector of all $e_i$ lies in the zero-sum subspace and has squared norm $m/N$. Relax equality to an upper bound. Center the indicator of each time interval $I$ by subtracting $|I|/N$ from every component. The normal for an interval constraint with data vector $u$ is this centered indicator tensored with $u$. Two such normals have inner product

$$
\left(|I\cap J|-|I||J|/N\right)\langle u,w\rangle.
$$

The right side uses only the Gram matrix of $v,w_1,\ldots,w_m$. No long products are required. The right-hand side of a zero constraint after centering is $-|I|\langle v,u\rangle/N$.

Orthogonalize the $2m$ constraint normals, carrying along their right-hand sides, then the objective $\langle v,d_N\rangle$. Each nonzero pivot $h$ with residual right-hand side $b$ consumes $b^2/h$ of the squared budget. Let $R$ be the remaining budget and $H$ the squared norm of the objective normal left after orthogonalization. Cauchy–Schwarz gives the projected center plus or minus $\sqrt{RH}$. This is the interval for the relaxed ball. Dropped nonlinear conditions may make it wider than the true interval. The solver computes squared quantities exactly and rounds the final radius outward.

### Many accumulators without enumerating side assignments

Fix one accumulator on the forward arm. Assign one independent virtual fair bit to every other active accumulator. This gives a direct sum of the possible orders, with a normalized copy of $v$ on every component. Include a forward pass in chronological order, then a reverse pass for the nonfixed targets. Each step applies $P_i$ when its target is on the matching arm and identity otherwise. These are orthogonal projections on the direct sum. The expectation of the resulting chain is the desired mean sign. The direct sum is never built.

Write $q_i=\langle v,w_i\rangle$, $c_{ij}=\langle w_i,w_j\rangle$. If the activation indicators have probabilities $a,b$ and joint probability $f$, the Gram entry for the two new steps is

$$
1-a(1-q_i)-b(1-q_j)+f(1-q_i-q_j+c_{ij}).
$$

For distinct targets $f=ab$. For a shared target $f$ is the common probability on the same arm and zero on opposite arms. This follows by expanding each guarded vector as $v-\mathbf{1}_{\rm active}(v-w_i)$. Try each choice of fixed target and intersect the certified intervals. A leading test fixing $v$ can be removed on either arm. If the first surviving test kills $v$, the sign is zero.

**Work.** There are at most $m(m+1)/2$ different single and pair queries in this calculation. The doubled chain has at most $2m$ steps. Each fixed target requires a dense elimination of order $O(m)$, hence $O(m^3)$ arithmetic operations. There are at most $m$ targets. Dyadic overlaps have polynomial bit length under the gate sweeps and elimination entries are ratios of minors of polynomial-size rational matrices. This gives polynomial bit cost for polynomial term budgets including failures. The code defaults to at most 32 tests for this calculation. The four-block rule runs independently of that limit.

## 4. A limit on all methods using only the individual projected inputs

Two native 22-test circuits have identical ordered vectors $P_i v$ for every $i$, yet one is promised NO and the other YES. Thus even knowing those vectors exactly, including all their mutual inner products, need not decide a long chain.

Here is the construction. On a register of $m$ bits take $a=|0^m\rangle$, $A=|a\rangle\langle a|$ and $B=I-|+^m\rangle\langle+^m|$. In the plane spanned by $a$ and the uniform vector, the axes of $A,B$ have angle $\theta$ with $r=\cos^2\theta=1-2^{-m}$. Use the alternating reflected axes from the [earlier construction](projection_influence.md). Each test computes its own frame by the preceding reflections and then uncomputes it. The successive projection axes are at angles $j\theta$ to $a$ in that plane. The component on $a$ after $j$ steps is

$$
t_j=\cos^j\theta\cos(j\theta),\qquad
t_0=1,\quad t_1=r,\quad t_j=2r t_{j-1}-r t_{j-2}.
$$

1. On a three-bit register perform four steps and then project off $a$. Call the five-step product $D$. Its output has squared norm $R=(7/8)^4-t_4^2=151263/262144$ and lies wholly in the nonzero-label subspace.
2. On a separate four-bit register use twelve steps. In the first circuit all twelve pass identically on the initialized workspace. In the second, enable their rejection flags only when the first register is nonzero. On the **original** input both versions leave $v$ unchanged at all twelve individual tests. On the path after $D$ they act differently.
3. Apply the five projections of $D$ in reverse order. They implement $D^\dagger$ in the product. The final signs are $R$ and $R t_{12}$, with the twelve-step recurrence using $r=15/16$. Numerically these are about $0.5770$ and $-0.3894$. They are on opposite sides of the promise.

The [generator and checks](joint_turns_checks.py) implement the flags reversibly with H, X, CX and CCX and use a minus ancilla for reflections. Every frame is uncomputed. The checks compare each isolated projected vector and evaluate both complete overlaps with exact arithmetic on the data registers. This obstruction concerns a particular summary. A procedure retaining how a test acts on *earlier projected vectors* can distinguish the circuits.

## 5. Reproduction

Run `python joint_turns_checks.py` beside the previous research files. The tests use direct state evolution for verification. The solver does not.

* On the previous 700 generated circuits the combined method decided all 226 promised cases. The geometric stage alone decided 222. Of the four earlier abstentions, three used the four-block rule and one used the joint squared-length bound. Three decisions left a nontrivial probability interval.
* A second targeted panel contained 300 circuits with up to four accumulators. All 70 promised cases were decided. The checks also forced the additional calculations on inputs already classified and verified enclosure against exact simulation, including cases outside the promise.
* Repeating each of the four boundary tests with private fresh masks gives 8, 64 and 256 tests. Idempotence preserves the probability. The program found the four blocks and used two block overlaps at each size.
* The earlier controlled source reduction still applies. These targeted finite checks do not establish coverage for arbitrary circuits or a polynomial bound on the expansion needed for every overlap.

The next informative question is whether a small set of additional directions, generated only where the current squared-length bound loses information, can certify the remaining cases at bounded total cost.
