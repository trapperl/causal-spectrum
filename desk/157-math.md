# Finding the variables before learning the world

**Mathematical notes for proposal 157 · Causal Spectrum · Proposed, untested**

Start with a failed substitution. Two histories looked interchangeable, yet something happened after one that did not happen after the other. Find the smallest useful explanation on both sides of that disagreement. Which controls or pieces of history mattered together? Which future observations had to be read together to see it? Save that experiment with the new variable.

The first two results below concern exact access. One concerns controlled inputs, the other complete outcome rows. They are different ways to reduce the cost of discovery. Neither guarantees small data requirements for arbitrary recordings. [The accompanying brief](157.md) specifies the first test.

## 1. One mathematical object

A trial has a source, history, legal intervention or observation policy, delay, and a **joint** outcome. A joint outcome can contain bytes from multiple streams and times. Record missingness, terminal events and the difference between a request and what actually happened. Never silently pair a caption from one branch with a picture from another.

Let $R_x(y)$ describe the outcome row for setting $x$. For an exact finite experiment this can be a histogram over a fully enumerated menu, including multiplicities. For a deterministic meter it can be a point mass. For a log it is an estimate with a sample count and a sampling policy.

For integer weights summing to zero, form a signed row and ask a question $q$ of it.

$$
M(y)=\sum_i w_i R_{x_i}(y),\qquad
C(q)=\sum_y M(y)q(y).
$$

Use a common denominator for normalized rows. For example, comparing rows with counts $n,m$ and positive totals $N,L$ uses $M(y)=L n(y)-N m(y)$. The sign says which setting favored an answer. A zero denominator means unknown.

- A numeric question can be a signed change in angular speed. Linear combinations of these answers can cancel a large additive background.
- An event question can ask whether particular output fields take particular values together. It can detect a change that no single field shows.
- A substitution is safe for a complete family of questions exactly when the answers agree throughout that family. Single-event indicators for all complete joint outcomes recover equality of rows.

**The choice of meter matters.** An additive scalar can have a very nonadditive threshold indicator. A contrast that vanishes for the scalar need not vanish for its histogram. Record the exact question alongside every discovered interaction.

## 2. Find a group of inputs without listing the groups

### Access and cost

Let $x$ contain $d$ independently switchable settings. For exposition use $-1,+1$. In a simulator these could be two legal initial settings for each control. In a live system first specify exactly which joint changes are admissible. A fixed policy and a matched starting condition produce an integer reading $F(x)$. The proof uses exact readings. A finite, exactly enumerable action menu also works by summing the readings.

Write $x^S$ for the setting with switches in $S$ flipped. Each requested setting costs a real evaluation. Reusing an already measured corner is free only in a deterministic replay or a complete table.

### Three groups and eight measurements

Assign each switch independently and uniformly to A, B or C. For disjoint groups form

$$
D_x(A,B,C)=F(x^{A\cup B\cup C})-F(x^{A\cup B})-F(x^{A\cup C})-F(x^{B\cup C})
+F(x^A)+F(x^B)+F(x^C)-F(x).
$$

Every summand of $F$ that ignores one of these groups cancels between matched corners. This eliminates **any sum of functions of at most two switches**, regardless of how large those functions are. No preliminary pairwise correlation screen is needed.

Split $A=L\sqcup R$ into balanced halves. Adding and subtracting the intermediate face gives the identity

$$
D_x(A,B,C)=D_x(L,B,C)+D_{x^L}(R,B,C).
$$

The left part changes first. In the right part, L stays switched. Only four extra readings are needed for the intermediate face. Retain a nonzero child, breaking ties by larger absolute value and then a fixed order. Repeat until each group is a singleton. This proves a joint dependence in that background. It works even if several terms contributed, although the resulting triple can be part of a larger interaction.

**Cost of localizing one live partition.** The first eight readings plus at most $12\lceil\log_2 d\rceil$ more. The same argument with $m$ groups costs $2^m+2^{m-1}m\lceil\log_2 d\rceil$. Finding a live partition is a separate cost.

### Exact result for one hidden triple

Suppose

$$
F(x)=g_{\le 2}(x)+a\prod_{i\in T}x_i,\qquad |T|=3,\quad a\ne0,
$$

where $g_{\le 2}$ is any sum of constant, one-switch and two-switch functions. If the three relevant switches receive different colors then $D=-8a\prod_{i\in T}x_i$. Otherwise $D=0$. Exactly six of the 27 assignments work. A live partition necessarily leads to the right three switches by the split identity.

After $R$ independent attempts, stopping at the first success,

$$
\Pr(\text{miss})=(7/9)^R,\qquad
Q\le 8R+12\lceil\log_2 d\rceil .
$$

At 1,024 switches there are 178,433,024 triples. With 32 attempts this method spends at most **376 meter readings**, with a miss probability below 1 in 3,000 for this family. Uncapped, the expected cost is at most 156. Writing each probe can still cost $O(d)$. These are observation counts, not constant-time claims. A failed search returns unknown.

With a per-reading absolute error at most $e$, a zero contrast has measured magnitude at most $8e$. If $8|a|>16e$, the true branch always exceeds that threshold and the wrong branch never does. This bounded-error statement is for one isolated triple. It gives no general guarantee about random noise, rounding accumulated through many fitted corrections, or model error.

### Unknown group size, still using eight readings at a time

Here is a stronger but deliberately narrow extension. Keep the same background $g_{\le2}$, allow one product with **unknown** size $k\ge3$, and add a fourth assignment called parked. Each switch gets one of the four assignments independently and uniformly. Parked switches stay fixed across the eight readings.

Each of A, B and C must contain an odd number of members of $T$. To see the probability, condition on the assignments of all but three relevant switches. The last three must realize a specified vector of three parities. If three odd counts are needed, the three colors in any order work. For two, use those colors and parked. For one, use that color once and either of the other colors twice, in any order. For zero, use a repeated color and parked. In every case at least 6 of 64 assignments work. Thus a partition is live with probability at least $3/32$, uniformly in $k$.

Bisect to three singleton switches $i,j,l$. Each belongs to $T$, since the background cancels. From here on hold those three base signs fixed and treat the eight-reading singleton contrast as a new meter $H$ of the remaining signs.

$$
H(x)=-8a\prod_{t\in T}x_t.
$$

Keep all found switches fixed. Toggle a fair random subset of the rest. If even one relevant switch remains, $H$ changes sign with probability $1/2$. When two endpoints disagree, evaluate the midpoint that flips half the differing switches. Retain two endpoints that still disagree, until one new switch remains. Add it to the found set and repeat from a fixed reference. This step uses the existing eight-reading meter, even for a twelve-way group.

With $R$ four-way partitions, $t$ independent subset tests allowed at each stage and $L=\lceil\log_2d\rceil$, a conservative bound is

$$
\Pr(\text{incomplete})\le (29/32)^R+(k-3)2^{-t},
\qquad
Q\le8R+12L+8\big[(k-3)(t+L)+t\big].
$$

The last $t$ checks pay for stopping. Save the final reference signs at the isolated cube, including any shifted background from bisection. Store $8a=-H(x)\prod_{i\in T}x_i$. This costs one integer and the switch list. There is no table of all $2^k$ possible settings.

The reason this works is testable. Once three switches have been isolated, a random change to the unknown part frequently changes their interaction. More generally, if resampling the remaining inputs changes a measured contrast with conditional probability at least $p$ at every unfinished stage, $t$ failures have probability at most $(1-p)^t$ at that stage. Bisection still locates a relevant input. In that general case different inputs may affect different terms. They need not form a single product or a single indivisible group.

### Multiple effects and the link to R95

For a real-valued function of independent fair signs with degree at most three, write $F=\sum_S a_S\prod_{i\in S}x_i$. This is an analysis identity. The learner need never construct the expansion. For fixed colors, distinct sign products have zero cross moment. Therefore

$$
\mathbb E_x[D^2]/64
=\sum_{\substack{|T|=3\\T\text{ meets all three colors}}}a_T^2,\qquad
\mathbb E_{x,\mathrm{colors}}[D^2]/64
=\frac{2}{9}\sum_{|T|=3}a_T^2.
$$

This is the connection to the squared coefficient mass in [R95](https://github.com/trapperl/quantum-reality-research/blob/2fb3b3c555b766e61b54129cde6bcc0f463c5832/derivations/R95.md). Independent sign changes cancel cross terms in the average. The classical reset access and the derivation here are additional assumptions. A nonnegative mean by itself gives no useful sample guarantee without control of how rarely signal appears.

For the exact degree-three case there is also a simple recovery bound. Fix any remaining triple. It receives different colors with probability $2/9$. Conditional on that and on every sign outside it, the contrast has a nonzero cubic coefficient on its three signs. At least one of their eight sign assignments must give a nonzero answer. With fresh independent uniform colors and signs, any nonempty remainder is found with probability at least $1/36$ per attempt. At a singleton cube only the exposed triple survives. Subtract its learned contribution and repeat. If the meter is integer-valued, store all coefficients in eighths and evaluate the residual as $8F-\sum_T(8a_T)\prod_{i\in T}x_i$. Account for the factor of eight when decoding a residual contrast.

For up to $s$ triples the probability of an early stop is at most $s(35/36)^R$ using $R$ fresh attempts per stage. Count a final empty stage when budgeting readings. This proof allows overlapping triples. Terms of higher order can invalidate the subtraction. In that case preserve the local witness and test it in new contexts before proposing a reusable rule.

## 3. Discover which question to ask about the future

A second search is easy to overlook. A model might be presented with 128 output channels and never be told to ask whether a sound and a word occur together. Testing every subset of channels is unnecessary for a **known sparse signed row**.

**Claim.** Coalesce identical complete outcome tuples in $M$, cancel zero weights and let $s>0$ be the remaining number of distinct tuples. Some conjunction of at most $\lfloor\log_2s\rfloor$ field-value tests has a nonzero signed answer. One can find it by scanning the tuples.

**Proof.** While the surviving weights sum to zero, choose any field that varies among the surviving distinct tuples. Retain a least-populated nonempty value bucket, measured by distinct tuple count, and add that field-value condition. At most half the tuples survive. At a single tuple the signed sum cannot be zero. Earlier stopping is valid. These predicates form a question whose answer differs between the original rows. No further measurements were taken.

Now remove each selected field in turn if the entire marginal on the remaining selected fields still differs. This gives an inclusion-minimal distinguishing set. If deletion makes the marginal identical, further deletions cannot bring a difference back. Save a differing assignment and the two weights. The result need not be globally shortest. The halving pass over $b$ fields needs at most $O(bs)$ field inspections after coalescing, since the surviving sets shrink geometrically.

For equal versus unequal pairs of bits, the signed row has four entries. Each marginal cancels. Two fields suffice and one cannot suffice. This is exactly the form used in the chess experiment.

**Statistical warning.** Two tiny photo batches usually have different full histograms even if sampled from the same population. The proof would proudly isolate a random pixel signature. On sampled data use the first batch only for proposing a question. Freeze the exact fields, values, direction, policy and delay. Compare the same question on independent scenes or games with matched support. Report failures and account for all proposals tested. Reserve “equivalent” for the complete declared family.

## 4. Turn an interaction into a reversible hierarchy

A group is a proposal for what to reason about. It is not yet a license to discard its parts. Use three operations with separate tests.

1. **Find a distinction.** Use a failed forecast, two different legal continuations, or the controlled contrasts above. Save both the changing input block and the output question. A witness may cross place, time or modality.
2. **Name the roles.** For each spelling of the candidate block, form rows over the declared outside contexts, action, delay, joint readout and successor role. In a complete finite model start with observable facts, legal actions and terminal conditions. Refine backward to the horizon. Merge exactly when every normalized row agrees, using integer cross-products. If an earlier role must remain readable, include it in the refinement. A disagreeing continuation is a permanent reason to split.
3. **Retain a route back down.** Keep child spellings, multiplicities and provenance within each role to the resolution the model promises. Promote the role as another discrete field. Run the same search on it, allowing overlapping predictive tests. Use a single consistent joint law for generation so repeated evidence is counted once.

For the isolated product, the contribution takes only two values. The product sign is a sufficient one-bit variable for that contribution. If its inputs are independent and fair, generate a compatible spelling by choosing all but one sign and solving for the last. The sign alone cannot recover the particular original spelling. For nonuniform data learn conditional counts or retain an explicit residual. The raw pendulum meter has individual speed effects too. Merging all settings with the same product sign would lose them.

For a fixed disjoint tree of blocks there is a simple normalized generator. Let $y$ be a label, $u_v$ a tuple of child spellings or child roles, and $s_v=f_v(u_v)$ its parent role. Use

$$
Q(y,x)=Q(y)Q(s_{\rm root}\mid y)\prod_{v\ \rm internal}Q(u_v\mid s_v,y).
$$

Each local conditional must sum to one over tuples mapped to that role, with valid descendants. Sampling down proves normalization. Infer names by comparing this same joint weight at fixed image. Complete missing blocks by summing compatible weights or with a bounded, explicitly approximate search. Use integer counts, cumulative integer draws, and exact fractions with checked capacity. Report naming from the root alone as well as the whole path. Label-conditioned child expansions can carry the entire label signal. This tree makes conditional independence assumptions. Overlapping witnesses may force a richer model. Do not multiply a second copy of a factor because a second question retrieved it.

A simulator can keep trial records. For a deployed animal learner keep pooled child counts and role maps without photos, photo identifiers, indexed examples or per-image paths. Exclude singleton reconstructions and audit whether the remaining tables still encode individual examples. That restriction limits which future splits remain possible. If a new question needs discarded evidence, record the limitation or relearn it from authorized data.

### Which experiment comes next?

The initial requests are modest. Predict another channel, a later observation, an action effect and a stated goal. A user supplies legal interventions and goals. Disagreement generates the more specific questions.

For a finite set of candidate explanations with nonnegative integer weights $w_i$, propose legal tests from saved disagreements, one-step variations and ordered continuations after a failed prediction. For deterministic answers $z_i(e)$ to a test $e$ of positive cost $c_e$, rank by

$$
\frac{\sum_{i<j} w_iw_j\,{\bf1}[z_i(e)\ne z_j(e)]}{c_e}
=\frac{(\sum_i w_i)^2-\sum_z(\sum_{i:z_i(e)=z}w_i)^2}{2c_e}.
$$

The second form uses one histogram. Compare fractions by cross-multiplication. This ranks the weight of conflicting predictions a test can resolve per unit cost. First restrict to legal tests that affect a requested forecast or choice when such tests exist. Break ties by shorter delay and stable field order. Record an untried action separately from a measured failure. Reserve a declared portion of the budget for fresh group probes because all current explanations can agree and be wrong. This is a proposed selection rule, with no optimality claim.

### One learner across the existing work

| Source | Legitimate variation | First useful test |
|---|---|---|
| Double pendulum | Reset permitted angles and rates, change torque, fix the measurement time | Does a discovered interaction predict the missing reading under another torque? |
| Chess | Compare legal moves and legal replies from a board | Does a role learned with the move concealed split when the requested move is supplied? |
| Text | Record a caption, a requested goal or a prediction committed before the move | Does scrambling the link to the event destroy the held-out gain? Keep retrospective narration distinct from evidence used in choosing. |
| Doom | Branch from a verified matched prefix and change a legal action | Does the predicted difference survive on new seeds, including failures and early endings? Arbitrary pixel changes are outside this access model. |
| Animals and drawing | Enumerate real settings of a controllable drawing program, or predict missing pieces of intact held-out photos | Does a discovered role help both naming and completion with the original photos absent? A covered pixel reveals an observation. It does not intervene on anatomy. |

The [single-link caption teacher](https://github.com/trapperl/causal-spectrum/blob/2f4c5bf4a541a0dd9ac731c4e1c4d945dc056da2/binary/body_words.py) supplies a useful test of a two-input verb. Keep it separate from the double-link rig. The [chess language study](https://github.com/trapperl/causal-spectrum/blob/2f4c5bf4a541a0dd9ac731c4e1c4d945dc056da2/binary/WORDS-SPECTRUM.md) distinguishes an instruction from a later description. The [Hangar runner](https://github.com/trapperl/causal-spectrum/blob/2f4c5bf4a541a0dd9ac731c4e1c4d945dc056da2/binary/doom/spectrum_hangar.py) already has a matched action menu.

**What would count as unification?** Reusing a routine shows common engineering. To show shared knowledge, freeze a relation learned from one stream, supply a declared mapping and a small target calibration budget, and make a new held-out prediction in another stream. Compare with removal of that relation, shuffled alignments and a target-only learner with the same target budget. A good next case is predicting a missing check token from a reply image and a board role, and the image from the token. Use new board families and actual renderings. The two-bit chess exercise in the brief is a prerequisite, not that result.

## 5. What this changes in the animal work

These are the six decisions from the [animal review](https://github.com/trapperl/causal-spectrum/blob/2f4c5bf4a541a0dd9ac731c4e1c4d945dc056da2/binary/animals/REVIEW.md) that matter to the common design. The [reported scores](https://github.com/trapperl/causal-spectrum/blob/2f4c5bf4a541a0dd9ac731c4e1c4d945dc056da2/binary/animals/README.md) are exploratory. I read the code and did not reproduce measurements.

1. **Attribution.** The [three patch programs](https://github.com/trapperl/causal-spectrum/tree/2f4c5bf4a541a0dd9ac731c4e1c4d945dc056da2/binary/animals/faces) use nearest patch matching, collage and seam costs. The last also tracks source use. [The integer memory](https://github.com/trapperl/causal-spectrum/blob/2f4c5bf4a541a0dd9ac731c4e1c4d945dc056da2/binary/animals/remember/remember.cpp) comes closest in spirit through splitting on outcome conflict, but uses prior-dependent evidence, restricted merges and a lossy residual alphabet. [The stack](https://github.com/trapperl/causal-spectrum/blob/2f4c5bf4a541a0dd9ac731c4e1c4d945dc056da2/binary/animals/remember/stack.py) uses covariance eigenvectors, fixed widths and Gaussian mixtures. [The name reports](https://github.com/trapperl/causal-spectrum/blob/2f4c5bf4a541a0dd9ac731c4e1c4d945dc056da2/binary/animals/remember/names.py) use regularized quadratic class scores. None of these establishes exact context equivalence for photos.
2. **Base.** Use equivalence as the specification and held-out prediction as the provisional test. The full positive-mode theorem concerns a specific normalized context table. Truncating a whitened pixel covariance has no such guarantee. Test a class against names, nearby completions, distant jointly read parts and the rendering questions it will serve.
3. **Why 708, 702, 674, 653?** Several things change together. The retained visual dimensions shrink across a merge, the number of votes falls by four, and the across-class covariance estimates and child-report distribution change. An unchanged sum of the child scores is available exactly from the inputs to each parent. Carry it forward as an identity control. Separately cross full versus reduced child features with unchanged sum versus refitted parent scores. Keep original photos and mirrors together, generate every intermediate report within an outer training split, and score paired errors by original photo. The current two-fold reports are locally held out, but at the next layer a training report can depend on labels from the other fold. This is a training-distribution issue, not evidence of development-label leakage. A parent should earn its cost against the unchanged sum and on completion.
4. **Keep and forget.** Preserve any distinction with a confirmed separating context, including the name or a joint completion. Pool exactly equal supported rows while retaining totals and uncertainty. Even identical name probabilities do not justify dropping detail needed for drawing. Incomplete evidence merits a reversible prediction, never a claim of exact equivalence.
5. **What to build.** Use the joint tree above as a small baseline. Compare unmerged child tuples, learned roles and shuffled groups with the same generator and evidence. Audit held-out naming, missing-patch accuracy, diversity, local copying and memory. The source limit in [faces3](https://github.com/trapperl/causal-spectrum/blob/2f4c5bf4a541a0dd9ac731c4e1c4d945dc056da2/binary/animals/faces/faces3.cpp) checks prior ownership before placing a patch. A new patch can overshoot the limit and blended pixels have incomplete attribution. Treat it as a heuristic. The stack control shuffles during projection fitting and reassembles intact inputs afterward. The 593 versus 574 comparison cannot establish that part relationships are useless.
6. **Other architectures.** The strongest near-term use is specifying which views may be paired and which differences a representation must retain. Compare ordinary masked views, confirmed substitutes and shuffled substitutes at equal information and budget on a joint-only action question. Fail the claim if the proposed pairs do not improve the held-out distinction. A transformer could consume the resulting roles. A generative model could use them as constraints, but this supplies no general improvement theorem for diffusion. Keep external neural comparisons separate from the integer learner.

### Follow-up on the tiny world (C31)

The [tiny-world learner](https://github.com/trapperl/causal-spectrum/blob/2f4c5bf4a541a0dd9ac731c4e1c4d945dc056da2/binary/animals/tinyworld/world.py#L35-L73) is a useful positive surprise. It actually builds the shared-context kernel for columns indexed by question and binary answer. The [saved results](https://github.com/trapperl/causal-spectrum/blob/2f4c5bf4a541a0dd9ac731c4e1c4d945dc056da2/binary/animals/tinyworld/README.md) show the spectral arm ahead of the direct arm at step 100 on reversed nuisance, reversed XOR and faint c in all five seeds. Reversed XOR averages 82.1% versus 21.2%, then both reach 100% at step 2,000. That is earlier linear decodability in this comparison. The tiny-world training uses gradient updates and floating point. It is a comparison outside the proposed integer model.

There is an exact control hiding in the objective. Let $B$ be batch size, $Z$ width, $X$ the centered normalized representations, and $v_j$ each centered binary answer column divided by its length, using the zero vector for a constant column. Each question contributes the constant projector plus $v_j v_j^\top$ before centering. Every history has the same degree, so the code's centered kernel equals $K=\sum_j v_jv_j^\top/19$. Substituting the whitening matrix into the trace gives the following auxiliary loss in exact arithmetic.

$$
-\frac{B}{19Z}\sum_{j=1}^{19}
v_j^\top X(X^\top X+0.001B I)^{-1}X^\top v_j .
$$

This is proportional to the improvement in a directly optimized, ridge-penalized least-squares objective on those standardized targets. The direct arm instead learns a logistic head by Adam. A matched direct ridge calculation would be an algebraic identity check. A separate empirical comparison should vary weighting and head fitting under matched budgets. Equal nominal loss multipliers do not make the current arms equivalent.

The 19 training questions repeat five functions with multiplicities 5, 5, 4, 4 and 1 for XOR, c, a, b and d. The centered kernel has rank at most five. The 16-dimensional encoder has room to keep nuisance information. The reverse-order readout receives 64 labeled examples of the complement of d. It probes accessibility of d and cannot demonstrate that a learner inferred an unseen action order. The report's blanket early shuffled advantage also has an exception. On reversed XOR at step 100 the shuffled arm scored 13.0% versus 20.3% for JEPA. The next useful test for the integer project is to withhold the grouping and question themselves.

## 6. Where the speed comes from and where it ends

Even with resets a function can be zero everywhere except one unknown input. Until that input is tried, its transcript matches the all-zero world. With a uniformly hidden exceptional input among $2^d$ settings, $Q$ distinct trials hit it with probability at most $Q/2^d$. A passive log can omit a valid action forever. No representation rule can remove those information limits.

The project should measure the frequency of live contrasts, the cost of matching, the size of the distinguishing output support and the fraction of proposed variables that make a new prediction. Those quantities decide whether these ideas survive beyond the fixtures.

### Mathematical lineage

- The [finite substitution rule](https://github.com/trapperl/causal-spectrum/blob/2f4c5bf4a541a0dd9ac731c4e1c4d945dc056da2/docs/context.md), the [other branch's representation study](https://github.com/trapperl/quantum-reality-research/blob/0ffe01d55b73566dd00bc090d02b5e3902a0c1e7/research/bqp-cancellation-geometry/sudoku/representations.md) and the [world-model proposal](https://github.com/trapperl/causal-spectrum/blob/2f4c5bf4a541a0dd9ac731c4e1c4d945dc056da2/desk/world-model.md) motivate the distinction between discovering variables and compressing their values.
- Relevant established methods include [Bshouty and Mazzawi on hidden weighted hypergraphs](https://arxiv.org/abs/1001.0405), [Bogdanov and Wang on variable partitions](https://arxiv.org/abs/2003.12990), [Bshouty and Costa on learning relevant variables from queries](https://doi.org/10.1016/j.tcs.2017.12.032), and [minimal sets under monotone predicates](https://arxiv.org/abs/2001.01835). Their access models and goals vary. The constructions above are derived directly here. No priority or optimality claim is intended.
- Related representation work includes [contrastive bases for approximately invariant functions](https://arxiv.org/abs/2210.01883), [I-JEPA](https://arxiv.org/abs/2301.08243) and [bisimulation-based representation learning](https://arxiv.org/abs/2006.10742). The open engineering question is whether witness-driven discovery improves decisions under this project's integer and memory constraints.
