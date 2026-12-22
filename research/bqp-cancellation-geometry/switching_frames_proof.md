# Finding switches between exact circuit representations

**Result.** From a gate list, generate a list of Clifford coordinate systems at each cut. If the state at every cut up to some meeting point has at most $K$ nonzero amplitudes in at least one listed system, the solver reaches that point without being told any switch locations. It then decides whenever the existing budgeted backward parity-projector calculation at a reachable cut certifies the promise. Reaching the final cut gives the exact probability. Total bit cost, including all unsuccessful coordinate conversions and meeting points, is polynomial in the input length, $K$, and the projector split budget $B$. There is no bound on the number of switches besides the circuit length.

This is a completeness theorem for the specified search space. A [saved promised circuit](switching_frames_witness.json) gives a completed abstention even after invoking the full preceding portfolio at the default budgets. The earlier project already had [sparse forward evolution](outcome_overlap.py), [Clifford transport and the signed Toffoli expansion](commuting_core.py), and a [signed projector overlap](parity_class_overlap_proof.md). What needed proof was that an unknown sequence of representation changes could be found at polynomial total cost.

## Coordinates generated from the gates

Use the existing H, X, CNOT and Toffoli alphabet on a computational-basis input. Normalize and compact the measured output cone. At a cut with $j$ Clifford gates already encountered, let $G_j$ be their time-ordered unitary, omitting the Toffolis, and $G_0=I$. For each earlier Clifford count $0\le a\le j$ define
$$
C_{a,j}=G_jG_a^\dagger.
$$
The stored state in these coordinates is $C_{a,j}^\dagger |\psi\rangle$. The actual prefix state $|\psi\rangle$ always includes all its Toffolis. The physical computational basis occurs at $a=j$. The single unbroken moving frame occurs at $a=0$. The algorithm generates at most $L+1$ choices per cut from $L$ gates.

A physical Clifford updates the current frame for free in amplitudes: it acts on both the physical ket and its frame. For a Toffoli, pull its three commuting reflection axes into the current frame. The old eight-term real Pauli expansion then produces an exact tentative ket with at most $8K$ entries from a $K$-entry input. Merge equal labels with their signs. If the result fits, keep it. Otherwise try all other anchors, most recent first. Converting from anchor $a$ to $b$ requires only the relative Clifford
$$
C_{b,j}^\dagger C_{a,j}=G_bG_a^\dagger.
$$
It is an explicit forward or reversed interval of the Clifford gate list. No Toffoli, physical Hadamard, or relative phase has been omitted from the represented state.

## Why testing a change of basis is itself cheap

Let $U$ be a candidate relative Clifford. Transport the signed $Z_i$ and $X_i$ through $U$. The transported Z words stabilize $U|0\rangle$. Signed elimination gives $d$ independent X-displacement directions and the remaining diagonal constraints. The latter select an affine space of size $D=2^d$. On that space the normalized column has constant magnitude $D^{-1/2}$. To construct it, solve the diagonal equations for one basis label, assign that entry a positive sign, and extend it along the $d$ independent signed shifts. Every other column is the first column translated with its signs by the transported $X^y$, since $U|y\rangle=(UX^yU^\dagger)U|0\rangle$. The initial sign is common to every column. This is standard stabilizer linear algebra. [Dehaene and De Moor, 2003](https://doi.org/10.1103/PhysRevA.68.042318)

Suppose the source vector has support size $S$ and unit norm. Each destination entry has magnitude at most $D^{-1/2}\sum_y|v_y|\le\sqrt{S/D}$. Hence its support size is at least $D/S$. This elementary two-basis uncertainty bound gives an exact test: **if $D>SK$, the destination cannot fit**. Compute $d$ by binary elimination before enumerating any column. When $D\le SK$, enumerate the signed template once and add the $S$ translated copies, with at most $SD\le S^2K$ elementary contributions. Merge exactly, count the nonzeros, and accept precisely when the result fits. With $S\le8K$ even an unsuccessful attempt costs at most $64K^3$ contributions plus polynomial tableau and indexing work. No storage of a dense intermediate Clifford ket is needed. [Elad and Bruckstein, 2002](https://www.mit.edu/~6.454/www_fall_2002/colemant/EladBruckstein.pdf)

The code stores integer amplitudes up to a common nonzero scalar, which cancels in normalized probabilities. One attempted reflection has total absolute integer coefficients ten before its common denominator of four. An accepted conversion can increase the sum of absolute integer amplitudes by at most $D\le8K^2$. There is at most one accepted conversion per physical gate. All amplitude integers therefore have $O((L+1)\log(K+2))$ bits, including temporary sums; common-factor reduction is optional for this bound. Masks and Pauli tables use polynomial space in the number of active wires.

## Discovery and the backward handoff

Induct on cuts. The current representative is the unique physical state expressed in its chosen basis, up to a scalar. After one gate the tentative representative still expresses the exact state. If **any** generated destination frame fits at this cut, the conversion test can reach it directly from the tentative representative. Future opportunities depend only on that physical state. Consequently choosing the first successful frame never destroys the existence of a viable continuation. A forward stop certifies that *every* generated frame at that cut exceeds $K$. Trying all histories would be exponential, but at most $L(L+1)$ individual conversions are attempted.

Store one accepted representative per reachable cut. For a checkpoint with state $v$ in frame $C$, physical suffix $W$, and output projector $P$, the desired probability is
$$
\langle v| C^\dagger W^\dagger P W C |v\rangle / \langle v|v\rangle .
$$
Use the existing guarded projector pullback on $W$, then pull its surviving generators through $C$ using only Clifford gates. Thus the suffix's guard choices, split costs and unfinished leaves are independent of which successful frame was stored at the cut. The old orbit overlap with the sparse ket evaluates each completed leaf exactly. On incomplete event and complement trees, keep the certified endpoints. Test checkpoints latest to earliest and intersect intervals until the promised side is known or every reachable checkpoint has been tried. A decisive certificate from any reachable meeting cut is sufficient; the algorithm can stop at an earlier successful test. If the final cut is reached the projector is a single Clifford pullback and the answer is exact.

There are at most $L+1$ checkpoint tests. Each uses at most two trees with $B$ kept splits per tree, plus polynomially many signed tableau operations per gate and polynomial-size rational arithmetic as in the [projector proof](parity_class_overlap_proof.md). Checkpoints use $O((L+1)K)$ stored entries plus metadata. This proves the time bound even on abstentions. The combined entry falls back once to the previous solver when needed.

**Extension of the proof.** The same discovery argument applies to any polynomial-size list of polynomial-length real Clifford frames generated in polynomial time at each cut. Propagate the previously chosen frame across a Clifford, or form the eight-term tentative state across a Toffoli, then test each explicitly generated relative Clifford with the same bound. The implementation uses the gate-interval list above. Searching all Clifford frames, or arbitrary nonlinear descriptions with no cheap conversion, is outside this guarantee.

## Repetition can require unboundedly many forward switches

Use $m$ successive packets, a reusable bank of $w\ge3$ wires initially zero, and one fresh triple $(a,b,t)$ per packet. In each packet apply H to every bank wire, then a cycle of $w$ Toffolis with successive controls and target (indices modulo $w$), then H on every bank wire again. The bank reaches a uniform $2^w$-string superposition. Each Toffoli permutes that superposition and acts nontrivially on a quarter of its labels. The final Hadamards return it to zero.

On the fresh triple apply H on $a$, CNOT$(a;b)$, Toffoli$(a,b;t)$, Toffoli$(b,t;a)$, CNOT$(t;b)$, H on $t$. The two coherent labels after the first CNOT are $(s,s,0)$ for fair $s$. The Toffolis map these to $(0,s,s)$, so the final two gates return the triple to zero. Each nonlinear toggle is active on half the populated labels. After all packets, prepare two fresh independent plus bits and write their AND into a measured zero target. XOR all bank and transfer wires into this target, keeping every packet in its causal cone. Acceptance is exactly $1/4$, or $3/4$ after an output flip.

A frame anchored at a packet's start represents the entire wide bank calculation with one entry. Its only other live amplitudes during the packet are on a triple, giving at most eight entries. A new anchor at the next packet boundary suffices to repeat this indefinitely. The same bound holds for the last three-wire readout. Thus the theorem supplies a gate-discovered exact forward computation with $K=8$ for every $m,w$.

There is a converse for full forward traversal. Fix any interval over which one anchor is kept. On each fresh triple whose entire packet is inside this interval, the final physical state is zero, while the inverse Clifford subsequence maps that zero to a state on four labels: the reversed H on $t$ and CNOT$(t;b)$ create a two-label pair, and the reversed H on $a$ doubles it. The disjoint triples multiply their support sizes. After $h$ such completed packets, that anchored representation requires at least $4^h$ entries. An interval can also straddle at most two partial packets. Covering $m$ packets with a successful forward traversal therefore needs at least $m/(\lfloor\log_4 K\rfloor+2)$ constant-anchor intervals. For fixed $K$ this grows linearly with $m$. Choosing $w=m\ge3$ also makes the peak physical support exponential in $m$. This lower bound concerns the forward representations under study; it does not constrain a solver that decides early from its suffix.

| Packets | Bank width | Wires | Gates before optional flip | Observed switches | Peak retained entries |
|---:|---:|---:|---:|---:|---:|
| 3 | 5 | 17 | 80 | 2 | 8 |
| 8 | 8 | 35 | 275 | 5 | 8 |
| 16 | 12 | 63 | 735 | 9 | 8 |

Both labels were exact in each row. The previous combined solver also solved the 17- and 35-wire examples by other routes. This family tests switching and its cost.

## The archived six-wire source and a new default miss

On the [94-gate source](combined_lift_witness.json), set $K=16$ and $B=32$. The previous standalone sparse-prefix/parity route stopped at cut 19 with $[0,1]$. The switching route changed anchor after gate 42 and reached cut 62. Its backward handoff returned exactly $21/64$, or $43/64$ for the complemented circuit. The 49 candidate conversions include the unsuccessful search to move past cut 62. The prior solver had already obtained the exact result with 32 prefix entries.

There is also a structural obstruction to any claim that these sparse frames always suffice for the whole forward run. Prepare $m$ disjoint copies of $\tfrac12\sum_{a,b}|a,b,ab\rangle$ with two Hadamards and one Toffoli per triple. At the cut after preparation every generated inverse frame applies Hadamards only on control wires. In each triple both target sectors are nonzero and remain orthogonal under those Hadamards. Every frame therefore has support at least $2^m$. Compute the AND of all targets into a measured wire with fresh workspace for $m>1$. All triples are in the cone and the probability is $4^{-m}$, a promised NO; its complement is YES. The backward calculation can still certify examples of this family after the forward scan stops.

Finally, the [147-gate six-wire witness](switching_frames_witness.json) has independently computed probability $47/64$ on zero input, measured at wire zero. Its gate list is the cone of the project's six-wire, depth-160 random generator with Python seed 2. The explicit list fixes the case independently of that generator. At the defaults $K=B=32$, the solver reached cut 106 and tried all 107 reachable checkpoint handoffs. The full combined entry finished with $[31/256,243/256]$, compatible with both promised sides. Appending X on wire zero gives $17/64$ and $[13/256,225/256]$. Raising $K$ to 64 produces either exact probability, as expected on six wires. This is a counterexample to universal decision by the specified defaults; it is not a lower bound for every polynomial budget or for classical simulation.

## Reproduction

Run in the research directory:

    OPENBLAS_NUM_THREADS=1 python switching_frames_checks.py
    OPENBLAS_NUM_THREADS=1 python parity_class_overlap_checks.py

Checks include 180 exact change-of-basis comparisons at the true support threshold, direct enumeration of every candidate frame at each reachable cut of 100 small circuits, both repeated-switch promise labels, and the archived and new witnesses. [Solver](switching_frames.py) · [Checks and circuit generators](switching_frames_checks.py)
