# Recognizing a shared random threshold, and what that proves about coverage

The [earlier bound](conditional_agreement_proof.md) assumed that two unsigned comparisons used the same independent uniform word. This pass verifies the comparisons and the distributions from the gates. It decides their promised XOR even when every key bit changes. A separate reduction shows why a shared independent threshold and even a fixed key permutation do not, by themselves, simplify an arbitrary quantum circuit.

## Which circuits the solver recognizes

The inputs are just the gates and measured wire. The pass checks for distinct initial Hadamards preparing a fair register, followed by classical X, CX and CCX gates. Every subsequent gate targeting that register must have all controls there. Scratch wires may be written from the register. At every time the marginal law on the whole register is uniform, because every update to it is a permutation on the register. Scratch can remain correlated with it.

1. Strip final output complements and read the CX that combines the two flags. Each flag must start at zero. Record a new version at each write to any wire, the operand versions it uses, and the time when the old version ceases to exist.
2. Inspect each write to each flag. Trace its input logic backwards to the incoming flag and the current versions of fair-register wires. Known zero scratch inputs are constants. Require exactly two fair operand versions and check all eight rows of the update. The required truth table keeps the old flag when the two bits agree and selects the right bit when they differ. Try both operand orientations. In write order, these verified stages implement unsigned strict less-than from least to most significant. Gate order inside the stage, scratch labels and the particular local XOR/AND formula need not match a stored comparator.
3. Require distinct physical operands within each comparison. Find a common time at which all its sampled bit versions coexisted, by intersecting their intervals from creation to overwrite. Without this check, combining fair bits collected at different times could quietly reuse the same random bit. At the verified time, both input words are disjoint uniform coordinates and are independent. Finally require one complete ordered word, including every wire version, to match between the two comparisons in the same operand position. This proves that the threshold really is the same random variable. The two snapshots need not coincide.

This recognizes the project's ripple comparators for every width and every X/CX/CCX permutation on the key register between them. A joint initial scramble of both words is allowed. So are middle gates controlled by the threshold and permutations involving extra fair bits, provided the recovered versions satisfy the checks. The pass has no general equivalence checker for unrelated comparator architectures or for scratch-assisted permutations that temporarily write scratch values back into the fair register.

For L gates there are O(L) wire versions and O(L) flag updates. Each local traversal visits at most O(L) versions and sorts them by creation time before evaluating their eight-row truth tables. This takes O(L² log(L+1)) comparisons and table operations, with polynomial bit cost including wire-label lengths and dictionary operations. The public promise-decision entry checks this certificate before any table enumeration. It may return a wider sound interval than an exact probability calculation. The probability-oriented entry retains its earlier routes and also uses the bound on unresolved cases.

## Why the probability bound holds

Let X be the shared left operand and N = 2^m. Given X = x, each uniform key separately exceeds x with probability t = (N−1−x)/N. For any coupling of two events of probability t, their disagreement has probability at most 2 min(t,1−t). Both the total number of ones and the total number of zeros bound a disagreement indicator. Averaging over x gives 1/2, since the sum of min(j,N−j) for j = 0 through N−1 is N²/4 for even N. When X is the right operand use t = x/N. Only the two individual snapshot laws enter this calculation. The pair of keys may depend jointly on X.

Thus the unflipped acceptance is at most 1/2 and cannot be promised YES. The complemented acceptance is at least 1/2 and cannot be promised NO. The project uses a 1/3 versus 2/3 promise. An actual probability of 1/2 lies outside it, as occurs when the permutation complements every bit on every key.

If the keys share their r highest bit versions, disagreement requires the threshold to match those r bits, with probability 2^(−r). Conditional on these high bits matching, the two snapshot laws still give uniform low threshold and uniform low key in each comparison. Applying the same bound within the block gives 2^(−r−1) for r < m. Identical full keys give probability zero. This strengthens the earlier 10- and 12-bit witnesses' upper bounds from 1/4 to 1/8.

For an all-bit example on m ≥ 3 bits, complement the entire key exactly when its lowest two bits differ. This is a reversible permutation: the condition survives complementation. Half the keys are changed in every position. The exact disagreement is 1/4 because, for any fixed low m−1 bits satisfying the condition, averaging the displacement from the complement over the fair high bit gives N/2 thresholds. The complemented output is 3/4. Checks exercised the public entry through 512-bit words in both polarities. The preceding integrated solver already obtained the exact 1/4 on unflipped instances at 8, 10 and 12 bits. The new result is a gate-derived all-size guarantee for arbitrary key permutations.

## A reduction from every promised source circuit

**Theorem.** Allow arbitrary key preparation. Deciding the XOR of two comparisons against the same independent uniform three-bit threshold, with bitwise complement as the fixed key permutation, is as hard under deterministic polynomial-time reductions as deciding arbitrary promised circuit acceptance in the project's gate model.

Take any source circuit of acceptance probability p, including one with interfering Hadamards. Make three disjoint copies, and reversibly compute the majority M of their measured bits into clean scratch. Its probability of one is q = 3p²−2p³. The copies are independent. The following gates act classically on their output bits, so this distribution is valid without measuring them midway. Prepare a separate uniform three-bit threshold X, independent of all three copies. Use the key Y = 3 when M = 0 and Y = 0 when M = 1. Compare X against Y, complement the three key bits, compare again, and XOR the flags.

* For M = 0, the keys are 3 and 4. Exactly one of the eight thresholds distinguishes them.
* For M = 1, the keys are 0 and 7. Exactly seven of the eight thresholds distinguish them.

The new acceptance is 1/8 + 3q/4. An original NO maps to at most 23/72, strictly below 1/3. An original YES maps to at least 49/72, strictly above 2/3. The transformation uses three copies of the source and constant additional gates; wire relabelling has polynomial cost. The reverse direction is immediate because the transformed gates are themselves a promised circuit. The shared threshold genuinely remains independent in this reduction. The keys are nonuniform. This identifies exactly where the uniform-key theorem stops applying.

The project has [previous reductions from arbitrary sources](dual_width_barrier_proof.md). Here the additional restriction proved compatible with full source difficulty is a fixed three-bit comparison readout, fixed independent threshold distribution, and fixed complement permutation. The reduction supplies a universal target if the goal is a general proof: a deterministic polynomial-time algorithm covering its arbitrary source-dependent preparations would decide the starting problem. The recognition theorem above does not cover those preparations, and the reduction makes no runtime lower-bound claim.

## Reproduction

Run `python shared_threshold_checks.py` in this directory. The checks include disordered gate labels, rescheduled gates, threshold-controlled permutations, incompatible version snapshots, changed thresholds, and statevector verification of the reduction formula on 43 source circuits. [Gate recognizer](shared_threshold.py) · [Reduction](shared_threshold_reduction.py) · [Checks](shared_threshold_checks.py)

The [key preparation result](reduced_key_proof.md) inverts the reduction from its gates, applies the existing solver to one source copy, and gives an archived counterexample to all-input coverage at default budgets.
